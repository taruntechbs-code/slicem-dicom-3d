"""Synthetic checks for staged case publication and the public demo policy."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app import config
from app.core import case_storage
from app.main import app
from .test_segmentation_integrity import make_case


def test_public_demo_accepts_synthetic_cases_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    private, _ = make_case(tmp_path, case_id="PRIVATE-CASE")
    synthetic, _ = make_case(tmp_path, case_id="PHANTOM-CASE")
    meta = synthetic / "geometry_meta.json"
    data = json.loads(meta.read_text())
    data["synthetic_phantom"] = True
    meta.write_text(json.dumps(data))
    original = (private / "report.json").read_bytes()
    monkeypatch.setenv("SLICEM_PUBLIC_DEMO", "1")

    client = TestClient(app)
    assert client.get("/api/capabilities").json()["accepts_dicom_uploads"] is False
    assert [row["case_id"] for row in client.get("/api/cases").json()] == ["PHANTOM-CASE"]
    assert client.get("/api/cases/PRIVATE-CASE").status_code == 404
    assert client.get("/api/cases/PRIVATE-CASE/report?download=true").status_code == 404
    assert client.get("/api/cases/PRIVATE-CASE/export/bundle").status_code == 404
    assert client.post("/api/cases/upload", files={"files": ("synthetic.dcm", b"fixture")}).status_code == 403
    assert client.get("/api/cases/PHANTOM-CASE").headers["cache-control"] == "private, no-store"
    report = client.get("/api/cases/PHANTOM-CASE/report?download=true")
    assert report.headers["content-disposition"] == 'attachment; filename="PHANTOM-CASE_report.json"'
    assert report.headers["cache-control"] == "private, no-store"
    assert report.json()["case_id"] == synthetic.name
    assert (private / "report.json").read_bytes() == original


def test_case_reruns_invalidate_downstream_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    client = TestClient(app)
    created = client.post("/api/cases/phantom", json={}).json()
    case = tmp_path / created["case_id"]
    endpoint = f"/api/cases/{case.name}"
    correction = {"apply_motion_correction": False, "isotropic_spacing_mm": 1}
    assert client.post(endpoint + "/correct", json=correction).status_code == 200
    assert client.post(endpoint + "/segment", json={"sync": True}).status_code == 200
    report = client.post(endpoint + "/mesh").json()
    asset = next(iter(report["structures"][0]["mesh_files"].values()))
    assert client.get(endpoint + "/" + asset).status_code == 200
    # A second segment removes the mesh but keeps corrected volumes.
    assert client.post(endpoint + "/segment", json={"sync": True}).status_code == 200
    assert not (case / "meshes").exists()
    assert client.get(endpoint + "/" + asset).status_code == 404
    assert (case / "volume_corrected.nii.gz").is_file()
    reset = client.post(endpoint + "/correct", json=correction).json()
    assert reset["segmentation"]["status"] == "PENDING" and reset["structures"] == []
    assert not (case / "labels.nii.gz").exists()
    assert client.get(endpoint + "/segment/status").json()["job_status"]["status"] == "idle"


def test_failed_publication_restores_previous_generation(tmp_path, monkeypatch):
    case = tmp_path / "case"
    case.mkdir()
    (case / "report.json").write_text("previous report")
    (case / "labels_meta.json").write_text("previous labels")
    original_replace = case_storage.os.replace

    def replace(src, dst):
        src, dst = Path(src), Path(dst)
        if src.parent.name.startswith(".stage-") and dst == case / "report.json":
            raise OSError("simulated disk write failure")
        return original_replace(src, dst)

    monkeypatch.setattr(case_storage.os, "replace", replace)
    with case_storage.lock_case(case, exclusive=True):
        with pytest.raises(OSError, match="simulated"):
            with case_storage.stage_case(case, ("report.json",)) as stage:
                (stage / "report.json").write_text("next report")
                assert (case / "report.json").read_text() == "previous report"
                (stage / "labels_meta.json").write_text("next labels")
                case_storage.publish_case(case, stage, ("labels_meta.json", "report.json"), ())
    assert (case / "report.json").read_text() == "previous report"
    assert (case / "labels_meta.json").read_text() == "previous labels"
    assert not (case / case_storage.JOURNAL).exists()


def test_running_case_does_not_allow_competing_work(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    case, _ = make_case(tmp_path)
    client = TestClient(app)
    case_storage.write_job(case, {"status": "running", "progress": 1})
    with case_storage.lock_case(case, exclusive=True):
        assert client.post(f"/api/cases/{case.name}/segment").status_code == 409
        assert client.get(f"/api/cases/{case.name}/segment/status").json()["job_status"]["status"] == "running"
    assert client.get(f"/api/cases/{case.name}/segment/status").json()["job_status"]["status"] == "failed"


def test_completed_job_reads_report_under_shared_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    case, _ = make_case(tmp_path)
    client = TestClient(app)
    endpoint = f"/api/cases/{case.name}/segment/status"
    case_storage.write_job(case, {"status": "completed", "progress": 100})
    with case_storage.lock_case(case, exclusive=True):
        assert client.get(endpoint).status_code == 409
    assert client.get(endpoint).json()["report"]["case_id"] == case.name
