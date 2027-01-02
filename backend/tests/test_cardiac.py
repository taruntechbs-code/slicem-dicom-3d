"""Cardiac selection and publication without loading model weights in the suite."""

import json
from pathlib import Path
from subprocess import CompletedProcess

from fastapi.testclient import TestClient
import numpy as np
import pydicom
import SimpleITK as sitk

from app import config
from app.core import cardiac
from app.core.geometry import analyze_dicom_series, correct_volume_geometry
from app.main import app
from .test_ingestion_integrity import _classic


def cardiac_case(tmp_path, monkeypatch):
    files = _classic(tmp_path / "dicom", modality="MR", order=range(8))
    for path in files:
        ds = pydicom.dcmread(path)
        ds.ProtocolName = "CINE_SAX"
        ds.save_as(path, enforce_file_format=True)
    case = tmp_path / "CARDIAC"
    analyze_dicom_series(files[0].parent, case, case.name)
    corrected, _ = correct_volume_geometry(case)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    return case, corrected


def test_cardiac_options_respect_input_model_and_privacy(tmp_path, monkeypatch):
    case, _ = cardiac_case(tmp_path, monkeypatch)
    monkeypatch.setenv("SLICEM_CARDIAC_MODELS_DIR", str(tmp_path / "missing-weights"))
    client = TestClient(app)
    url = f"/api/cases/{case.name}"
    assert client.get(url + "/cardiac-models").json() == []
    assert client.post(url + "/segment", json={"engine": "nnunet_custom"}).status_code == 503

    monkeypatch.setattr(cardiac, "cardiac_model_path", lambda model_id: tmp_path / model_id)
    assert {model["id"] for model in client.get(url + "/cardiac-models").json()} == {"acdc-pretrained", "acdc-custom"}
    assert client.post(url + "/segment", json={"engine": "nnunet_custom", "cardiac_model": "../other"}).status_code == 422
    meta_path = case / "geometry_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "cardiac_short_axis": False}))
    assert client.get(url + "/cardiac-models").json() == []
    assert client.post(url + "/segment", json={"engine": "nnunet_custom"}).status_code == 422

    monkeypatch.setenv("SLICEM_PUBLIC_DEMO", "1")
    assert client.get(url + "/cardiac-models").status_code == 404
    # A demo-visible case also cannot start the model, even with an installed checkpoint.
    meta_path.write_text(json.dumps({**meta, "synthetic_phantom": True}))
    assert client.get(url + "/cardiac-models").json() == []
    assert client.post(url + "/segment", json={"engine": "nnunet_custom"}).status_code == 403


def test_cardiac_mps_failure_retries_cpu_and_preserves_geometry(tmp_path, monkeypatch):
    case, corrected = cardiac_case(tmp_path, monkeypatch)
    monkeypatch.setattr(cardiac, "cardiac_model_path", lambda model_id: tmp_path / model_id)
    monkeypatch.setattr("app.core.segment._select_model_device", lambda: "mps")
    calls = []
    labels = np.zeros(sitk.GetArrayViewFromImage(corrected).shape, dtype=np.uint16)
    for index in range(1, 4):
        labels[index * 3:index * 3 + 3, 1:4, 1:4] = index

    def predict(command, **kwargs):
        calls.append(command)
        if command[-1] == "mps":
            return CompletedProcess(command, 1, "", "")
        output = sitk.GetImageFromArray(labels)
        output.CopyInformation(corrected)
        sitk.WriteImage(output, command[command.index("--output") + 1] + ".nii.gz")
        return CompletedProcess(command, 0, '{"device":"cpu","sampled_mps_driver_mib":null}', "")

    monkeypatch.setattr("app.core.segment.subprocess.run", predict)
    response = TestClient(app).post(f"/api/cases/{case.name}/segment", json={
        "engine": "nnunet_custom", "cardiac_model": "acdc-custom", "sync": True,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert [command[-1] for command in calls] == ["mps", "cpu"]
    assert all(Path(command[command.index("--model") + 1]).name == "acdc-custom" for command in calls)
    assert result["segmentation"]["device_used"] == "cpu"
    assert result["segmentation"]["task"] == "acdc-custom"
    assert any("MPS inference failed" in text for text in result["segmentation"]["warnings"])
    assert {structure["id"] for structure in result["structures"]} == {1, 2, 3}
    published = sitk.ReadImage(str(case / "labels.nii.gz"))
    assert published.GetOrigin() == corrected.GetOrigin()
    assert published.GetDirection() == corrected.GetDirection()
    assert np.array_equal(sitk.GetArrayFromImage(published), labels)
