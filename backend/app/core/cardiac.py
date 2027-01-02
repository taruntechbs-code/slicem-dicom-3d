"""Availability and input policy for private cardiac nnU-Net models."""

from functools import lru_cache
from hashlib import file_digest
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys

from app import config
from app.core.segmentation_policy import Acquisition, SegmentationRequestError

CARDIAC_ENGINE = "nnunet_custom"
PRETRAINED_MODEL = "acdc-pretrained"
CARDIAC_MODELS = {
    PRETRAINED_MODEL: "Cardiac MRI (ACDC Pretrained)",
    "acdc-custom": "Cardiac MRI (Custom Weights)",
}
CARDIAC_LABELS = {1: "RV cavity", 2: "LV myocardium", 3: "LV cavity"}
CHECKPOINT = "fold_all/checkpoint_final.safetensors"
PRETRAINED_DIGESTS = {
    "dataset.json": "4b4483d479048b756e949dc481710d136f1d4bdc154796131daa069410ae675f",
    "plans.json": "59dc3ea344f026bc1fbbe2aa5b844dd22bab090f4317742b047956671f5c3952",
    CHECKPOINT: "1858b65dbeb5840b592d8f9069ad461e6e97217206accd2bdee1d5a92a83dd69",
}


@lru_cache(maxsize=12)
def _sha256(path: Path, version: tuple[int, int, int, int]) -> str:
    # File identity and nanosecond timestamps invalidate cached checks on replacement.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=4)
def _custom_compatible(model: Path, versions: tuple) -> bool:
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "app.core.cardiac_worker", "--model", str(model), "--check"],
        cwd=config.BACKEND_DIR, capture_output=True, timeout=30,
    )
    return completed.returncode == 0


def cardiac_model_path(model_id: str) -> Path | None:
    """Find an installed model without importing torch or fetching weights."""
    if config.public_demo() or model_id not in CARDIAC_MODELS:
        return None
    if any(find_spec(package) is None for package in ("nnunetv2", "torch", "safetensors")):
        return None
    root = Path(os.environ.get("SLICEM_CARDIAC_MODELS_DIR") or Path.home() / ".slicem/cardiac-models")
    model = (root / model_id).expanduser().resolve()
    try:
        if model.is_relative_to(config.REPO_ROOT):
            return None
        versions = []
        for filename, expected in PRETRAINED_DIGESTS.items():
            path = model / filename
            stat = path.stat()
            if path.resolve().is_relative_to(config.REPO_ROOT) or not path.is_file() or stat.st_size == 0:
                return None
            version = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            versions.append(version)
            if model_id == PRETRAINED_MODEL and _sha256(path, version) != expected:
                return None
        if model_id != PRETRAINED_MODEL and not _custom_compatible(model, tuple(versions)):
            return None
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    return model


def read_cardiac_configuration(model: Path) -> tuple[dict, dict]:
    dataset = json.loads((model / "dataset.json").read_text(encoding="utf-8"))
    plans = json.loads((model / "plans.json").read_text(encoding="utf-8"))
    labels = dataset["labels"]
    accepted_labels = (
        {"background": 0, "RV": 1, "MLV": 2, "LVC": 3},
        {"background": 0, "RV": 1, "MYO": 2, "LV": 3},
    )
    architecture = plans["configurations"]["3d_fullres"]["architecture"]
    if (
        dataset["file_ending"] != ".nii.gz"
        or dataset["channel_names"] not in ({"0": "MRI"}, {"0": "cineMRI"})
        or labels not in accepted_labels
        or plans["image_reader_writer"] != "SimpleITKIO"
        or architecture["network_class_name"] not in (
            "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet",
            "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        )
    ):
        raise ValueError("Expected a supported single-channel 3D cardiac MRI model.")
    return dataset, plans


def require_cardiac_model(acquisition: Acquisition, model_id: str) -> Path:
    if config.public_demo():
        raise SegmentationRequestError("Cardiac segmentation requires a private workspace.", 403)
    if model_id not in CARDIAC_MODELS:
        raise SegmentationRequestError("Unsupported cardiac model.")
    if acquisition.modality != "MRI" or acquisition.synthetic_phantom or not acquisition.cardiac_short_axis:
        raise SegmentationRequestError(
            "Cardiac nnU-Net is unavailable for this acquisition. Select a single-phase short-axis cardiac MRI series."
        )
    model_path = cardiac_model_path(model_id)
    if model_path is None:
        raise SegmentationRequestError("The selected cardiac nnU-Net model is unavailable.", 503)
    return model_path
