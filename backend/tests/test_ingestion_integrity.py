"""Synthetic regressions for the single-acquisition DICOM ingestion boundary."""

import io
import json
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence
from pydicom.uid import (
    CTImageStorage,
    DICOSCTImageStorage,
    EnhancedCTImageStorage,
    EnhancedMRImageStorage,
    EnhancedPETImageStorage,
    EnhancedUSVolumeStorage,
    ExplicitVRLittleEndian,
    LegacyConvertedEnhancedCTImageStorage,
    LegacyConvertedEnhancedMRImageStorage,
    LegacyConvertedEnhancedPETImageStorage,
    MRImageStorage,
    NuclearMedicineImageStorage,
    PositronEmissionTomographyImageStorage,
    RLELossless,
    SecondaryCaptureImageStorage,
    UltrasoundImageStorage,
    UltrasoundMultiFrameImageStorage,
    XRay3DCraniofacialImageStorage,
    generate_uid,
)
import pytest

from app.core.geometry import analyze_dicom_series, correct_volume_geometry, DicomIngestionError
from app.core.phantoms import generate_sphere_phantom
from app.main import app
from app.models.schemas import CaseReport


SOP_CLASSES = {
    "CT": CTImageStorage,
    "MR": MRImageStorage,
    "PT": PositronEmissionTomographyImageStorage,
    "NM": NuclearMedicineImageStorage,
}


def _image(path, modality, sop_class, identity):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = identity
    ds.Modality = modality
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.Rows, ds.Columns = 8, 10
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    return ds


def _classic(path, modality="CT", *, sop_class=None, iop=(1, 0, 0, 0, 1, 0), tilt=0.0, order=(0, 1, 2)):
    path.mkdir()
    identity = tuple(generate_uid() for _ in range(3))
    files = []
    normal = np.cross(iop[:3], iop[3:])
    for file_index, slice_index in enumerate(order):
        fpath = path / f"{file_index}.dcm"
        ds = _image(fpath, modality, sop_class or SOP_CLASSES[modality], identity)
        ds.PixelSpacing = [0.73, 0.49]
        ds.SliceThickness = 2.5
        ds.ImageOrientationPatient = list(iop)
        ds.ImagePositionPatient = np.round(
            slice_index * (normal * 2.5 + tilt * np.array(iop[3:])), 8
        ).tolist()
        ds.PixelData = np.full((8, 10), slice_index * 10 - 5, dtype="<i2").tobytes()
        ds.save_as(fpath, enforce_file_format=True)
        files.append(fpath)
    return files


def _enhanced(path, *, modality="CT", sop_class=EnhancedCTImageStorage, order=(0, 1, 2), all_zero=False):
    ds = _image(path, modality, sop_class, tuple(generate_uid() for _ in range(3)))
    ds.NumberOfFrames = len(order)
    shared = Dataset()
    orientation = Dataset()
    orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    shared.PlaneOrientationSequence = Sequence([orientation])
    measures = Dataset()
    measures.PixelSpacing = [0.73, 0.49]
    measures.SliceThickness = 2.5
    shared.PixelMeasuresSequence = Sequence([measures])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    groups = []
    for index in order:
        frame = Dataset()
        position = Dataset()
        position.ImagePositionPatient = [0, 0, 2.5 * index]
        frame.PlanePositionSequence = Sequence([position])
        content = Dataset()
        content.StackID = "1"
        content.InStackPositionNumber = index + 1
        frame.FrameContentSequence = Sequence([content])
        groups.append(frame)
    ds.PerFrameFunctionalGroupsSequence = Sequence(groups)
    pixels = np.stack([np.full((8, 10), 0 if all_zero else i + 1, dtype="<i2") for i in order])
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)
    return ds


def _inspect(raw, case):
    return analyze_dicom_series(raw, case, "SYNTH-INGESTION")


def _assert_rejected(report, case, reason):
    assert report.status == "fail"
    assert report.geometry.status == "FAIL"
    assert report.scan.slice_count == 0
    assert report.structures == []
    assert reason.lower() in " ".join(report.geometry.warnings).lower()
    assert not (case / "volume_raw.npy").exists()
    persisted = json.loads((case / "geometry_meta.json").read_text())
    assert persisted["status"] == "FAIL"
    assert persisted["failure_reason"] == report.geometry.warnings[0]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("StudyInstanceUID", None, "multiple incompatible acquisitions"),
        ("SeriesInstanceUID", None, "multiple incompatible acquisitions"),
        ("FrameOfReferenceUID", None, "frame of reference"),
        ("SOPInstanceUID", None, "duplicate SOP"),
        ("ImagePositionPatient", [0, 0, 2.50001], "duplicate spatial positions"),
        ("Rows", 9, "matrix dimensions"),
        ("PixelSpacing", [0.9, 0.49], "pixel spacing"),
        ("ImageOrientationPatient", [0, 1, 0, -1, 0, 0], "image orientation"),
        ("ImageType", ["ORIGINAL", "PRIMARY", "LOCALIZER"], "localizer"),
        ("SOPClassUID", SecondaryCaptureImageStorage, "SOP class"),
        ("TemporalPositionIdentifier", 2, "temporal"),
        ("EchoNumbers", 2, "echo"),
    ],
)
def test_rejects_inconsistent_classic_acquisition(tmp_path, field, value, reason):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw)
    ds = pydicom.dcmread(files[-1])
    if field == "SOPInstanceUID":
        value = pydicom.dcmread(files[0], stop_before_pixels=True).SOPInstanceUID
    elif value is None:
        value = generate_uid()
    if field in {"TemporalPositionIdentifier", "EchoNumbers"}:
        for file in files[:-1]:
            first = pydicom.dcmread(file)
            setattr(first, field, 1)
            first.save_as(file, enforce_file_format=True)
    setattr(ds, field, value)
    ds.save_as(files[-1], enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, reason)


@pytest.mark.parametrize(
    ("modality", "changed_index"), [("PT", 0), ("PT", 2), ("MR", 0), ("MR", 2)]
)
def test_mixed_modalities_rejected_independently_of_order(tmp_path, modality, changed_index):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw)
    ds = pydicom.dcmread(files[changed_index])
    ds.Modality = modality
    ds.SOPClassUID = SOP_CLASSES[modality]
    ds.save_as(files[changed_index], enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, "multiple incompatible acquisitions")


@pytest.mark.parametrize("tag", ["StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"])
def test_classic_missing_identity_is_rejected(tmp_path, tag):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw)
    ds = pydicom.dcmread(files[1])
    del ds[tag]
    ds.save_as(files[1])
    _assert_rejected(_inspect(raw, case), case, tag)


@pytest.mark.parametrize(("modality", "normalized"), [("CT", "CT"), ("MR", "MRI"), ("PT", "PT"), ("NM", "NM")])
def test_valid_scalar_series_preserve_values_and_anisotropy(tmp_path, modality, normalized):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _classic(raw, modality, order=(2, 0, 1))
    report = _inspect(raw, case)
    assert report.geometry.status == "WARN"
    assert report.geometry.slices_reordered
    assert report.scan.modality == normalized
    assert report.scan.pixel_spacing_mm == [0.73, 0.49]
    assert report.geometry.measured_spacing_mm == pytest.approx(2.5)
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [-5, 5, 15])


def test_valid_oblique_tilt_and_rounding(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw, iop=(1, 0, 0, 0, 0.8, 0.6), tilt=0.4)
    ds = pydicom.dcmread(files[1])
    ds.PixelSpacing = [0.73002, 0.48999]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 0.80001, 0.59999]
    ds.save_as(files[1], enforce_file_format=True)
    report = _inspect(raw, case)
    assert report.geometry.status == "WARN"
    assert report.geometry.gantry_tilt_deg == pytest.approx(9.09, abs=0.01)
    assert report.geometry.measured_spacing_mm == pytest.approx(2.5)
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [-5, 5, 15])


def test_valid_generated_phantom(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    generate_sphere_phantom(raw, matrix_size=(4, 16, 16), shuffle_filenames=False)
    report = _inspect(raw, case)
    assert report.geometry.status == "PASS"
    assert np.load(case / "volume_raw.npy").shape == (4, 16, 16)


@pytest.mark.parametrize(
    ("modality", "sop_class"),
    [
        ("CT", PositronEmissionTomographyImageStorage),
        ("CT", MRImageStorage),
        ("CT", UltrasoundImageStorage),
        ("MRI", CTImageStorage),
        ("PET", CTImageStorage),
        ("PET", MRImageStorage),
        ("NM", CTImageStorage),
        ("CBCT", PositronEmissionTomographyImageStorage),
        ("CT", DICOSCTImageStorage),
    ],
)
def test_rejects_modality_sop_mismatch(tmp_path, modality, sop_class):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _classic(raw, modality, sop_class=sop_class)
    report = _inspect(raw, case)
    assert report.geometry.status == "FAIL", f"{report.geometry.status} with scan modality {report.scan.modality}"
    _assert_rejected(report, case, "incompatible with the DICOM storage class")


@pytest.mark.parametrize("sop_class", [UltrasoundImageStorage, CTImageStorage])
def test_rejects_unsupported_ultrasound(tmp_path, sop_class):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _classic(raw, "US", sop_class=sop_class)
    report = _inspect(raw, case)
    assert report.geometry.status == "FAIL", f"{report.geometry.status} with scan modality {report.scan.modality}"
    _assert_rejected(report, case, "Ultrasound reconstruction is not currently supported")


@pytest.mark.parametrize(
    ("modality", "sop_class", "reason"),
    [
        ("US", UltrasoundMultiFrameImageStorage, "Ultrasound reconstruction is not currently supported"),
        ("US", EnhancedUSVolumeStorage, "Ultrasound reconstruction is not currently supported"),
        ("CT", EnhancedPETImageStorage, "incompatible with the DICOM storage class"),
    ],
)
def test_rejects_unsupported_enhanced_modality_sop(tmp_path, modality, sop_class, reason):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    _enhanced(raw / "enhanced.dcm", modality=modality, sop_class=sop_class)
    _assert_rejected(_inspect(raw, case), case, reason)


@pytest.mark.parametrize(
    ("modality", "sop_class"),
    [
        ("OCT", CTImageStorage),
        ("XMR", MRImageStorage),
        ("PETCT", PositronEmissionTomographyImageStorage),
        ("NMAP", NuclearMedicineImageStorage),
        ("XCBCT", CTImageStorage),
        ("OT", CTImageStorage),
        (None, CTImageStorage),
    ],
)
def test_rejects_unknown_or_malformed_modality(tmp_path, modality, sop_class):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _classic(raw, modality, sop_class=sop_class)
    report = _inspect(raw, case)
    _assert_rejected(report, case, "DICOM modality")
    assert report.scan.modality == "UNKNOWN"


@pytest.mark.parametrize(
    ("tag", "other_spelling", "sop_class", "normalized"),
    [
        ("MRI", "MR", MRImageStorage, "MRI"),
        ("PET", "PT", PositronEmissionTomographyImageStorage, "PT"),
        ("SPECT", "NM", NuclearMedicineImageStorage, "NM"),
        ("CBCT", "CBCT", CTImageStorage, "CBCT"),
    ],
)
def test_accepts_exact_modality_aliases(tmp_path, tag, other_spelling, sop_class, normalized):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw, tag, sop_class=sop_class)
    ds = pydicom.dcmread(files[1])
    ds.Modality = other_spelling
    ds.save_as(files[1], enforce_file_format=True)
    report = _inspect(raw, case)
    assert report.geometry.status == "PASS"
    assert report.scan.modality == normalized
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [-5, 5, 15])


@pytest.mark.parametrize(
    ("tag", "sop_class", "normalized"),
    [
        ("CT", LegacyConvertedEnhancedCTImageStorage, "CT"),
        ("MR", EnhancedMRImageStorage, "MRI"),
        ("MRI", LegacyConvertedEnhancedMRImageStorage, "MRI"),
        ("PT", EnhancedPETImageStorage, "PT"),
        ("PET", LegacyConvertedEnhancedPETImageStorage, "PT"),
        ("CBCT", EnhancedCTImageStorage, "CBCT"),
    ],
)
def test_accepts_single_volume_enhanced_storage_classes(tmp_path, tag, sop_class, normalized):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    _enhanced(raw / "enhanced.dcm", modality=tag, sop_class=sop_class)
    report = _inspect(raw, case)
    assert report.geometry.status == "PASS"
    assert report.scan.modality == normalized
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [1, 2, 3])


def test_accepts_retired_nm_storage_with_explicit_geometry(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    # DICOM PS3.6 Table A-1. pydicom registers this UID but exports no constant.
    _classic(raw, "NM", sop_class="1.2.840.10008.5.1.4.1.1.5")
    report = _inspect(raw, case)
    assert report.geometry.status == "PASS"
    assert report.scan.modality == "NM"
    assert report.scan.slice_count == 3


@pytest.mark.parametrize("tag", ["CR", "DX", "MG", "RF", "XA"])
def test_projection_modality_policy_is_preserved(tmp_path, tag):
    raw, case = tmp_path / "raw", tmp_path / "case"
    sop_class = XRay3DCraniofacialImageStorage if tag == "DX" else CTImageStorage
    _classic(raw, tag, sop_class=sop_class)
    _assert_rejected(_inspect(raw, case), case, f"2D projection modality ({tag})")


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)])
def test_incompatible_storage_on_one_slice_is_order_independent(tmp_path, order):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw, order=order)
    ds = pydicom.dcmread(files[order.index(2)])
    ds.SOPClassUID = PositronEmissionTomographyImageStorage
    ds.save_as(files[order.index(2)], enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, "SOP class differs")


@pytest.mark.parametrize("mixed_reference", [False, True])
def test_nm_optional_reference_must_be_consistent(tmp_path, mixed_reference):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw, "NM")
    for file in (files[:1] if mixed_reference else files):
        ds = pydicom.dcmread(file)
        del ds.FrameOfReferenceUID
        ds.save_as(file, enforce_file_format=True)
    report = _inspect(raw, case)
    if mixed_reference:
        _assert_rejected(report, case, "FrameOfReferenceUID")
    else:
        assert report.geometry.status == "PASS"
        assert report.scan.slice_count == 3


@pytest.mark.parametrize(
    ("keyword", "is_ancillary"),
    [
        ("ComprehensiveSRStorage", True),
        ("GrayscaleSoftcopyPresentationStateStorage", True),
        ("SegmentationStorage", False),
    ],
)
def test_ancillary_objects_cannot_contaminate_volume(tmp_path, keyword, is_ancillary):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _classic(raw)
    sop_class = getattr(pydicom.uid, keyword)
    path = raw / "ancillary.dcm"
    ds = _image(path, "OT", sop_class, tuple(generate_uid() for _ in range(3)))
    del ds.Rows, ds.Columns
    ds.save_as(path, enforce_file_format=True)
    report = _inspect(raw, case)
    if is_ancillary:
        assert report.geometry.status == "PASS"
        np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [-5, 5, 15])
    else:
        _assert_rejected(report, case, "multiple incompatible acquisitions")


def test_classic_missing_geometry_or_pixels_cannot_be_skipped(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    paths = _classic(raw, order=(0, 1, 2, 3))
    ds = pydicom.dcmread(paths[-1])
    del ds.ImagePositionPatient
    ds.save_as(paths[-1], enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, "ImagePositionPatient")
    ds.ImagePositionPatient = [0, 0, 7.5]
    del ds.PixelData
    ds.save_as(paths[-1], enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, "missing image pixel data")
    with pytest.raises(DicomIngestionError, match="ingestion failed"):
        correct_volume_geometry(case)


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("missing pixels", "missing image pixel data"),
        ("truncated pixels", "truncated"),
        ("more declared frames", "frame count"),
        ("excess decoded frames", "frame count"),
        ("mocked excess decoded frames", "frame count"),
        ("one decoded plane", "frame dimensions"),
        ("wrong decoded dimensions", "frame dimensions"),
        ("missing position", "ImagePositionPatient"),
        ("missing groups", "functional groups"),
        ("localizer frame", "localizer"),
        ("temporal frames", "temporal"),
        ("non-spatial dimension index", "multidimensional"),
        ("compressed decoder unavailable", "decoder"),
        ("corrupted compressed pixels", "corrupted"),
    ],
)
def test_invalid_enhanced_frames_are_rejected(tmp_path, monkeypatch, defect, reason):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    path = raw / "synthetic.dcm"
    ds = _enhanced(path)
    if defect == "missing pixels":
        del ds.PixelData
    elif defect == "truncated pixels":
        ds.PixelData = ds.PixelData[:-20]
    elif defect == "more declared frames":
        ds.NumberOfFrames = 4
    elif defect == "excess decoded frames":
        ds.PixelData += ds.PixelData[:160]
    elif defect == "mocked excess decoded frames":
        monkeypatch.setattr(Dataset, "pixel_array", property(lambda _: np.zeros((4, 8, 10))))
    elif defect == "one decoded plane":
        monkeypatch.setattr(Dataset, "pixel_array", property(lambda _: np.zeros((8, 10))))
    elif defect == "wrong decoded dimensions":
        monkeypatch.setattr(Dataset, "pixel_array", property(lambda _: np.zeros((3, 10, 8))))
    elif defect == "missing position":
        del ds.PerFrameFunctionalGroupsSequence[1].PlanePositionSequence
        ds.ImagePositionPatient = [0, 0, 0]
    elif defect == "missing groups":
        del ds.PerFrameFunctionalGroupsSequence
        ds.ImagePositionPatient = [0, 0, 0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [1, 1]
    elif defect == "localizer frame":
        frame_type = Dataset()
        frame_type.FrameType = ["ORIGINAL", "PRIMARY", "LOCALIZER", "NONE"]
        ds.PerFrameFunctionalGroupsSequence[1].CTImageFrameTypeSequence = Sequence([frame_type])
    elif defect == "temporal frames":
        for i, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
            frame.FrameContentSequence[0].TemporalPositionIndex = i + 1
    elif defect == "non-spatial dimension index":
        dimension = Dataset()
        dimension.DimensionIndexPointer = 0x00180086  # EchoNumbers
        ds.DimensionIndexSequence = Sequence([dimension])
        for i, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
            frame.FrameContentSequence[0].DimensionIndexValues = i + 1
    else:
        ds.compress(RLELossless)

        def fail_decode(_):
            if defect == "compressed decoder unavailable":
                raise RuntimeError("all plugins are missing dependencies: synthetic diagnostic only")
            raise ValueError("synthetic corrupt frame error with synthetic sensitive marker")

        monkeypatch.setattr(Dataset, "pixel_array", property(fail_decode))
    ds.save_as(path, enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, reason)


@pytest.mark.parametrize("all_zero", [False, True])
def test_enhanced_shared_geometry_sort_and_frame_rescale(tmp_path, all_zero):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    ds = _enhanced(raw / "enhanced.dcm", order=(2, 0, 1), all_zero=all_zero)
    if not all_zero:
        for index, frame in zip((2, 0, 1), ds.PerFrameFunctionalGroupsSequence):
            conversion = Dataset()
            conversion.RescaleSlope = index + 1
            conversion.RescaleIntercept = 10 * index
            frame.PixelValueTransformationSequence = Sequence([conversion])
        ds.save_as(raw / "enhanced.dcm", enforce_file_format=True)
    report = _inspect(raw, case)
    assert report.geometry.status == "WARN"
    assert report.geometry.slices_reordered
    assert report.scan.slice_count == 3
    assert report.scan.pixel_spacing_mm == [0.73, 0.49]
    expected = [0, 0, 0] if all_zero else [1, 14, 29]
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], expected)


@pytest.mark.parametrize("frame_count", [2, 3, 4])
def test_compressed_object_requires_exactly_declared_frames(tmp_path, frame_count):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    path = raw / "enhanced.dcm"
    ds = _enhanced(path)
    ds.compress(RLELossless)
    if frame_count != 3:
        encoded = list(pydicom.encaps.generate_frames(ds.PixelData, number_of_frames=3))
        ds.PixelData = encapsulate((encoded + encoded[:1])[:frame_count])
    ds.save_as(path, enforce_file_format=True)
    report = _inspect(raw, case)
    if frame_count == 3:
        assert report.geometry.status == "PASS"
        np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [1, 2, 3])
    else:
        _assert_rejected(report, case, "encapsulated DICOM frame count")


def test_shared_intensity_transform_and_spatial_dimension_index(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    path = raw / "enhanced.dcm"
    ds = _enhanced(path)
    conversion = Dataset()
    conversion.RescaleSlope = 3
    conversion.RescaleIntercept = -10
    ds.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence = Sequence([conversion])
    index = Dataset()
    index.DimensionIndexPointer = 0x00209057  # InStackPositionNumber
    ds.DimensionIndexSequence = Sequence([index])
    for i, frame in enumerate(ds.PerFrameFunctionalGroupsSequence, 1):
        frame.FrameContentSequence[0].DimensionIndexValues = i
    ds.save_as(path, enforce_file_format=True)
    assert _inspect(raw, case).geometry.status == "PASS"
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], [-7, -4, -1])


def test_two_enhanced_objects_cannot_be_flattened_as_one_volume(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    path = raw / "enhanced.dcm"
    ds = _enhanced(path)
    ds.SOPInstanceUID = generate_uid()
    ds.save_as(raw / "another.dcm", enforce_file_format=True)
    _assert_rejected(_inspect(raw, case), case, "multiple incompatible acquisitions")


def _zip(files, *, reverse=False, same_name=False):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("series/", b"")
        archive.writestr("__MACOSX/series/._0.dcm", b"resource fork")
        for index, file in enumerate(reversed(files) if reverse else files):
            name = "slice.dcm" if same_name else file.name
            archive.write(file, f"series/{index}/{name}")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("modality", "sop_class", "reason"),
    [
        ("CT", PositronEmissionTomographyImageStorage, "incompatible with the DICOM storage class"),
        ("US", UltrasoundImageStorage, "Ultrasound reconstruction is not currently supported"),
    ],
)
def test_modality_policy_failure_blocks_processing(tmp_path, monkeypatch, modality, sop_class, reason):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr("app.config.WORKSPACE_DIR", workspace)
    files = _classic(tmp_path / "raw", modality, sop_class=sop_class)
    ds = pydicom.dcmread(files[0])
    ds.PatientID = "synthetic-private-marker"
    ds.save_as(files[0], enforce_file_format=True)

    def fail_if_decoded(_):
        pytest.fail("Incompatible metadata should be rejected before pixel decoding.")

    monkeypatch.setattr(Dataset, "pixel_array", property(fail_if_decoded))
    with TestClient(app) as client:
        response = client.post("/api/cases/upload", files={"files": (
            "bundle.zip", _zip(files, reverse=True), "application/zip",
        )})
        assert response.status_code == 200
        report = CaseReport.model_validate(response.json())
        _assert_rejected(report, workspace / report.case_id, reason)
        assert report.scan.modality == ("US" if modality == "US" else "UNKNOWN")
        assert "synthetic-private-marker" not in response.text
        assert str(workspace) not in response.text
        assert client.get(f"/api/cases/{report.case_id}").json() == response.json()
        for stage in ("correct", "segment", "mesh"):
            assert client.post(f"/api/cases/{report.case_id}/{stage}", json={}).status_code == 409
        for stage in ("report/pdf", "export/bundle"):
            assert client.get(f"/api/cases/{report.case_id}/{stage}").status_code == 409


@pytest.mark.parametrize("reverse", [False, True])
def test_zip_ingests_one_series_with_nested_duplicate_basenames(tmp_path, monkeypatch, reverse):
    files = _classic(tmp_path / "raw")
    monkeypatch.setattr("app.config.WORKSPACE_DIR", tmp_path / "workspace")
    with TestClient(app) as client:
        res = client.post("/api/cases/upload", files={"files": (
            "bundle.zip", _zip(files, same_name=True, reverse=reverse), "application/zip",
        )})
    assert res.status_code == 200
    report = res.json()
    assert report["scan"]["slice_count"] == 3
    assert report["geometry"]["slices_reordered"] == reverse
    volume = tmp_path / "workspace" / report["case_id"] / "volume_raw.npy"
    np.testing.assert_array_equal(np.load(volume)[:, 0, 0], [-5, 5, 15])


@pytest.mark.parametrize("defect", ["mixed", "mixed reversed", "missing enhanced pixels", "duplicate ZIP basenames"])
def test_upload_failure_is_persisted_and_blocks_processing(tmp_path, monkeypatch, defect):
    raw = tmp_path / "raw"
    workspace = tmp_path / "workspace"
    monkeypatch.setattr("app.config.WORKSPACE_DIR", workspace)
    if defect == "missing enhanced pixels":
        raw.mkdir()
        path = raw / "synthetic-private-marker.dcm"
        ds = _enhanced(path)
        del ds.PixelData
        files = [path]
        reason = "missing image pixel data"
    else:
        files = _classic(raw)
        path = files[-1]
        ds = pydicom.dcmread(path)
        ds.SeriesInstanceUID = generate_uid()
        reason = "multiple incompatible acquisitions"
    ds.PatientName = "SYNTHETIC^PRIVATE^MARKER"
    ds.PatientID = "synthetic-private-marker"
    ds.save_as(path, enforce_file_format=True)

    with TestClient(app) as client:
        res = client.post("/api/cases/upload", files={"files": (
            "bundle.zip", _zip(files, reverse=defect == "mixed reversed", same_name=defect == "duplicate ZIP basenames"),
            "application/zip",
        )})
        assert res.status_code == 200
        report = res.json()
        case_id = report["case_id"]
        case = workspace / case_id
        _assert_rejected(CaseReport.model_validate(report), case, reason)
        assert "private" not in res.text.lower()
        assert str(workspace) not in res.text
        assert client.get(f"/api/cases/{case_id}").json() == report
        for stage in ("correct", "segment", "mesh"):
            result = client.post(f"/api/cases/{case_id}/{stage}", json={})
            assert result.status_code == 409
        for stage in ("report/pdf", "export/bundle"):
            assert client.get(f"/api/cases/{case_id}/{stage}").status_code == 409
        assert client.get(f"/api/cases/{case_id}/preview/0").status_code == 404
        assert not (case / "segment_job.json").exists()
