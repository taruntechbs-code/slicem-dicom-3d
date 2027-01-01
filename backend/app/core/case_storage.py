"""Case locks and recoverable publication for the API pipeline."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, mkdtemp


CORRECTED = ("volume_iso.nii.gz", "volume_corrected.nii.gz")
SEGMENTED = ("labels.nii.gz", "labels_meta.json")
MESHED = ("meshes", "report.pdf")
REPORT = "report.json"
JOB = "segment_job.json"
JOURNAL = ".publication.json"


class CaseBusy(RuntimeError):
    """The case is in use or has an incomplete publication."""


def lock_case(case: Path, *, exclusive: bool):
    """Hold this file handle for the entire operation, including background work."""
    handle = (case / ".operation.lock").open("a+b")
    try:
        fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        if (case / JOURNAL).exists():
            raise CaseBusy("Case publication was interrupted. Recover its previous generation before continuing.")
    except BlockingIOError:
        handle.close()
        raise CaseBusy("Another operation is using this case. Retry when it completes.") from None
    except BaseException:
        handle.close()
        raise
    return handle


def write_job(case: Path, value: dict) -> None:
    with NamedTemporaryFile(dir=case, prefix=".job-", delete=False, mode="w", encoding="utf-8") as handle:
        path = Path(handle.name)
        try:
            json.dump(value, handle, allow_nan=False)
            handle.flush()
            os.replace(path, case / JOB)
        finally:
            path.unlink(missing_ok=True)


@contextmanager
def stage_case(case: Path, inputs: tuple[str, ...]):
    """Link immutable inputs into private scratch space on the same filesystem."""
    stage = Path(mkdtemp(dir=case, prefix=".stage-"))
    try:
        for name in inputs:
            input_path = case / name
            if input_path.is_file():
                if name.endswith(".json"):
                    shutil.copyfile(input_path, stage / name)
                else:
                    os.link(input_path, stage / name)
        yield stage
    finally:
        if not (case / JOURNAL).exists():
            shutil.rmtree(stage)


def publish_case(case: Path, stage: Path, outputs: tuple[str, ...], clear: tuple[str, ...]) -> None:
    """Publish under an exclusive case lock, restoring previous files on failure.

    Abrupt process loss leaves a marker and backup for operator recovery.
    The API refuses access to a case with an incomplete publication.
    """
    names = (*outputs, *clear)
    if not all((stage / name).exists() for name in outputs):
        raise ValueError("The stage did not produce its complete output.")
    backup = stage / ".previous"
    backup.mkdir()
    journal = case / JOURNAL
    previous_names = {name for name in names if (case / name).exists()}
    journal.write_text(json.dumps({
        "scratch": stage.name, "previous": sorted(previous_names), "affected": names,
    }), encoding="utf-8")
    installed = []
    preserved = []
    try:
        for name in names:
            if name in previous_names:
                os.replace(case / name, backup / name)
                preserved.append(name)
        for name in outputs:
            os.replace(stage / name, case / name)
            installed.append(name)
    except OSError:
        for name in reversed(installed):
            os.replace(case / name, stage / name)
        for name in reversed(preserved):
            os.replace(backup / name, case / name)
        journal.unlink()
        raise
    else:
        journal.unlink()
