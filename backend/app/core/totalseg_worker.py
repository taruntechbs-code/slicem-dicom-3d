"""Isolated TotalSegmentator inference with cached weights and sequential nnU-Net IO."""

import argparse
import json
from pathlib import Path
import resource
import sys
from threading import Event, Thread
from time import perf_counter


MISSING_WEIGHTS = 78


class MissingWeights(RuntimeError):
    pass


def require_cached_weights(task_id):
    from totalsegmentator.config import get_weights_dir
    from totalsegmentator.libs import TASK_ID_WEIGHTS_CONFIGS

    info = TASK_ID_WEIGHTS_CONFIGS.get(task_id)
    if info is None:
        raise MissingWeights(f"No installed weight configuration for model {task_id}.")
    root = get_weights_dir() / (info.get("rel_path") or "") / info["foldername"]
    if not any(
        (checkpoint.parents[1] / "dataset.json").is_file()
        and (checkpoint.parents[1] / "plans.json").is_file()
        for checkpoint in root.glob("*/fold_*/checkpoint_final.pth")
    ):
        raise MissingWeights(f"Model {task_id} is missing cached nnU-Net weights or metadata.")


def run(args):
    import torch
    from totalsegmentator.config import setup_nnunet
    from totalsegmentator import python_api

    setup_nnunet()  # nnU-Net resolves the model paths at import time.
    from totalsegmentator import nnunet

    requested = "cuda" if args.device == "gpu" else args.device
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in the model worker.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the model worker.")
    if not hasattr(nnunet.nnUNetPredictor, "predict_from_files_sequential"):
        raise RuntimeError("The installed nnU-Net version lacks sequential inference.")

    devices = []

    class SequentialPredictor(nnunet.nnUNetPredictor):
        def predict_from_files(
            self, source, output, save_probabilities=False, overwrite=True,
            folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0, **_parallel_options,
        ):
            if num_parts != 1 or part_id != 0:
                raise ValueError("Sequential inference requires a single partition per model invocation.")
            if self.device.type != requested:
                raise RuntimeError("TotalSegmentator selected a different inference device.")
            if requested == "cpu":
                torch.set_num_threads(4)
            result = self.predict_from_files_sequential(
                source, output, save_probabilities=save_probabilities, overwrite=overwrite,
                folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage,
            )
            actual = next(self.network.parameters()).device.type
            if actual != requested:
                raise RuntimeError("nnU-Net did not run the network on the requested device.")
            devices.append(actual)
            return result

    # These adapters affect only this worker. The installed packages are unmodified.
    nnunet.nnUNetPredictor = SequentialPredictor
    python_api.download_pretrained_weights = require_cached_weights
    python_api.send_usage_stats = lambda *_args, **_kwargs: None

    stop = Event()
    driver_samples = []

    def sample_mps():
        while not stop.wait(0.05):
            driver_samples.append(torch.mps.driver_allocated_memory())

    sampler = Thread(target=sample_mps) if args.metrics and requested == "mps" else None
    if sampler is not None:
        sampler.start()
    began = perf_counter()
    try:
        python_api.totalsegmentator(
            args.input, args.output, ml=args.ml, task=args.task, fast=args.fast,
            device=args.device, nr_thr_resamp=args.nr_thr_resamp, nr_thr_saving=args.nr_thr_saving,
            roi_subset=args.roi_subset, roi_subset_robust=args.roi_subset if args.task == "total" else None,
            quiet=True,
        )
        if requested == "mps":
            torch.mps.synchronize()
    finally:
        stop.set()
        if sampler is not None:
            sampler.join()

    if not devices:
        raise RuntimeError("TotalSegmentator returned without executing a model.")
    if args.metrics:
        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.metrics.write_text(json.dumps({
            "device": devices[0], "model_invocations": len(devices), "runtime_sec": perf_counter() - began,
            "peak_process_rss_bytes": max_rss if sys.platform == "darwin" else 1024 * max_rss,
            "mps_sampled_peak_driver_bytes": max(driver_samples, default=None),
            "mps_driver_sample_interval_sec": 0.05 if sampler is not None else None,
        }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--ml", action="store_true")
    parser.add_argument("-ta", "--task", required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "gpu"), required=True)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("-rs", "--roi-subset", nargs="+")
    parser.add_argument("--nr_thr_resamp", type=int, default=1)
    parser.add_argument("--nr_thr_saving", type=int, default=1)
    parser.add_argument("--metrics", type=Path)
    try:
        run(parser.parse_args())
    except MissingWeights as exc:
        print(str(exc), file=sys.stderr)
        return MISSING_WEIGHTS
    return 0


if __name__ == "__main__":
    sys.exit(main())
