"""Run a cached cardiac checkpoint in an isolated nnU-Net process."""

import argparse
import json
import os
from pathlib import Path
import resource
import sys
from threading import Event, Thread
from time import perf_counter

from app import config
from app.core.cardiac import CHECKPOINT, read_cardiac_configuration


def restore_shared_parameters(network, state):
    """Restore module aliases omitted when the Hub deduplicates tensor storage."""
    expected = network.state_dict()

    def tensor_view(tensor):
        return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype

    saved_views = {tensor_view(expected[name]): tensor for name, tensor in state.items() if name in expected}
    for name, tensor in expected.items():
        if name not in state and tensor_view(tensor) in saved_views:
            state[name] = saved_views[tensor_view(tensor)]
    network.load_state_dict(state, strict=True)


def load_model(model):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from safetensors.torch import load_file

    dataset, plans = read_cardiac_configuration(model)
    manager = PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    network = get_network_from_plans(
        configuration.network_arch_class_name,
        configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        input_channels=1,
        output_channels=4,
        allow_init=False,
        deep_supervision=False,
    )
    state = load_file(model / CHECKPOINT)
    # The Hub stores an extra record for checkpoint management alongside the tensors.
    state.pop("__nnunet_checkpoint_state__", None)
    restore_shared_parameters(network, state)
    return network, manager, configuration, state, dataset


def run(args):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable.")

    started = perf_counter()
    network, manager, configuration, state, dataset = load_model(args.model)
    predictor = nnUNetPredictor(
        device=device, perform_everything_on_device=False, use_mirroring=False, allow_tqdm=False,
    )
    predictor.manual_initialization(network, manager, configuration, [state], dataset, "nnUNetTrainer", None)

    stop = Event()
    mps_peak_bytes = 0

    def sample_mps_memory():
        nonlocal mps_peak_bytes
        while not stop.is_set():
            mps_peak_bytes = max(mps_peak_bytes, torch.mps.driver_allocated_memory())
            stop.wait(0.05)

    sampler = Thread(target=sample_mps_memory) if device.type == "mps" else None
    if sampler is not None:
        sampler.start()
    try:
        predictor.predict_from_files_sequential([[str(args.input)]], [str(args.output)])
        actual = next(network.parameters()).device.type
        if actual != device.type:
            raise RuntimeError("The model ran on a different device.")
    finally:
        if sampler is not None:
            stop.set()
            sampler.join()
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss_bytes *= 1024
    print(json.dumps({
        "device": actual,
        "runtime_sec": round(perf_counter() - started, 3),
        "peak_rss_mib": round(rss_bytes / 1024**2, 1),
        "sampled_mps_driver_mib": round(mps_peak_bytes / 1024**2, 1) if sampler else None,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, help="NIfTI output path without the extension")
    parser.add_argument("--device", choices=("mps", "cpu"))
    parser.add_argument("--check", action="store_true", help="Verify model configuration and tensors without inference")
    args = parser.parse_args()
    if config.public_demo():
        parser.error("The cardiac worker requires a private workspace.")
    os.environ["nnUNet_compile"] = "false"
    if args.check:
        load_model(args.model)
    elif args.input is not None and args.output is not None and args.device is not None:
        run(args)
    else:
        parser.error("Inference requires --input, --output and --device.")


if __name__ == "__main__":
    main()
