"""Benchmark parameter count, FLOPs, and throughput for KD-SAM variants.

The benchmark measures the paper-aligned inference path:
image encoder -> prompt encoder -> mask decoder -> bilinear upsampling,
using a single box prompt per image at 256x256 resolution.
"""

import argparse
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from segment_anything import sam_model_registry  # noqa: E402
from utils import resolve_device, set_seed, str2bool  # noqa: E402

try:
    from torch.profiler import ProfilerActivity, profile
except Exception:  # pragma: no cover
    ProfilerActivity = None
    profile = None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--box_num", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multimask", type=str2bool, default=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--full_checkpoint", type=str, default="models/synapse_xsam_ch4/best_eval.pth")
    return parser.parse_args()


def build_args(cli_args, *, checkpoint, encoder_adapter, use_dae, use_csgf):
    return types.SimpleNamespace(
        image_size=cli_args.image_size,
        sam_checkpoint=None if checkpoint is None else os.path.abspath(checkpoint),
        model_type="vit_b",
        encoder_adapter=encoder_adapter,
        use_dae=use_dae,
        use_csgf=use_csgf,
        use_mask_prompt=False,
        device=resolve_device(cli_args.device, cli_args.gpu_id),
        gpu_id=cli_args.gpu_id,
        multimask=cli_args.multimask,
    )


def make_box_prompts(batch_size, box_num, image_size, device):
    margin = image_size // 8
    x0, y0 = margin, margin
    x1, y1 = image_size - margin, image_size - margin
    base = torch.tensor([x0, y0, x1, y1], dtype=torch.float32, device=device)
    boxes = base.repeat(batch_size, box_num, 1)
    if box_num > 1:
        for idx in range(box_num):
            offset = idx * 2
            boxes[:, idx, 0] = max(0, x0 - offset)
            boxes[:, idx, 1] = max(0, y0 - offset)
            boxes[:, idx, 2] = min(image_size - 1, x1 + offset)
            boxes[:, idx, 3] = min(image_size - 1, y1 + offset)
    return boxes


def forward_once(model, image, boxes, image_size, multimask):
    image_embeddings = model.image_encoder(image)
    sparse_embeddings, dense_embeddings = model.prompt_encoder(
        points=None,
        boxes=boxes,
        masks=None,
    )
    low_res_masks, iou_predictions = model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=multimask,
    )
    if multimask:
        _, max_indexes = torch.max(iou_predictions, dim=1)
        selected_masks = []
        for idx, mask_idx in enumerate(max_indexes):
            selected_masks.append(low_res_masks[idx : idx + 1, mask_idx])
        low_res_masks = torch.stack(selected_masks, dim=0)
    return F.interpolate(low_res_masks, (image_size, image_size), mode="bilinear", align_corners=False)


def count_params(model):
    return sum(param.numel() for param in model.parameters()) / 1e6


def measure_flops(model, image, boxes, image_size, multimask):
    if profile is None or ProfilerActivity is None:
        return None
    activities = [ProfilerActivity.CPU]
    if image.is_cuda:
        activities.append(ProfilerActivity.CUDA)
    try:
        with profile(activities=activities, record_shapes=False, with_flops=True) as prof:
            with torch.inference_mode():
                output = forward_once(model, image, boxes, image_size, multimask)
                if output.is_cuda:
                    torch.cuda.synchronize(image.device)
        total_flops = 0
        for event in prof.key_averages():
            total_flops += getattr(event, "flops", 0) or 0
        if total_flops <= 0:
            return None
        return total_flops / 1e9
    except Exception:
        return None


def benchmark_fps(model, image, boxes, image_size, multimask, warmup, steps):
    with torch.inference_mode():
        for _ in range(warmup):
            output = forward_once(model, image, boxes, image_size, multimask)
            if output.is_cuda:
                torch.cuda.synchronize(image.device)

        start = time.perf_counter()
        for _ in range(steps):
            output = forward_once(model, image, boxes, image_size, multimask)
        if output.is_cuda:
            torch.cuda.synchronize(image.device)
        elapsed = time.perf_counter() - start
    return steps * image.shape[0] / elapsed, elapsed / steps * 1000.0


def benchmark_fps_repeated(model, image, boxes, image_size, multimask, warmup, steps, repeats):
    fps_values = []
    latency_values = []
    for _ in range(repeats):
        fps, latency_ms = benchmark_fps(model, image, boxes, image_size, multimask, warmup, steps)
        fps_values.append(fps)
        latency_values.append(latency_ms)
    return {
        "fps": round(statistics.mean(fps_values), 2),
        "fps_std": round(statistics.pstdev(fps_values), 2),
        "latency_ms": round(statistics.mean(latency_values), 3),
        "latency_ms_std": round(statistics.pstdev(latency_values), 3),
    }


def benchmark_variant(name, cli_args, *, checkpoint, encoder_adapter, use_dae, use_csgf):
    args = build_args(
        cli_args,
        checkpoint=checkpoint,
        encoder_adapter=encoder_adapter,
        use_dae=use_dae,
        use_csgf=use_csgf,
    )
    model = sam_model_registry[args.model_type](args).to(args.device)
    model.eval()

    image = torch.randn(cli_args.batch_size, 3, cli_args.image_size, cli_args.image_size, device=args.device)
    boxes = make_box_prompts(cli_args.batch_size, cli_args.box_num, cli_args.image_size, args.device)

    params_m = count_params(model)
    flops_g = measure_flops(model, image, boxes, cli_args.image_size, cli_args.multimask)
    perf_stats = benchmark_fps_repeated(
        model,
        image,
        boxes,
        cli_args.image_size,
        cli_args.multimask,
        cli_args.warmup,
        cli_args.steps,
        cli_args.repeats,
    )

    return {
        "name": name,
        "checkpoint": None if checkpoint is None else os.path.abspath(checkpoint),
        "encoder_adapter": encoder_adapter,
        "use_dae": use_dae,
        "use_csgf": use_csgf,
        "params_m": round(params_m, 2),
        "gflops": None if flops_g is None else round(flops_g, 2),
        **perf_stats,
    }


def main():
    cli_args = parse_args()
    set_seed(cli_args.seed)
    cli_args.work_dir = os.path.abspath(cli_args.work_dir)

    variants = [
        (
            "kam_dae_wo_csgf",
            {
                "checkpoint": None,
                "encoder_adapter": True,
                "use_dae": True,
                "use_csgf": False,
            },
        ),
        (
            "mscf_sam",
            {
                "checkpoint": cli_args.full_checkpoint,
                "encoder_adapter": True,
                "use_dae": True,
                "use_csgf": True,
            },
        ),
    ]

    results = []
    for name, kwargs in variants:
        results.append(benchmark_variant(name, cli_args, **kwargs))

    payload = {
        "device": f"cuda:{cli_args.gpu_id}" if cli_args.device.startswith("cuda") else cli_args.device,
        "image_size": cli_args.image_size,
        "batch_size": cli_args.batch_size,
        "box_num": cli_args.box_num,
        "multimask": cli_args.multimask,
        "warmup": cli_args.warmup,
        "steps": cli_args.steps,
        "repeats": cli_args.repeats,
        "variants": results,
        "note": "This benchmark isolates the inference-time overhead of CSGF between the KAM+DAE variant and MSCF-SAM; ITS only affects training.",
    }

    logs_dir = Path(cli_args.work_dir) / "logs"
    logs_dir.mkdir(exist_ok=True)
    output_path = Path(cli_args.output) if cli_args.output else logs_dir / "efficiency_benchmark.json"
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps({"saved": str(output_path), "variants": results}, indent=2))


if __name__ == "__main__":
    main()
