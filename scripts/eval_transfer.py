"""Evaluate a trained checkpoint on a different target dataset.

This script reuses test.evaluate() with the paper-aligned box-prompt protocol
and stores the result as a self-contained JSON record under logs/.
"""

import argparse
import json
import os
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from segment_anything import sam_model_registry  # noqa: E402
from test import evaluate  # noqa: E402
from utils import resolve_data_root, resolve_device, set_seed, str2bool  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--run_name", type=str, required=True, help="label used in the saved JSON")
    parser.add_argument("--source_name", type=str, required=True, help="source checkpoint tag, e.g. btcv_xsam_ch4_ep300")
    parser.add_argument("--sam_checkpoint", type=str, required=True, help="checkpoint to evaluate")
    parser.add_argument("--data_path", type=str, required=True, help="prepared_data/<target_dataset>")
    parser.add_argument(
        "--dataset_type",
        type=str,
        required=True,
        choices=["synapse", "btcv", "acdc", "kvasir", "generic"],
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prompt_type", type=str, default="box", choices=["box", "point", "box_and_point"])
    parser.add_argument("--point_num", type=int, default=1)
    parser.add_argument("--box_num", type=int, default=1)
    parser.add_argument("--point_sampling_mode", type=str, default="positive")
    parser.add_argument("--prompt_seed", type=int, default=42)
    parser.add_argument("--iter_point", type=int, default=1)
    parser.add_argument("--error_point_num", type=int, default=3)
    parser.add_argument("--multimask", type=str2bool, default=True)
    parser.add_argument("--encoder_adapter", type=str2bool, default=True)
    parser.add_argument("--use_dae", type=str2bool, default=True)
    parser.add_argument("--use_csgf", type=str2bool, default=True)
    parser.add_argument("--use_mask_prompt", type=str2bool, default=False)
    parser.add_argument("--accumulate_points", type=str2bool, default=True)
    parser.add_argument("--keep_boxes_in_interaction", type=str2bool, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.work_dir = os.path.abspath(args.work_dir)
    args.data_path = resolve_data_root(args.data_path, args.work_dir)
    args.sam_checkpoint = os.path.abspath(args.sam_checkpoint)
    args.device = resolve_device(args.device, args.gpu_id)

    eval_args = types.SimpleNamespace(
        work_dir=args.work_dir,
        run_name=args.run_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        device=args.device,
        gpu_id=args.gpu_id,
        data_path=args.data_path,
        dataset_type=args.dataset_type,
        metrics=["dice", "HD"],
        model_type="vit_b",
        sam_checkpoint=args.sam_checkpoint,
        prompt_type=args.prompt_type,
        point_num=args.point_num,
        box_num=args.box_num,
        point_sampling_mode=args.point_sampling_mode,
        prompt_seed=args.prompt_seed,
        iter_point=args.iter_point,
        error_point_num=args.error_point_num,
        multimask=args.multimask,
        encoder_adapter=args.encoder_adapter,
        use_dae=args.use_dae,
        use_csgf=args.use_csgf,
        use_mask_prompt=args.use_mask_prompt,
        prompt_path=None,
        save_pred=False,
        accumulate_points=args.accumulate_points,
        keep_boxes_in_interaction=args.keep_boxes_in_interaction,
        seed=args.seed,
        save_prompt_cache=False,
    )

    model = sam_model_registry[eval_args.model_type](eval_args).to(eval_args.device)
    result = evaluate(eval_args, model, verbose=False)

    logs_dir = Path(args.work_dir) / "logs"
    logs_dir.mkdir(exist_ok=True)
    output_path = Path(args.output) if args.output else logs_dir / f"{args.run_name}.json"
    payload = {
        "run_name": args.run_name,
        "source_name": args.source_name,
        "checkpoint": args.sam_checkpoint,
        "target_dataset": args.dataset_type,
        "data_path": args.data_path,
        "prompt_type": args.prompt_type,
        "point_num": args.point_num,
        "box_num": args.box_num,
        "iter_point": args.iter_point,
        "point_sampling_mode": args.point_sampling_mode,
        "prompt_seed": args.prompt_seed,
        "device": args.device,
        "mean": result["mean"],
        "loss": result["loss"],
        "per_class": result["per_class"],
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps({"saved": str(output_path), "mean": result["mean"], "loss": result["loss"]}, indent=2))


if __name__ == "__main__":
    main()
