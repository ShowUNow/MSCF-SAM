"""Fine-grained best-epoch search with multi-GPU parallelism.

Training eval only runs every --eval_interval epochs, so the recorded
best may miss the true peak. This script takes a run directory, an epoch
range, and two (or more) GPUs, and evaluates every epoch in the range
using the paper-aligned box-prompt protocol (matches train.py's online
eval: prompt_type=box, iter_point=1, prompt_seed=42).

Each GPU worker builds the SAM model once and reuses it across epochs
by reloading state_dict, so the per-epoch overhead is just the forward
pass on the test set (~60s for ACDC on one GPU).

Usage:
    python scripts/fine_search_best_epoch.py \\
        --run_name acdc_xsam_ch4 \\
        --dataset_type acdc \\
        --data_path prepared_data/acdc_xsam_ch4 \\
        --epoch_start 266 --epoch_end 300 \\
        --gpu_ids 0 1
"""

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.multiprocessing as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from segment_anything import sam_model_registry  # noqa: E402
from test import evaluate  # noqa: E402
from utils import set_seed  # noqa: E402


def build_eval_args(cli_args, gpu_id, sam_checkpoint):
    return types.SimpleNamespace(
        work_dir=cli_args.work_dir,
        run_name=cli_args.run_name,
        batch_size=1,
        num_workers=cli_args.num_workers,
        image_size=256,
        device=f"cuda:{gpu_id}",
        gpu_id=gpu_id,
        data_path=cli_args.data_path,
        dataset_type=cli_args.dataset_type,
        metrics=["dice", "HD"],
        model_type="vit_b",
        sam_checkpoint=sam_checkpoint,
        prompt_type="box",
        point_num=1,
        box_num=cli_args.box_num,
        point_sampling_mode="positive",
        prompt_seed=42,
        iter_point=1,
        error_point_num=3,
        multimask=True,
        encoder_adapter=True,
        use_dae=True,
        use_csgf=True,
        use_mask_prompt=False,
        prompt_path=None,
        save_pred=False,
        accumulate_points=True,
        keep_boxes_in_interaction=True,
        seed=42,
        save_prompt_cache=False,
    )


def load_state_dict_like_build_sam(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=False)


def worker(gpu_id, epoch_list, cli_args, result_queue, progress_queue):
    set_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(gpu_id)

    model_dir = os.path.join(cli_args.models_dir, cli_args.run_name)

    first_ckpt = os.path.join(model_dir, f"epoch{epoch_list[0]}.pth")
    args = build_eval_args(cli_args, gpu_id, first_ckpt)
    model = sam_model_registry[args.model_type](args).to(args.device)

    for idx, epoch in enumerate(epoch_list):
        if idx > 0:
            ckpt_path = os.path.join(model_dir, f"epoch{epoch}.pth")
            load_state_dict_like_build_sam(model, ckpt_path, args.device)

        t0 = time.time()
        result = evaluate(args, model, verbose=False)
        elapsed = time.time() - t0

        per_class = {
            name: {
                "dice": float(entry["dice"]),
                "HD": float(entry["HD"]),
                "num": int(entry.get("num", 0)),
            }
            for name, entry in result["per_class"].items()
            if name != "mean"
        }
        record = {
            "epoch": epoch,
            "gpu": gpu_id,
            "dice": float(result["mean"]["dice"]),
            "HD": float(result["mean"]["HD"]),
            "loss": float(result["loss"]),
            "per_class": per_class,
            "seconds": round(elapsed, 1),
        }
        result_queue.put(record)
        progress_queue.put(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_name", required=True, help="name of the models/<run_name> directory")
    parser.add_argument("--dataset_type", required=True, choices=["synapse", "btcv", "acdc", "kvasir", "generic"])
    parser.add_argument("--data_path", required=True, help="prepared_data/<dataset>_xsam_ch4")
    parser.add_argument("--epoch_start", type=int, required=True)
    parser.add_argument("--epoch_end", type=int, required=True)
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--box_num", type=int, default=1, help="must match training's box_num")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--models_dir", type=str, default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--work_dir", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--output", type=str, default=None,
                        help="output JSON (default: logs/<run_name>_fine_search_<start>_<end>.json)")
    parser.add_argument("--top_k", type=int, default=10, help="how many top epochs to print")
    args = parser.parse_args()

    if args.epoch_end < args.epoch_start:
        parser.error("--epoch_end must be >= --epoch_start")

    model_dir = os.path.join(args.models_dir, args.run_name)
    if not os.path.isdir(model_dir):
        parser.error(f"model dir not found: {model_dir}")

    all_epochs = list(range(args.epoch_start, args.epoch_end + 1))
    missing = [ep for ep in all_epochs if not os.path.isfile(os.path.join(model_dir, f"epoch{ep}.pth"))]
    if missing:
        parser.error(f"missing epoch checkpoints: {missing}")

    if args.output is None:
        log_dir = PROJECT_ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        args.output = str(log_dir / f"{args.run_name}_fine_search_{args.epoch_start}_{args.epoch_end}.json")

    partitions = [all_epochs[i::len(args.gpu_ids)] for i in range(len(args.gpu_ids))]

    print(f"[info] run={args.run_name}  dataset={args.dataset_type}  box_num={args.box_num}")
    print(f"[info] evaluating {len(all_epochs)} epochs ({args.epoch_start}-{args.epoch_end}) across {len(args.gpu_ids)} GPUs")
    for gpu_id, part in zip(args.gpu_ids, partitions):
        print(f"       gpu {gpu_id}: {len(part)} epochs -> {part[:3]}{'...' if len(part) > 3 else ''}")

    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()
    progress_queue = mp.Queue()
    procs = []
    for gpu_id, epoch_list in zip(args.gpu_ids, partitions):
        if not epoch_list:
            continue
        p = mp.Process(target=worker, args=(gpu_id, epoch_list, args, result_queue, progress_queue))
        p.start()
        procs.append(p)

    results = []
    total = len(all_epochs)
    t_start = time.time()
    while len(results) < total:
        record = result_queue.get()
        results.append(record)
        done = len(results)
        eta = (time.time() - t_start) / done * (total - done)
        print(f"[{done:3d}/{total}] gpu{record['gpu']} ep{record['epoch']:3d}: "
              f"dice={record['dice']:.4f}  HD={record['HD']:.4f}  "
              f"({record['seconds']:.1f}s, eta {eta:.0f}s)", flush=True)

    for p in procs:
        p.join()

    results.sort(key=lambda r: r["epoch"])
    ranked = sorted(results, key=lambda r: -r["dice"])
    best = ranked[0]

    print("\n=== Top epochs by dice ===")
    for r in ranked[: args.top_k]:
        per = "  ".join(f"{name[:3]}={v['dice']:.4f}" for name, v in r["per_class"].items())
        print(f"  ep{r['epoch']:3d}  dice={r['dice']:.4f}  HD={r['HD']:.4f}   {per}")

    print(f"\n[best] epoch {best['epoch']}  dice={best['dice']:.4f}  HD={best['HD']:.4f}")

    payload = {
        "run_name": args.run_name,
        "dataset_type": args.dataset_type,
        "data_path": args.data_path,
        "box_num": args.box_num,
        "epoch_range": [args.epoch_start, args.epoch_end],
        "gpu_ids": args.gpu_ids,
        "best": best,
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
