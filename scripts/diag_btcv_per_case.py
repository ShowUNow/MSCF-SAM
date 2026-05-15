"""Per-sample diagnostic for BTCV: dump DSC / HD95 plus structural stats."""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import label
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from DataLoader import TestingDataset
from metrics import _binary_hd95
from segment_anything import sam_model_registry
from test import (
    build_initial_prompts,
    build_model_input,
    get_label_name,
    postprocess_masks,
    prompt_and_decoder,
    to_device,
    unpack_original_size,
)
from utils import resolve_device, set_seed, str2bool


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sam_checkpoint", required=True)
    p.add_argument("--data_path", default="/data3/HHP/KD-SAM/prepared_data/btcv_xsam_ch4")
    p.add_argument("--prompt_path", default=None,
                   help="set to None to rebuild boxes on the fly (honors new union-bbox logic)")
    p.add_argument("--model_type", default="vit_b")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--prompt_type", default="box")
    p.add_argument("--point_num", type=int, default=1)
    p.add_argument("--box_num", type=int, default=1)
    p.add_argument("--iter_point", type=int, default=1)
    p.add_argument("--multimask", type=str2bool, default=True)
    p.add_argument("--encoder_adapter", type=str2bool, default=True)
    p.add_argument("--use_dae", type=str2bool, default=True)
    p.add_argument("--use_csgf", type=str2bool, default=True)
    p.add_argument("--use_mask_prompt", type=str2bool, default=False)
    p.add_argument("--keep_boxes_in_interaction", type=str2bool, default=True)
    p.add_argument("--accumulate_points", type=str2bool, default=True)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--output", default="/data3/HHP/KD-SAM/logs/btcv_per_case_diag.json")
    args = p.parse_args()
    args.device = resolve_device("cuda", args.gpu_id)
    args.work_dir = PROJECT_ROOT
    args.dataset_type = "btcv"
    args.batch_size = 1
    return args


def dice_score(pred_bin, gt_bin, eps=1e-7):
    inter = float((pred_bin & gt_bin).sum())
    return (2 * inter + eps) / (pred_bin.sum() + gt_bin.sum() + eps)


def hd95(pred_bin, gt_bin):
    if pred_bin.sum() > 0 and gt_bin.sum() > 0:
        return _binary_hd95(pred_bin, gt_bin)
    if pred_bin.sum() > 0 and gt_bin.sum() == 0:
        return 0.0
    return 0.0


def main():
    args = parse_args()
    set_seed(42)
    model = sam_model_registry[args.model_type](args).to(args.device).eval()

    ds = TestingDataset(
        data_path=args.data_path,
        image_size=args.image_size,
        mode="test",
        requires_name=True,
        point_num=args.point_num,
        return_ori_mask=True,
        prompt_path=args.prompt_path,
        box_num=args.box_num,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    per_case = []
    for batched in tqdm(loader):
        batched = to_device(batched, args.device)
        name = batched["name"][0]
        cls = get_label_name(name, "btcv")

        ori_labels = batched["ori_label"]
        original_size = batched["original_size"]
        ori_h, ori_w = unpack_original_size(original_size)

        with torch.no_grad():
            image_emb = model.image_encoder(batched["image"])

        prompt_state = build_initial_prompts(batched, args.prompt_type)
        model_input = build_model_input(batched, prompt_state)
        _, low_res, _ = prompt_and_decoder(args, model_input, model, image_emb)

        masks, _ = postprocess_masks(low_res, args.image_size, original_size)
        prob = torch.sigmoid(masks)[0, 0].cpu().numpy()
        pred_bin = (prob > 0.5).astype(np.uint8)
        gt_bin = ori_labels[0, 0].cpu().numpy().astype(np.uint8)

        gt_lbl = label(gt_bin)
        pred_lbl = label(pred_bin)
        n_gt = int(gt_lbl.max())
        n_pred = int(pred_lbl.max())

        # box info (in 256 space)
        box = batched["boxes"][0, 0].cpu().tolist()
        x0, y0, x1, y1 = box
        box_area_256 = max(0.0, (x1 - x0)) * max(0.0, (y1 - y0))

        dsc = dice_score(pred_bin.astype(bool), gt_bin.astype(bool))
        hd = hd95(pred_bin.astype(bool), gt_bin.astype(bool))

        per_case.append({
            "name": name,
            "class": cls,
            "dsc": round(dsc, 4),
            "hd95": round(float(hd), 4),
            "gt_components": n_gt,
            "pred_components": n_pred,
            "gt_area_px": int(gt_bin.sum()),
            "pred_area_px": int(pred_bin.sum()),
            "box_256_xyxy": [round(v, 2) for v in box],
            "box_area_256": round(box_area_256, 2),
            "ori_hw": [ori_h, ori_w],
        })

    # aggregate
    by_cls = defaultdict(list)
    for r in per_case:
        by_cls[r["class"]].append(r)

    summary = {}
    for cls, rows in by_cls.items():
        dscs = [r["dsc"] for r in rows]
        hds = [r["hd95"] for r in rows]
        summary[cls] = {
            "n": len(rows),
            "dsc_mean": round(float(np.mean(dscs)), 4),
            "hd95_mean": round(float(np.mean(hds)), 4),
            "hd95_p50": round(float(np.percentile(hds, 50)), 4),
            "hd95_p90": round(float(np.percentile(hds, 90)), 4),
            "hd95_max": round(float(np.max(hds)), 4),
            "dsc_min": round(float(np.min(dscs)), 4),
            "multi_comp_gt_cases": int(sum(1 for r in rows if r["gt_components"] > 1)),
        }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_case": per_case}, f, indent=2)

    print("\n=== Summary (BTCV box prompt) ===")
    print(f"{'class':22s} {'N':>4} {'DSC':>7} {'HD95':>8} {'HDp90':>8} {'HDmax':>8} {'multiGT':>7} {'DSCmin':>7}")
    for cls, s in sorted(summary.items(), key=lambda kv: -kv[1]["hd95_mean"]):
        print(f"{cls:22s} {s['n']:>4d} {s['dsc_mean']:>7.4f} {s['hd95_mean']:>8.3f} "
              f"{s['hd95_p90']:>8.3f} {s['hd95_max']:>8.3f} {s['multi_comp_gt_cases']:>7d} {s['dsc_min']:>7.4f}")
    print(f"\nWrote: {args.output}")


if __name__ == "__main__":
    main()
