import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from DataLoader import TestingDataset
from metrics import SegMetrics
from segment_anything import sam_model_registry
from utils import (
    FocalDiceLoss,
    merge_point_prompts,
    resolve_data_root,
    resolve_device,
    save_masks,
    select_next_points,
    set_seed,
    str2bool,
)


def unwrap_parallel_module(module):
    return module.module if hasattr(module, "module") else module


def parse_args():
    parser = argparse.ArgumentParser()
    project_root = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument("--work_dir", type=str, default=project_root, help="work dir")
    parser.add_argument("--run_name", type=str, default="kd-sam-ch4", help="run name")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--image_size", type=int, default=256, help="image size")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU index used when device is cuda")
    parser.add_argument("--data_path", type=str, default="data_demo", help="test data path")
    parser.add_argument("--dataset_type", type=str, default="synapse", choices=["synapse", "btcv", "acdc", "kvasir", "generic"])
    parser.add_argument("--metrics", nargs="+", default=["HD", "dice"], help="metrics")
    parser.add_argument("--model_type", type=str, default="vit_b", help="sam model type")
    parser.add_argument("--sam_checkpoint", type=str, default=None, help="checkpoint path")
    parser.add_argument("--prompt_type", type=str, default="box", choices=["box", "point", "box_and_point"])
    parser.add_argument("--point_num", type=int, default=1, help="initial point count")
    parser.add_argument("--box_num", type=int, default=1, help="box prompt count per mask (must match training)")
    parser.add_argument(
        "--point_sampling_mode",
        type=str,
        default="positive",
        choices=["positive", "positive_center", "mixed"],
        help="point prompt sampling strategy used when prompt_path is not provided",
    )
    parser.add_argument(
        "--prompt_seed",
        type=int,
        default=42,
        help="base seed used to build deterministic point prompts when prompt_path is not provided",
    )
    parser.add_argument("--iter_point", type=int, default=1, help="iterative prompt rounds")
    parser.add_argument("--error_point_num", type=int, default=3, help="new points selected from error region")
    parser.add_argument("--multimask", type=str2bool, default=True, help="output multimask")
    parser.add_argument("--encoder_adapter", type=str2bool, default=True, help="use KAM")
    parser.add_argument("--use_dae", type=str2bool, default=True, help="use DAE branch")
    parser.add_argument("--use_csgf", type=str2bool, default=True, help="use CSGF fusion")
    parser.add_argument("--use_mask_prompt", type=str2bool, default=False, help="keep mask prompt branch")
    parser.add_argument("--prompt_path", type=str, default=None, help="fixed prompt path")
    parser.add_argument("--save_pred", type=str2bool, default=False, help="save predicted masks")
    parser.add_argument("--accumulate_points", type=str2bool, default=True, help="accumulate iterative points")
    parser.add_argument("--keep_boxes_in_interaction", type=str2bool, default=True, help="keep boxes during iterative refinement")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    if args.iter_point > 1 and args.prompt_type == "box":
        args.keep_boxes_in_interaction = True
    args.device = resolve_device(args.device, args.gpu_id)
    return args


def to_device(batch_input, device):
    device_input = {}
    for key, value in batch_input.items():
        if value is None:
            device_input[key] = None
        elif key in {"image", "label", "ori_label"}:
            device_input[key] = value.float().to(device)
        elif isinstance(value, (list, tuple, torch.Size)):
            device_input[key] = value
        else:
            device_input[key] = value.to(device)
    return device_input


def unpack_original_size(original_size):
    if isinstance(original_size, tuple) and len(original_size) == 2:
        return int(original_size[0]), int(original_size[1])
    if isinstance(original_size, list):
        if len(original_size) == 2 and all(torch.is_tensor(item) for item in original_size):
            return int(original_size[0][0]), int(original_size[1][0])
        if len(original_size) == 1:
            return unpack_original_size(original_size[0])
        if len(original_size) == 2:
            return int(original_size[0]), int(original_size[1])
    if torch.is_tensor(original_size):
        values = original_size.flatten().tolist()
        if len(values) >= 2:
            return int(values[0]), int(values[1])
    raise ValueError(f"Unsupported original size format: {original_size}")


def unpack_original_sizes_batch(original_size, batch_size):
    if batch_size == 1:
        return [unpack_original_size(original_size)]

    if isinstance(original_size, list):
        if len(original_size) == 2 and all(torch.is_tensor(item) for item in original_size):
            heights = original_size[0].flatten().tolist()
            widths = original_size[1].flatten().tolist()
            return [(int(h), int(w)) for h, w in zip(heights, widths)]
        if len(original_size) == batch_size:
            return [unpack_original_size(item) for item in original_size]

    if torch.is_tensor(original_size):
        if original_size.ndim >= 2 and original_size.shape[0] == batch_size:
            return [
                (int(original_size[idx, 0].item()), int(original_size[idx, 1].item()))
                for idx in range(batch_size)
            ]

    size = unpack_original_size(original_size)
    return [size for _ in range(batch_size)]


def postprocess_masks(low_res_masks, image_size, original_size):
    ori_h, ori_w = unpack_original_size(original_size)
    masks = F.interpolate(
        low_res_masks,
        (image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )

    if ori_h < image_size and ori_w < image_size:
        top = (image_size - ori_h) // 2
        left = (image_size - ori_w) // 2
        masks = masks[..., top : ori_h + top, left : ori_w + left]
        pad = (top, left)
    else:
        masks = F.interpolate(masks, (ori_h, ori_w), mode="bilinear", align_corners=False)
        pad = None
    return masks, pad


def ensure_uniform_original_sizes(original_sizes):
    first_size = original_sizes[0]
    for size in original_sizes[1:]:
        if size != first_size:
            raise ValueError(
                "batch_size > 1 currently requires all original sizes to match. "
                "Please use batch_size=1 for variable-size datasets such as ACDC/Kvasir."
            )
    return first_size


def prompt_and_decoder(args, batched_input, model, image_embeddings):
    if batched_input["point_coords"] is not None:
        points = (batched_input["point_coords"], batched_input["point_labels"])
    else:
        points = None

    prompt_encoder = model.prompt_encoder
    prompt_encoder_module = unwrap_parallel_module(prompt_encoder)
    with torch.no_grad():
        sparse_embeddings, dense_embeddings = prompt_encoder(
            points=points,
            boxes=batched_input.get("boxes", None),
            masks=None,
        )

        low_res_masks, iou_predictions = model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=prompt_encoder_module.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=args.multimask,
        )

    if args.multimask:
        max_values, max_indexes = torch.max(iou_predictions, dim=1)
        iou_predictions = max_values.unsqueeze(1)
        selected_masks = []
        for i, index in enumerate(max_indexes):
            selected_masks.append(low_res_masks[i : i + 1, index])
        low_res_masks = torch.stack(selected_masks, dim=0)

    masks = F.interpolate(
        low_res_masks,
        (args.image_size, args.image_size),
        mode="bilinear",
        align_corners=False,
    )
    return masks, low_res_masks, iou_predictions


def get_label_name(mask_name, dataset_type):
    stem = os.path.splitext(os.path.basename(mask_name))[0]
    slice_match = re.search(r"_slice\d+_(.+)$", stem)
    if slice_match is not None and dataset_type in {"synapse", "acdc"}:
        return slice_match.group(1)

    if dataset_type == "btcv":
        btcv_match = re.search(r"__(.+)$", stem)
        if btcv_match is not None:
            organ_name = btcv_match.group(1)
            if organ_name in {"left_adrenal_gland", "right_adrenal_gland"}:
                return "adrenal_gland"
            return organ_name
        return stem

    if dataset_type == "synapse":
        return stem
    if dataset_type == "acdc":
        return stem
    if dataset_type == "kvasir":
        return "polyp"
    return stem


def build_prompt_cache_path(args):
    prompt_parts = [args.dataset_type, args.prompt_type]
    if args.prompt_type in {"point", "box_and_point"}:
        prompt_parts.extend(
            [
                args.point_sampling_mode,
                f"{args.point_num}pt",
                f"seed{args.prompt_seed}",
            ]
        )
    prompt_parts.append(f"{args.image_size}")
    prompt_name = "_".join(prompt_parts) + "_prompt.json"
    return os.path.join(args.work_dir, prompt_name)


def build_initial_prompts(batched_input, prompt_type):
    prompt_state = {
        "boxes": batched_input["boxes"],
        "point_coords": batched_input["point_coords"],
        "point_labels": batched_input["point_labels"],
    }
    if prompt_type == "box":
        prompt_state["point_coords"] = None
        prompt_state["point_labels"] = None
    elif prompt_type == "point":
        prompt_state["boxes"] = None
    return prompt_state


def build_model_input(batched_input, prompt_state):
    model_input = dict(batched_input)
    model_input["boxes"] = prompt_state.get("boxes")
    model_input["point_coords"] = prompt_state.get("point_coords")
    model_input["point_labels"] = prompt_state.get("point_labels")
    model_input["mask_inputs"] = None
    return model_input


def evaluate(args, model, verbose=True):
    """Run full-test-set evaluation and return aggregated metrics.

    Returns a dict with keys:
        mean_metrics: list[float] in the same order as args.metrics
        per_class:    dict[label_name -> {metric_name: value, "num": count}]
        mean:         dict[metric_name -> value]
        loss:         float
    """
    criterion = FocalDiceLoss(focal_weight=1.0, dice_weight=5.0)

    test_dataset = TestingDataset(
        data_path=args.data_path,
        image_size=args.image_size,
        mode="test",
        requires_name=True,
        point_num=args.point_num,
        return_ori_mask=True,
        prompt_path=args.prompt_path,
        point_sampling_mode=args.point_sampling_mode,
        point_seed=args.prompt_seed,
        box_num=args.box_num,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
    )
    if verbose:
        print("Test data:", len(test_loader))

    model.eval()
    test_loss = []
    test_iter_metrics = [0.0] * len(args.metrics)
    prompt_dict = {}
    def score_factory():
        item = {metric: 0.0 for metric in args.metrics}
        item["num"] = 0
        return item

    score = defaultdict(score_factory)

    disable_tqdm = os.environ.get("TQDM_DISABLE", "0") == "1"
    for batched_input in tqdm(test_loader, disable=disable_tqdm):
        batched_input = to_device(batched_input, args.device)
        batch_size = batched_input["image"].shape[0]
        ori_labels = batched_input["ori_label"]
        labels = batched_input["label"]
        original_size = batched_input["original_size"]
        original_sizes = unpack_original_sizes_batch(original_size, batch_size)
        if batch_size > 1:
            ensure_uniform_original_sizes(original_sizes)
        img_names = list(batched_input["name"])
        label_names = [get_label_name(img_name, args.dataset_type) for img_name in img_names]

        if args.prompt_path is None:
            boxes_cpu = batched_input["boxes"].cpu()
            point_coords_cpu = (
                None if batched_input["point_coords"] is None else batched_input["point_coords"].cpu()
            )
            point_labels_cpu = (
                None if batched_input["point_labels"] is None else batched_input["point_labels"].cpu()
            )
            for batch_idx, img_name in enumerate(img_names):
                prompt_dict[img_name] = {
                    "boxes": boxes_cpu[batch_idx].tolist(),
                    "point_coords": None
                    if point_coords_cpu is None
                    else point_coords_cpu[batch_idx].tolist(),
                    "point_labels": None
                    if point_labels_cpu is None
                    else point_labels_cpu[batch_idx].tolist(),
                }

        with torch.no_grad():
            image_embeddings = model.image_encoder(batched_input["image"])

        prompt_state = build_initial_prompts(batched_input, args.prompt_type)
        low_res_masks = None

        for iter_idx in range(args.iter_point):
            model_input = build_model_input(batched_input, prompt_state)
            masks, low_res_masks, iou_predictions = prompt_and_decoder(
                args, model_input, model, image_embeddings
            )

            if iter_idx == args.iter_point - 1:
                break

            next_coords, next_labels = select_next_points(
                masks, labels, point_num=args.error_point_num
            )
            next_coords = next_coords.to(args.device)
            next_labels = next_labels.to(args.device)

            if args.accumulate_points:
                point_coords, point_labels = merge_point_prompts(
                    prompt_state.get("point_coords"),
                    prompt_state.get("point_labels"),
                    next_coords,
                    next_labels,
                )
            else:
                point_coords, point_labels = next_coords, next_labels

            prompt_state["point_coords"] = point_coords
            prompt_state["point_labels"] = point_labels
            if args.prompt_type == "point" or not args.keep_boxes_in_interaction:
                prompt_state["boxes"] = None

        masks, pad = postprocess_masks(low_res_masks, args.image_size, original_sizes[0])
        if args.save_pred:
            save_path = os.path.join(args.work_dir, args.run_name, f"{args.prompt_type}_prompt")
            for batch_idx, img_name in enumerate(img_names):
                visual_points = None
                if prompt_state.get("point_coords") is not None:
                    visual_points = (
                        prompt_state["point_coords"][batch_idx : batch_idx + 1],
                        prompt_state["point_labels"][batch_idx : batch_idx + 1],
                    )
                boxes = None
                if prompt_state.get("boxes", None) is not None:
                    boxes = prompt_state["boxes"][batch_idx : batch_idx + 1]
                save_masks(
                    masks[batch_idx : batch_idx + 1],
                    save_path,
                    img_name,
                    args.image_size,
                    original_sizes[batch_idx],
                    pad,
                    boxes,
                    visual_points,
                    True,
                )

        loss = criterion(masks, ori_labels)
        test_loss.append(loss.item())

        for batch_idx, label_name in enumerate(label_names):
            sample_masks = masks[batch_idx : batch_idx + 1]
            sample_labels = ori_labels[batch_idx : batch_idx + 1]
            batch_metrics = SegMetrics(sample_masks, sample_labels, args.metrics)
            batch_metrics = [float(f"{metric:.4f}") for metric in batch_metrics]
            for idx, metric_name in enumerate(args.metrics):
                test_iter_metrics[idx] += batch_metrics[idx]
                score[label_name][metric_name] += batch_metrics[idx]
            score[label_name]["num"] += 1

    for label_name in score:
        for metric_name in args.metrics:
            score[label_name][metric_name] = round(
                score[label_name][metric_name] / max(score[label_name]["num"], 1), 4
            )

    mean_metrics = []
    for metric_idx, metric_name in enumerate(args.metrics):
        metric_sum = 0.0
        for label_name in score:
            metric_sum += score[label_name][metric_name]
        mean_value = round(metric_sum / max(len(score), 1), 4)
        mean_metrics.append(mean_value)
        test_iter_metrics[metric_idx] = mean_value

    score["mean"] = {
        args.metrics[idx]: f"{mean_metrics[idx]:.4f}" for idx in range(len(args.metrics))
    }

    average_loss = float(np.mean(test_loss)) if test_loss else 0.0

    if verbose and args.prompt_path is None and getattr(args, "save_prompt_cache", True):
        prompt_cache_path = build_prompt_cache_path(args)
        with open(prompt_cache_path, "w") as f:
            json.dump(prompt_dict, f, indent=2)
        print(f"Prompt cache: {prompt_cache_path}")

    if verbose:
        print(f"Test loss: {average_loss:.4f}")
        for key, value in score.items():
            print(key, value)

    return {
        "mean_metrics": mean_metrics,
        "per_class": dict(score),
        "mean": {args.metrics[idx]: mean_metrics[idx] for idx in range(len(args.metrics))},
        "loss": average_loss,
    }


def main(args):
    set_seed(args.seed)
    args.work_dir = os.path.abspath(args.work_dir)
    args.data_path = resolve_data_root(args.data_path, args.work_dir)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    model = sam_model_registry[args.model_type](args).to(args.device)
    evaluate(args, model, verbose=True)


if __name__ == "__main__":
    main(parse_args())
