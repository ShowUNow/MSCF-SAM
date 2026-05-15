import argparse
import datetime
import json
import os
import random
import types
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch import optim
from torch.cuda.amp import GradScaler, autocast
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from DataLoader import TrainingDataset, stack_dict_batched
from metrics import SegMetrics
from segment_anything import sam_model_registry
from test import evaluate
from utils import (
    FocalDiceLoss,
    get_logger,
    merge_point_prompts,
    resolve_data_root,
    resolve_device,
    select_next_points,
    set_seed,
    str2bool,
)


def parse_gpu_ids(gpu_id: int, gpu_ids_text: Optional[str], world_size: int) -> List[int]:
    if gpu_ids_text:
        gpu_ids = [int(part.strip()) for part in gpu_ids_text.split(",") if part.strip()]
    elif world_size > 1:
        gpu_ids = list(range(world_size))
    else:
        gpu_ids = [gpu_id]

    if not gpu_ids:
        raise ValueError("At least one GPU id must be provided.")
    return gpu_ids


def unwrap_parallel_module(module):
    return module.module if hasattr(module, "module") else module


def normalize_state_dict_keys(state_dict):
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        normalized[key.replace(".module.", ".")] = value
    return normalized


def is_main_process(args) -> bool:
    return not args.distributed or args.rank == 0


def setup_distributed(args) -> None:
    if not args.distributed:
        return
    torch.cuda.set_device(args.current_gpu_id)
    dist.init_process_group(backend="nccl")


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_for_ddp(model, args):
    if not args.distributed:
        return model

    ddp_kwargs = {
        "device_ids": [args.current_gpu_id],
        "output_device": args.current_gpu_id,
        "find_unused_parameters": True,
        "broadcast_buffers": False,
    }
    model.image_encoder = DDP(model.image_encoder, **ddp_kwargs)
    model.prompt_encoder = DDP(model.prompt_encoder, **ddp_kwargs)
    model.mask_decoder = DDP(model.mask_decoder, **ddp_kwargs)
    return model


def unwrap_model_components_for_eval(model):
    wrapped_components = {}
    for name in ("image_encoder", "prompt_encoder", "mask_decoder"):
        component = getattr(model, name)
        if hasattr(component, "module"):
            wrapped_components[name] = component
            setattr(model, name, component.module)
    return wrapped_components


def restore_model_components(model, wrapped_components) -> None:
    for name, component in wrapped_components.items():
        setattr(model, name, component)


def parse_args():
    parser = argparse.ArgumentParser()

    project_root = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--work_dir", type=str, default=project_root, help="work dir")
    parser.add_argument("--run_name", type=str, default="kd-sam-ch4", help="run model name")
    parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="per-GPU train batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--image_size", type=int, default=256, help="image_size")
    parser.add_argument("--mask_num", type=int, default=5, help="mask count sampled from each image")
    parser.add_argument("--box_num", type=int, default=1, help="box prompt count per mask (multi-component: top-K by area)")
    parser.add_argument("--data_path", type=str, default="data_demo", help="train data path")
    parser.add_argument("--metrics", nargs="+", default=["dice", "iou"], help="metrics")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU index used when device is cuda")
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default=None,
        help='comma-separated GPU ids for multi-GPU training, e.g. "0,1"; use with torchrun',
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--resume", type=str, default=None, help="resume checkpoint path")
    parser.add_argument("--model_type", type=str, default="vit_b", help="sam model_type")
    parser.add_argument("--sam_checkpoint", type=str, default=None, help="SAM pretrain checkpoint")
    parser.add_argument("--iter_point", type=int, default=5, help="interactive rounds per batch")
    parser.add_argument("--error_point_num", type=int, default=3, help="points sampled from error region")
    parser.add_argument(
        "--initial_prompt",
        type=str,
        choices=["box", "point", "box_and_point", "random"],
        default="random",
    )
    parser.add_argument(
        "--point_prompt_prob",
        type=float,
        default=0.5,
        help="probability of choosing point prompt when initial_prompt=random",
    )
    parser.add_argument("--lr_scheduler", type=str2bool, default=True, help="use lr scheduler")
    parser.add_argument(
        "--lr_milestones",
        nargs="*",
        type=int,
        default=None,
        help="absolute epoch milestones for MultiStepLR",
    )
    parser.add_argument("--lr_gamma", type=float, default=0.5, help="scheduler decay factor")
    parser.add_argument("--multimask", type=str2bool, default=True, help="output multimask")
    parser.add_argument("--encoder_adapter", type=str2bool, default=True, help="use KAM")
    parser.add_argument("--use_dae", type=str2bool, default=True, help="use DAE branch")
    parser.add_argument("--use_csgf", type=str2bool, default=True, help="use CSGF fusion")
    parser.add_argument("--use_mask_prompt", type=str2bool, default=False, help="keep mask prompt branch")
    parser.add_argument("--use_interactive", type=str2bool, default=True, help="use interactive training")
    parser.add_argument("--keep_boxes_in_interaction", type=str2bool, default=True, help="keep box prompts during iterative refinement")
    parser.add_argument("--accumulate_points", type=str2bool, default=True, help="accumulate point prompts across rounds")
    parser.add_argument("--use_amp", type=str2bool, default=False, help="use amp")
    parser.add_argument(
        "--save_full_resume",
        type=str2bool,
        default=True,
        help="save a full checkpoint with optimizer/scheduler state for exact resume",
    )
    parser.add_argument(
        "--resume_checkpoint_name",
        type=str,
        default="resume_latest.pth",
        help="filename used for the full resume checkpoint",
    )
    parser.add_argument(
        "--epoch_checkpoint_interval",
        type=int,
        default=1,
        help="save lightweight epoch checkpoints every N epochs",
    )
    parser.add_argument(
        "--save_all_epochs_after",
        type=int,
        default=0,
        help="when > 0, save every lightweight epoch checkpoint starting from this epoch",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--class_weights",
        type=str,
        default=None,
        help='comma-separated class=weight for mask sampling, e.g. "left_adrenal_gland=3,right_adrenal_gland=3,gallbladder=3,pancreas=2"',
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=0,
        help="evaluate on test set every N epochs (0 disables online evaluation)",
    )
    parser.add_argument(
        "--eval_start_epoch",
        type=int,
        default=0,
        help="start online evaluation from this epoch (1-indexed, inclusive)",
    )
    parser.add_argument(
        "--eval_dataset_type",
        type=str,
        default="generic",
        choices=["synapse", "btcv", "acdc", "kvasir", "generic"],
        help="dataset type used by the online evaluator (affects per-class naming)",
    )
    parser.add_argument(
        "--eval_metric",
        type=str,
        default="dice",
        help="primary metric for picking the best checkpoint",
    )
    parser.add_argument(
        "--eval_metric_mode",
        type=str,
        default="max",
        choices=["max", "min"],
        help="maximize or minimize the primary metric",
    )
    parser.add_argument(
        "--eval_metrics",
        nargs="+",
        default=["dice", "HD"],
        help="metrics computed during online evaluation",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="batch size used by the online evaluator",
    )
    parser.add_argument(
        "--cleanup_non_best_epochs",
        type=str2bool,
        default=False,
        help="delete non-best epoch*.pth after training to save disk space",
    )
    args = parser.parse_args()

    if args.resume is not None:
        args.sam_checkpoint = None
    if args.class_weights:
        parsed = {}
        for part in args.class_weights.split(","):
            part = part.strip()
            if not part:
                continue
            key, value = part.split("=")
            parsed[key.strip()] = float(value.strip())
        args.class_weights = parsed
    else:
        args.class_weights = None
    if args.epoch_checkpoint_interval < 1:
        raise ValueError("--epoch_checkpoint_interval must be >= 1.")
    if args.save_all_epochs_after < 0:
        raise ValueError("--save_all_epochs_after must be >= 0.")

    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.distributed = args.world_size > 1
    args.gpu_ids = parse_gpu_ids(args.gpu_id, args.gpu_ids, args.world_size)

    if args.distributed:
        if not args.device.startswith("cuda"):
            raise ValueError("Distributed training currently requires CUDA devices.")
        if len(args.gpu_ids) != args.world_size:
            raise ValueError(
                f"WORLD_SIZE={args.world_size} but gpu_ids={args.gpu_ids}. "
                "Please make them match."
            )
        args.current_gpu_id = args.gpu_ids[args.local_rank]
    else:
        if len(args.gpu_ids) > 1:
            raise ValueError(
                "Multi-GPU training requires launching with torchrun. "
                'Example: torchrun --nproc_per_node=2 train.py --gpu_ids "0,1" ...'
            )
        args.current_gpu_id = args.gpu_ids[0]

    args.device = resolve_device(args.device, args.current_gpu_id)
    return args


def to_device(batch_input, device):
    device_input = {}
    for key, value in batch_input.items():
        if value is None:
            device_input[key] = None
        elif key in {"image", "label"}:
            device_input[key] = value.float().to(device)
        elif isinstance(value, (list, torch.Size, tuple)):
            device_input[key] = value
        else:
            device_input[key] = value.to(device)
    return device_input


def repeat_image_embeddings(image_embeddings, repeats):
    if repeats <= 1:
        return image_embeddings
    return image_embeddings.repeat_interleave(repeats, dim=0)


def get_prompt_state(batched_input, prompt_mode):
    prompt_state = {
        "boxes": batched_input["boxes"],
        "point_coords": batched_input["point_coords"],
        "point_labels": batched_input["point_labels"],
    }
    if prompt_mode == "box":
        prompt_state["point_coords"] = None
        prompt_state["point_labels"] = None
    elif prompt_mode == "point":
        prompt_state["boxes"] = None
    return prompt_state


def resolve_prompt_mode(initial_prompt: str, point_prompt_prob: float) -> str:
    if initial_prompt != "random":
        return initial_prompt
    return "point" if random.random() < point_prompt_prob else "box"


def default_lr_milestones(total_epochs: int):
    if total_epochs >= 30:
        milestones = [int(total_epochs * 0.6), int(total_epochs * 0.85)]
    else:
        milestones = [max(1, total_epochs // 2), max(2, int(total_epochs * 0.75))]
    return sorted({milestone for milestone in milestones if 0 < milestone < total_epochs})


def build_prompt_input(batched_input, prompt_state):
    model_input = dict(batched_input)
    model_input["boxes"] = prompt_state.get("boxes")
    model_input["point_coords"] = prompt_state.get("point_coords")
    model_input["point_labels"] = prompt_state.get("point_labels")
    model_input["mask_inputs"] = None
    return model_input


def configure_round_zero_training(model):
    for _, value in model.named_parameters():
        value.requires_grad = False

    for name, value in model.image_encoder.named_parameters():
        if any(
            token in name
            for token in ("Adapter", "cnn_embed", "dae_blocks", "stage_fusions")
        ):
            value.requires_grad = True

    for _, value in model.prompt_encoder.named_parameters():
        value.requires_grad = True
    for _, value in model.mask_decoder.named_parameters():
        value.requires_grad = True


def configure_prompt_decoder_training(model):
    for _, value in model.named_parameters():
        value.requires_grad = False
    for _, value in model.prompt_encoder.named_parameters():
        value.requires_grad = True
    for _, value in model.mask_decoder.named_parameters():
        value.requires_grad = True


def prompt_and_decoder(args, batched_input, model, image_embeddings):
    if batched_input["point_coords"] is not None:
        points = (batched_input["point_coords"], batched_input["point_labels"])
    else:
        points = None

    prompt_encoder = model.prompt_encoder
    prompt_encoder_module = unwrap_parallel_module(prompt_encoder)
    sparse_embeddings, dense_embeddings = model.prompt_encoder(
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


def run_single_round(args, model, optimizer, scaler, criterion, batched_input, image_embeddings):
    model_input = build_prompt_input(batched_input["model_input"], batched_input["prompt_state"])
    with autocast(enabled=args.use_amp and args.device.startswith("cuda")):
        masks, low_res_masks, iou_predictions = prompt_and_decoder(args, model_input, model, image_embeddings)
        loss = criterion(masks, batched_input["labels"])

    optimizer.zero_grad(set_to_none=True)
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    return masks.detach(), low_res_masks.detach(), iou_predictions.detach(), loss.item()


def train_one_epoch(args, model, optimizer, scaler, train_loader, criterion):
    train_loader = tqdm(train_loader)
    train_losses = []
    train_iter_metrics = [0.0] * len(args.metrics)

    for batched_input in train_loader:
        batched_input = stack_dict_batched(batched_input)
        batched_input = to_device(batched_input, args.device)
        labels = batched_input["label"]

        prompt_mode = resolve_prompt_mode(args.initial_prompt, args.point_prompt_prob)
        prompt_state = get_prompt_state(batched_input, prompt_mode)

        configure_round_zero_training(model)
        with autocast(enabled=args.use_amp and args.device.startswith("cuda")):
            image_embeddings = model.image_encoder(batched_input["image"])
        image_embeddings = repeat_image_embeddings(image_embeddings, args.mask_num)

        round_input = {
            "model_input": batched_input,
            "prompt_state": prompt_state,
            "labels": labels,
        }
        masks, _, _, loss_value = run_single_round(
            args, model, optimizer, scaler, criterion, round_input, image_embeddings
        )
        last_masks = masks

        if args.use_interactive and args.iter_point > 1:
            configure_prompt_decoder_training(model)
            with torch.no_grad():
                image_embeddings = model.image_encoder(batched_input["image"])
                image_embeddings = repeat_image_embeddings(image_embeddings, args.mask_num)

            for _ in range(1, args.iter_point):
                next_coords, next_labels = select_next_points(
                    last_masks, labels, point_num=args.error_point_num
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
                if not args.keep_boxes_in_interaction:
                    prompt_state["boxes"] = None

                round_input["prompt_state"] = prompt_state
                masks, _, _, loss_value = run_single_round(
                    args, model, optimizer, scaler, criterion, round_input, image_embeddings
                )
                last_masks = masks

        train_losses.append(loss_value)
        train_batch_metrics = SegMetrics(last_masks, labels, args.metrics)
        train_iter_metrics = [
            train_iter_metrics[i] + train_batch_metrics[i] for i in range(len(args.metrics))
        ]

        train_loader.set_postfix(train_loss=loss_value)

    return train_losses, train_iter_metrics


def save_checkpoint(save_path, model, optimizer, scheduler, epoch, args):
    state = {
        "model": normalize_state_dict_keys(model.state_dict()),
        "epoch": epoch,
        "args": vars(args),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, save_path)


def update_symlink(target_path, link_path):
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(os.path.basename(target_path), link_path)


def replace_checkpoint_file(save_path, model, epoch, args):
    if os.path.lexists(save_path):
        os.remove(save_path)
    save_checkpoint(save_path, model, None, None, epoch, args)


def build_eval_args(train_args):
    """Construct an args namespace compatible with test.evaluate()."""
    eval_args = types.SimpleNamespace(**vars(train_args))
    eval_args.metrics = list(train_args.eval_metrics)
    eval_args.prompt_type = "box"
    eval_args.iter_point = 1
    eval_args.point_num = 1
    eval_args.point_sampling_mode = "positive"
    eval_args.prompt_seed = 42
    eval_args.prompt_path = None
    eval_args.save_pred = False
    eval_args.save_prompt_cache = False
    eval_args.dataset_type = train_args.eval_dataset_type
    eval_args.batch_size = train_args.eval_batch_size
    eval_args.multimask = train_args.multimask
    eval_args.accumulate_points = train_args.accumulate_points
    eval_args.keep_boxes_in_interaction = train_args.keep_boxes_in_interaction
    eval_args.error_point_num = train_args.error_point_num
    return eval_args


def is_better(current, best, mode):
    if best is None:
        return True
    return current > best if mode == "max" else current < best


def maybe_run_online_eval(args, model, epoch, epoch_path, model_dir, best_state, logger):
    """Run evaluation and update best_eval.pth / best_eval_report.json when improved.

    best_state is a dict mutated in-place: {"metric": float|None, "epoch": int|None}.
    """
    if not is_main_process(args):
        return
    if args.eval_interval <= 0 or epoch < args.eval_start_epoch:
        return
    if epoch % args.eval_interval != 0 and epoch != args.epochs:
        return

    wrapped_components = unwrap_model_components_for_eval(model) if args.distributed else {}
    model.eval()
    try:
        eval_args = build_eval_args(args)
        result = evaluate(eval_args, model, verbose=False)
    finally:
        restore_model_components(model, wrapped_components)
        model.train()

    primary = result["mean"].get(args.eval_metric)
    if primary is None:
        logger.warning(
            f"eval epoch {epoch}: primary metric {args.eval_metric!r} missing from {list(result['mean'])}"
        )
        return

    summary = ", ".join(f"{k}={v:.4f}" for k, v in result["mean"].items())
    logger.info(f"eval epoch {epoch}: {summary}")

    if is_better(primary, best_state["metric"], args.eval_metric_mode):
        best_state["metric"] = primary
        best_state["epoch"] = epoch
        best_alias = os.path.join(model_dir, "best_eval.pth")
        update_symlink(epoch_path, best_alias)

        report = {
            "epoch": epoch,
            "primary_metric": args.eval_metric,
            "primary_metric_mode": args.eval_metric_mode,
            "metrics": {k: float(v) for k, v in result["mean"].items()},
            "per_class": {
                label: {m: float(v) if isinstance(v, (int, float)) else v for m, v in metrics.items()}
                for label, metrics in result["per_class"].items()
            },
            "loss": float(result["loss"]),
        }
        with open(os.path.join(model_dir, "best_eval_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"eval epoch {epoch}: new best {args.eval_metric}={primary:.4f}, best_eval.pth updated")


def cleanup_non_best_epochs(model_dir, logger):
    """Remove all epoch*.pth files except the one best_eval.pth links to."""
    best_link = os.path.join(model_dir, "best_eval.pth")
    if not os.path.islink(best_link):
        logger.info("cleanup skipped: best_eval.pth is not a symlink")
        return
    best_target = os.readlink(best_link)
    best_target_base = os.path.basename(best_target)
    removed = 0
    for name in os.listdir(model_dir):
        if name.startswith("epoch") and name.endswith(".pth") and name != best_target_base:
            try:
                os.remove(os.path.join(model_dir, name))
                removed += 1
            except OSError:
                pass
    latest_link = os.path.join(model_dir, "latest.pth")
    if os.path.islink(latest_link) and not os.path.exists(latest_link):
        os.remove(latest_link)
    logger.info(f"cleanup: removed {removed} non-best epoch checkpoints; kept {best_target_base}")


def should_save_epoch_checkpoint(epoch, args):
    if args.epoch_checkpoint_interval <= 1:
        return True
    if args.save_all_epochs_after > 0 and epoch >= args.save_all_epochs_after:
        return True
    if epoch == args.epochs:
        return True
    return epoch % args.epoch_checkpoint_interval == 0


def main(args):
    set_seed(args.seed + args.rank)
    args.work_dir = os.path.abspath(args.work_dir)
    args.data_path = resolve_data_root(args.data_path, args.work_dir)
    setup_distributed(args)

    os.makedirs(os.path.join(args.work_dir, "logs"), exist_ok=True)
    model_dir = os.path.join(args.work_dir, "models", args.run_name)
    os.makedirs(model_dir, exist_ok=True)

    model = sam_model_registry[args.model_type](args).to(args.device)

    start_epoch = 0
    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(normalize_state_dict_keys(checkpoint["model"]), strict=False)
        start_epoch = checkpoint.get("epoch", 0)
        if is_main_process(args):
            print(f"*******load {args.resume}")

    model = wrap_model_for_ddp(model, args)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler(enabled=args.use_amp and args.device.startswith("cuda"))
    criterion = FocalDiceLoss(focal_weight=1.0, dice_weight=5.0)

    scheduler = None
    if args.lr_scheduler:
        milestones = args.lr_milestones if args.lr_milestones else default_lr_milestones(args.epochs)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=args.lr_gamma,
        )
    if checkpoint is not None:
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

    train_dataset = TrainingDataset(
        args.data_path,
        image_size=args.image_size,
        mode="train",
        point_num=1,
        mask_num=args.mask_num,
        requires_name=False,
        class_weights=args.class_weights,
        box_num=args.box_num,
    )
    train_sampler = None
    if args.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    if is_main_process(args):
        print(
            f"Train data: {len(train_dataset)} | per_gpu_batch={args.batch_size} | "
            f"world_size={args.world_size} | global_batch={args.batch_size * args.world_size}"
        )

    logger = None
    if is_main_process(args):
        logger = get_logger(
            os.path.join(
                args.work_dir,
                "logs",
                f"{args.run_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log",
            )
        )

    best_loss = float("inf")
    best_eval_state = {"metric": None, "epoch": None}

    try:
        for epoch in range(start_epoch, args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            train_losses, train_iter_metrics = train_one_epoch(
                args, model, optimizer, scaler, train_loader, criterion
            )

            if scheduler is not None:
                scheduler.step()

            local_stats = torch.tensor(
                train_iter_metrics + [sum(train_losses), float(len(train_losses))],
                device=args.device,
                dtype=torch.float64,
            )
            if args.distributed:
                dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

            metric_count = max(int(local_stats[-1].item()), 1)
            metric_sums = local_stats[: len(args.metrics)].tolist()
            mean_metrics = [metric / metric_count for metric in metric_sums]
            train_metrics = {
                args.metrics[i]: f"{mean_metrics[i]:.4f}" for i in range(len(mean_metrics))
            }
            average_loss = float(local_stats[-2].item()) / metric_count
            lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

            if is_main_process(args):
                logger.info(
                    f"epoch: {epoch + 1}, lr: {lr}, train_loss: {average_loss:.4f}, "
                    f"metrics: {train_metrics}"
                )

                latest_path = os.path.join(model_dir, "latest.pth")
                resume_latest_path = os.path.join(model_dir, args.resume_checkpoint_name)
                epoch_path = os.path.join(model_dir, f"epoch{epoch + 1}.pth")
                save_epoch_checkpoint = should_save_epoch_checkpoint(epoch + 1, args)

                if save_epoch_checkpoint:
                    save_checkpoint(epoch_path, model, None, None, epoch + 1, args)
                    update_symlink(epoch_path, latest_path)
                else:
                    replace_checkpoint_file(latest_path, model, epoch + 1, args)

                if args.save_full_resume:
                    save_checkpoint(resume_latest_path, model, optimizer, scheduler, epoch + 1, args)

                if average_loss < best_loss:
                    best_loss = average_loss
                    best_loss_path = os.path.join(model_dir, "best_loss.pth")
                    if save_epoch_checkpoint:
                        update_symlink(epoch_path, best_loss_path)
                    else:
                        replace_checkpoint_file(best_loss_path, model, epoch + 1, args)

                if args.eval_interval > 0 and save_epoch_checkpoint:
                    maybe_run_online_eval(
                        args, model, epoch + 1, epoch_path, model_dir, best_eval_state, logger
                    )

            if args.distributed:
                dist.barrier()

        if is_main_process(args) and args.eval_interval > 0 and best_eval_state["epoch"] is not None:
            logger.info(
                f"training finished. best_eval epoch={best_eval_state['epoch']}, "
                f"{args.eval_metric}={best_eval_state['metric']:.4f}"
            )
            if args.cleanup_non_best_epochs:
                cleanup_non_best_epochs(model_dir, logger)
    finally:
        cleanup_distributed()

if __name__ == "__main__":
    main(parse_args())
