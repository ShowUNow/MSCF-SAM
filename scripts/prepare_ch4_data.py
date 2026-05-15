import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import h5py
import nibabel as nib
import numpy as np
from PIL import Image
from tqdm import tqdm


BTCV_LABELS = {
    1: "spleen",
    2: "right_kidney",
    3: "left_kidney",
    4: "gallbladder",
    5: "esophagus",
    6: "liver",
    7: "stomach",
    8: "aorta",
    9: "inferior_vena_cava",
    10: "veins",
    11: "pancreas",
    12: "right_adrenal_gland",
    13: "left_adrenal_gland",
}

SYNAPSE_LABELS = {
    1: "spleen",
    2: "right_kidney",
    3: "left_kidney",
    4: "gallbladder",
    6: "liver",
    7: "stomach",
    8: "aorta",
    11: "pancreas",
}

# TransUNet's Synapse preprocessing remaps the 8 foreground classes to contiguous ids 1..8.
TRANSUNET_SYNAPSE_LABELS = {
    1: "spleen",
    2: "right_kidney",
    3: "left_kidney",
    4: "gallbladder",
    5: "liver",
    6: "stomach",
    7: "aorta",
    8: "pancreas",
}

ACDC_LABELS = {
    1: "right_ventricle",
    2: "myocardium",
    3: "left_ventricle",
}


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    kvasir_parser = subparsers.add_parser("kvasir")
    kvasir_parser.add_argument("--input-dir", type=str, default="downloads/kvasir/Kvasir-SEG")
    kvasir_parser.add_argument("--output-dir", type=str, default="prepared_data/kvasir_ch4")
    kvasir_parser.add_argument("--train-count", type=int, default=880)
    kvasir_parser.add_argument("--seed", type=int, default=42)
    kvasir_parser.add_argument("--shuffle", action="store_true")

    kvasir_xsam_parser = subparsers.add_parser("kvasir_xsam")
    kvasir_xsam_parser.add_argument("--input-dir", type=str, default="/data1/XHZ/X-SAM/Dataset/kvasir-seg")
    kvasir_xsam_parser.add_argument("--output-dir", type=str, default="prepared_data/kvasir_xsam_ch4")

    acdc_parser = subparsers.add_parser("acdc")
    acdc_parser.add_argument("--input-dir", type=str, default="raw_data/ACDC/ACDC/database/training")
    acdc_parser.add_argument("--output-dir", type=str, default="prepared_data/acdc_ch4")
    acdc_parser.add_argument("--train-case-count", type=int, default=80)
    acdc_parser.add_argument("--seed", type=int, default=42)
    acdc_parser.add_argument("--shuffle", action="store_true")

    acdc_xsam_parser = subparsers.add_parser("acdc_xsam")
    acdc_xsam_parser.add_argument("--input-dir", type=str, default="/data1/XHZ/X-SAM/Dataset/ACDC")
    acdc_xsam_parser.add_argument("--output-dir", type=str, default="prepared_data/acdc_xsam_ch4")

    btcv_parser = subparsers.add_parser("btcv")
    btcv_parser.add_argument("--image-dir", type=str, default="downloads/btcv/train_images")
    btcv_parser.add_argument("--label-dir", type=str, default="downloads/btcv/train_labels")
    btcv_parser.add_argument("--output-dir", type=str, default="prepared_data/btcv_ch4")
    btcv_parser.add_argument("--case-limit", type=int, default=30)
    btcv_parser.add_argument("--train-case-count", type=int, default=24)
    btcv_parser.add_argument("--split-json", type=str, default=None)
    btcv_parser.add_argument("--seed", type=int, default=42)
    btcv_parser.add_argument("--shuffle", action="store_true")
    btcv_parser.add_argument("--organ-set", choices=["btcv13", "synapse8"], default="btcv13")

    synapse_parser = subparsers.add_parser("synapse")
    synapse_parser.add_argument("--image-dir", type=str, default="downloads/btcv/train_images")
    synapse_parser.add_argument("--label-dir", type=str, default="downloads/btcv/train_labels")
    synapse_parser.add_argument("--output-dir", type=str, default="prepared_data/synapse_ch4")
    synapse_parser.add_argument("--case-limit", type=int, default=30)
    synapse_parser.add_argument("--train-case-count", type=int, default=18)
    synapse_parser.add_argument("--seed", type=int, default=42)
    synapse_parser.add_argument("--shuffle", action="store_true")

    btcv_xsam_parser = subparsers.add_parser("btcv_xsam")
    btcv_xsam_parser.add_argument("--input-dir", type=str, default="/data1/XHZ/X-SAM/Dataset/BTCV")
    btcv_xsam_parser.add_argument("--output-dir", type=str, default="prepared_data/btcv_xsam_ch4")
    btcv_xsam_parser.add_argument("--mask-dir-name", type=str, default="masks_init")
    btcv_xsam_parser.add_argument("--value-scale", type=int, default=16)
    btcv_xsam_parser.add_argument("--organ-set", choices=["btcv13", "synapse8"], default="btcv13")

    transunet_parser = subparsers.add_parser("transunet_synapse")
    transunet_parser.add_argument("--input-dir", type=str, default="downloads/transunet/Synapse")
    transunet_parser.add_argument("--output-dir", type=str, default="prepared_data/synapse_ch4")
    transunet_parser.add_argument("--train-dir-name", type=str, default="train_npz")
    transunet_parser.add_argument("--test-dir-name", type=str, default="test_vol_h5")

    return parser.parse_args()


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_rgb_png(array: np.ndarray, path: Path):
    image = Image.fromarray(array.astype(np.uint8), mode="L").convert("RGB")
    image.save(path)


def save_mask_png(mask: np.ndarray, path: Path):
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    image.save(path)


def save_image_png(image: np.ndarray, path: Path):
    if image.ndim == 2:
        Image.fromarray(image.astype(np.uint8), mode="L").convert("RGB").save(path)
    else:
        Image.fromarray(image.astype(np.uint8), mode="RGB").save(path)


def normalize_volume_to_uint8(volume: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float32)
    valid = volume[np.isfinite(volume)]
    if valid.size == 0:
        return np.zeros_like(volume, dtype=np.uint8)

    low, high = np.percentile(valid, [0.5, 99.5])
    if high <= low:
        low = float(valid.min())
        high = float(valid.max())
    if high <= low:
        return np.zeros_like(volume, dtype=np.uint8)

    volume = np.clip(volume, low, high)
    volume = (volume - low) / (high - low + 1e-8)
    return (volume * 255.0).astype(np.uint8)


def write_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_lines(path: Path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(f"{item}\n")


def summarize_label_ids(label_paths: Iterable[Path], sample_limit: int = 10) -> List[int]:
    unique_ids = set()
    for path in list(label_paths)[:sample_limit]:
        volume = nib.load(str(path)).get_fdata().astype(np.int16)
        unique_ids.update(np.unique(volume).astype(int).tolist())
    return sorted(unique_ids)


def validate_unique_ids(
    dataset_name: str,
    unique_ids: List[int],
    expected_labels: Dict[int, str],
) -> List[int]:
    foreground_ids = [label_id for label_id in unique_ids if label_id != 0]
    expected_ids = sorted(expected_labels.keys())

    if not foreground_ids:
        raise ValueError(f"{dataset_name} labels do not contain any foreground classes.")

    if set(foreground_ids).issubset({1}) and len(expected_ids) > 1:
        raise ValueError(
            f"{dataset_name} labels look binary only: found ids {unique_ids}, "
            f"but expected multi-organ ids {expected_ids}. "
            "This usually means the wrong raw dataset was downloaded."
        )

    return unique_ids


def validate_multiclass_labels(
    dataset_name: str,
    label_paths: List[Path],
    expected_labels: Dict[int, str],
) -> List[int]:
    unique_ids = summarize_label_ids(label_paths, sample_limit=min(10, len(label_paths)))
    return validate_unique_ids(dataset_name, unique_ids, expected_labels)


def summarize_png_label_ids(mask_paths: List[Path], value_scale: int = 1) -> List[int]:
    unique_ids = set()
    for path in mask_paths:
        mask = np.array(Image.open(path), dtype=np.uint8)
        if value_scale > 1:
            mask = (mask // value_scale).astype(np.uint8)
        unique_ids.update(np.unique(mask).astype(int).tolist())
    return sorted(unique_ids)


def write_summary(
    output_dir: Path,
    dataset_name: str,
    train_count: int,
    test_count: int,
    train_images: int,
    test_masks: int,
    unique_label_ids: List[int],
    label_names: List[str],
):
    summary = {
        "dataset": dataset_name,
        "train_count": train_count,
        "test_count": test_count,
        "train_images": train_images,
        "test_masks": test_masks,
        "unique_label_ids": unique_label_ids,
        "label_names_present": label_names,
    }
    write_json(output_dir / "dataset_summary.json", summary)


def split_items(items, train_count, seed=42, shuffle=False, limit=None):
    items = list(items)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    else:
        items = sorted(items)

    if limit is not None:
        items = items[:limit]

    train_items = items[:train_count]
    test_items = items[train_count:]
    return train_items, test_items


def prepare_kvasir(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    image_dir = input_dir / "images"
    mask_dir = input_dir / "masks"
    image_files = sorted(image_dir.glob("*"))

    pairs = []
    for image_path in image_files:
        mask_path = mask_dir / image_path.name
        if mask_path.exists():
            pairs.append((str(image_path.resolve()), str(mask_path.resolve()), image_path.stem))

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(pairs)

    train_pairs = pairs[: args.train_count]
    test_pairs = pairs[args.train_count :]

    image2label_train = {image_path: [mask_path] for image_path, mask_path, _ in train_pairs}
    label2image_test = {mask_path: image_path for image_path, mask_path, _ in test_pairs}

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", [name for _, _, name in train_pairs])
    write_lines(output_dir / "test_cases.txt", [name for _, _, name in test_pairs])
    write_summary(
        output_dir=output_dir,
        dataset_name="kvasir",
        train_count=len(train_pairs),
        test_count=len(test_pairs),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=[1],
        label_names=["polyp"],
    )

    print(f"Kvasir prepared: train={len(train_pairs)}, test={len(test_pairs)}")
    print(output_dir)


def remap_xsam_path(path: str, input_dir: Path) -> str:
    candidate = Path(path)
    try:
        if candidate.exists():
            return str(candidate.resolve())
    except PermissionError:
        pass

    parts = candidate.parts
    if "Train" in parts:
        idx = parts.index("Train")
        remapped = input_dir.joinpath(*parts[idx:])
        if remapped.exists():
            return str(remapped.resolve())
    if "Test" in parts:
        idx = parts.index("Test")
        remapped = input_dir.joinpath(*parts[idx:])
        if remapped.exists():
            return str(remapped.resolve())

    fallback = input_dir / candidate.name
    if fallback.exists():
        return str(fallback.resolve())
    return str(candidate)


def prepare_kvasir_xsam(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    train_json_path = input_dir / "Train" / "image2label_train.json"
    test_json_path = input_dir / "Test" / "label2image_test.json"
    if not train_json_path.exists() or not test_json_path.exists():
        raise ValueError(
            f"Expected author-provided Kvasir split json files under {input_dir}/Train and {input_dir}/Test."
        )

    with open(train_json_path, "r", encoding="utf-8") as f:
        train_data_raw = json.load(f)
    with open(test_json_path, "r", encoding="utf-8") as f:
        test_data_raw = json.load(f)

    image2label_train = {}
    for image_path, mask_list in train_data_raw.items():
        remapped_image = remap_xsam_path(image_path, input_dir)
        remapped_masks = [remap_xsam_path(mask_path, input_dir) for mask_path in mask_list]
        image2label_train[remapped_image] = remapped_masks

    label2image_test = {}
    for mask_path, image_path in test_data_raw.items():
        remapped_mask = remap_xsam_path(mask_path, input_dir)
        remapped_image = remap_xsam_path(image_path, input_dir)
        label2image_test[remapped_mask] = remapped_image

    train_cases = sorted(Path(path).stem for path in image2label_train.keys())
    test_cases = sorted(Path(path).stem for path in label2image_test.values())

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_cases)
    write_lines(output_dir / "test_cases.txt", test_cases)
    write_summary(
        output_dir=output_dir,
        dataset_name="kvasir",
        train_count=len(train_cases),
        test_count=len(test_cases),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=[1],
        label_names=["polyp"],
    )

    print(f"kvasir_xsam prepared: train={len(train_cases)}, test={len(test_cases)}")
    print(output_dir)


def process_volume_pair(image_path, label_path, labels_map, image_dir, mask_dir, prefix):
    image_volume = nib.load(str(image_path)).get_fdata()
    label_volume = nib.load(str(label_path)).get_fdata().astype(np.int16)

    return process_volume_arrays(image_volume, label_volume, labels_map, image_dir, mask_dir, prefix)


def process_volume_arrays(image_volume, label_volume, labels_map, image_dir, mask_dir, prefix):
    image_volume = normalize_volume_to_uint8(image_volume)
    if image_volume.shape != label_volume.shape:
        raise ValueError(f"Shape mismatch for {prefix}: {image_volume.shape} vs {label_volume.shape}")

    image_to_masks = {}
    for slice_idx in range(image_volume.shape[2]):
        label_slice = label_volume[:, :, slice_idx]
        organ_masks = []

        for label_id, organ_name in labels_map.items():
            binary_mask = label_slice == label_id
            if not np.any(binary_mask):
                continue

            image_name = f"{prefix}_slice{slice_idx:03d}.png"
            mask_name = f"{prefix}_slice{slice_idx:03d}_{organ_name}.png"
            image_rel = f"images/{image_name}"
            mask_rel = f"masks/{mask_name}"

            image_path_out = image_dir / image_name
            if not image_path_out.exists():
                save_rgb_png(image_volume[:, :, slice_idx], image_path_out)

            save_mask_png(binary_mask, mask_dir / mask_name)
            organ_masks.append(mask_rel)

        if organ_masks:
            image_rel = f"images/{prefix}_slice{slice_idx:03d}.png"
            image_to_masks[image_rel] = organ_masks

    return image_to_masks


def process_slice_arrays(image_slice, label_slice, labels_map, image_dir, mask_dir, prefix):
    image_slice = normalize_volume_to_uint8(image_slice)
    if image_slice.shape != label_slice.shape:
        raise ValueError(f"Shape mismatch for {prefix}: {image_slice.shape} vs {label_slice.shape}")

    organ_masks = []
    for label_id, organ_name in labels_map.items():
        binary_mask = label_slice == label_id
        if not np.any(binary_mask):
            continue

        mask_name = f"{prefix}_{organ_name}.png"
        mask_rel = f"masks/{mask_name}"
        save_mask_png(binary_mask, mask_dir / mask_name)
        organ_masks.append(mask_rel)

    if not organ_masks:
        return {}

    image_name = f"{prefix}.png"
    image_rel = f"images/{image_name}"
    image_path_out = image_dir / image_name
    if not image_path_out.exists():
        save_rgb_png(image_slice, image_path_out)

    return {image_rel: organ_masks}


def process_png_multiclass_pair(
    image_path: Path,
    mask_path: Path,
    labels_map: Dict[int, str],
    image_dir: Path,
    mask_dir: Path,
    prefix: str,
    value_scale: int = 1,
):
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image, dtype=np.uint8)
    label_slice = np.array(Image.open(mask_path), dtype=np.uint8)
    if value_scale > 1:
        label_slice = (label_slice // value_scale).astype(np.uint8)

    if image_array.shape[:2] != label_slice.shape:
        raise ValueError(f"Shape mismatch for {prefix}: {image_array.shape} vs {label_slice.shape}")

    organ_masks = []
    for label_id, organ_name in labels_map.items():
        binary_mask = label_slice == label_id
        if not np.any(binary_mask):
            continue

        mask_name = f"{prefix}_{organ_name}.png"
        mask_rel = f"masks/{mask_name}"
        save_mask_png(binary_mask, mask_dir / mask_name)
        organ_masks.append(mask_rel)

    if not organ_masks:
        return {}

    image_name = f"{prefix}.png"
    image_rel = f"images/{image_name}"
    image_path_out = image_dir / image_name
    if not image_path_out.exists():
        save_image_png(image_array, image_path_out)

    return {image_rel: organ_masks}


def canonical_case_name(label_name: str) -> str:
    if label_name.endswith("_seg.nii.gz"):
        return label_name[: -len("_seg.nii.gz")]
    if label_name.startswith("label") and label_name.endswith(".nii.gz"):
        return label_name[len("label") : -len(".nii.gz")]
    if label_name.endswith(".nii.gz"):
        return label_name[: -len(".nii.gz")]
    return label_name


def find_image_for_label(label_path: Path, image_dir_raw: Path) -> Path:
    label_name = label_path.name
    if label_name.endswith("_seg.nii.gz"):
        case_name = label_name[: -len("_seg.nii.gz")]
        candidates = [image_dir_raw / f"{case_name}.nii.gz"]
    elif label_name.startswith("label") and label_name.endswith(".nii.gz"):
        suffix = label_name[len("label") : -len(".nii.gz")]
        candidates = [
            image_dir_raw / f"img{suffix}.nii.gz",
            image_dir_raw / f"image{suffix}.nii.gz",
            image_dir_raw / f"{suffix}.nii.gz",
        ]
    else:
        candidates = [image_dir_raw / label_name]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find image for label file {label_path}")


def collect_case_pairs(image_dir_raw: Path, label_dir_raw: Path) -> List[Tuple[str, Path, Path]]:
    label_files = sorted(path for path in label_dir_raw.glob("*.nii.gz") if path.is_file())
    case_pairs = []
    for label_path in label_files:
        try:
            image_path = find_image_for_label(label_path, image_dir_raw)
        except FileNotFoundError:
            continue
        case_pairs.append((canonical_case_name(label_path.name), image_path, label_path))
    return case_pairs


def load_split_cases_from_json(split_json_path: Path) -> Tuple[List[str], List[str]]:
    with open(split_json_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    train_entries = split_data.get("training", [])
    validation_entries = split_data.get("validation", [])

    train_cases = [
        canonical_case_name(Path(entry["label"]).name)
        for entry in train_entries
    ]
    validation_cases = [
        canonical_case_name(Path(entry["label"]).name)
        for entry in validation_entries
    ]
    return train_cases, validation_cases


def read_transunet_sample_ids(train_paths: List[Path], test_paths: List[Path], sample_limit: int = 10) -> List[int]:
    unique_ids = set()

    for path in train_paths[:sample_limit]:
        data = np.load(path)
        unique_ids.update(np.unique(data["label"]).astype(int).tolist())

    for path in test_paths[:sample_limit]:
        with h5py.File(path, "r") as data:
            unique_ids.update(np.unique(data["label"][:]).astype(int).tolist())

    return sorted(unique_ids)


def move_smallest_axis_to_last(volume: np.ndarray) -> np.ndarray:
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")
    slice_axis = int(np.argmin(volume.shape))
    return np.moveaxis(volume, slice_axis, -1)


def prepare_btcv_like(args, labels_map):
    image_dir_raw = Path(args.image_dir).resolve()
    label_dir_raw = Path(args.label_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    case_pairs = collect_case_pairs(image_dir_raw, label_dir_raw)
    if not case_pairs:
        raise ValueError(
            f"No matched image/label pairs found under {image_dir_raw} and {label_dir_raw}. "
            "Supported patterns include case.nii.gz + case_seg.nii.gz and imgXXXX.nii.gz + labelXXXX.nii.gz."
        )

    unique_label_ids = validate_multiclass_labels(
        args.dataset,
        [label_path for _, _, label_path in case_pairs],
        labels_map,
    )
    pair_by_case = {case_name: (image_path, label_path) for case_name, image_path, label_path in case_pairs}
    case_names = list(pair_by_case.keys())
    split_json = getattr(args, "split_json", None)
    if split_json:
        split_json_path = Path(split_json).resolve()
        train_cases, test_cases = load_split_cases_from_json(split_json_path)
        missing_cases = sorted(set(train_cases + test_cases) - set(case_names))
        if missing_cases:
            raise ValueError(
                f"Split json {split_json_path} references cases that are missing from the raw data: {missing_cases}"
            )
    else:
        train_cases, test_cases = split_items(
            case_names,
            train_count=args.train_case_count,
            seed=args.seed,
            shuffle=args.shuffle,
            limit=args.case_limit,
        )
    train_case_set = set(train_cases)
    test_case_set = set(test_cases)

    image2label_train = {}
    label2image_test = {}

    for case_name in tqdm(train_cases + test_cases, desc=f"Preparing {args.dataset}"):
        image_path, label_path = pair_by_case[case_name]

        case_image_to_masks = process_volume_pair(
            image_path,
            label_path,
            labels_map,
            image_dir,
            mask_dir,
            case_name,
        )

        if case_name in train_case_set:
            image2label_train.update(case_image_to_masks)
        elif case_name in test_case_set:
            for image_rel, mask_list in case_image_to_masks.items():
                for mask_rel in mask_list:
                    label2image_test[mask_rel] = image_rel

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_cases)
    write_lines(output_dir / "test_cases.txt", test_cases)
    write_summary(
        output_dir=output_dir,
        dataset_name=args.dataset,
        train_count=len(train_cases),
        test_count=len(test_cases),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=unique_label_ids,
        label_names=[labels_map[label_id] for label_id in unique_label_ids if label_id in labels_map],
    )

    print(
        f"{args.dataset} prepared: train_cases={len(train_cases)}, test_cases={len(test_cases)}, "
        f"train_images={len(image2label_train)}, test_masks={len(label2image_test)}"
    )
    print(output_dir)


def prepare_transunet_synapse(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    train_dir = input_dir / args.train_dir_name
    test_dir = input_dir / args.test_dir_name
    train_paths = sorted(train_dir.glob("*.npz"))
    test_paths = sorted(test_dir.glob("*.h5"))

    if not train_paths or not test_paths:
        raise ValueError(
            f"Expected TransUNet Synapse data under {input_dir} with "
            f"{args.train_dir_name}/*.npz and {args.test_dir_name}/*.h5"
        )

    unique_label_ids = validate_unique_ids(
        "transunet_synapse",
        read_transunet_sample_ids(train_paths, test_paths),
        TRANSUNET_SYNAPSE_LABELS,
    )

    image2label_train = {}
    label2image_test = {}

    for npz_path in tqdm(train_paths, desc="Preparing transunet_synapse train"):
        data = np.load(npz_path)
        image = data["image"]
        label = data["label"].astype(np.int16)
        image2label_train.update(
            process_slice_arrays(
                image_slice=image,
                label_slice=label,
                labels_map=TRANSUNET_SYNAPSE_LABELS,
                image_dir=image_dir,
                mask_dir=mask_dir,
                prefix=npz_path.stem,
            )
        )

    for h5_path in tqdm(test_paths, desc="Preparing transunet_synapse test"):
        with h5py.File(h5_path, "r") as data:
            image_volume = move_smallest_axis_to_last(data["image"][:])
            label_volume = move_smallest_axis_to_last(data["label"][:]).astype(np.int16)

        case_image_to_masks = process_volume_arrays(
            image_volume=image_volume,
            label_volume=label_volume,
            labels_map=TRANSUNET_SYNAPSE_LABELS,
            image_dir=image_dir,
            mask_dir=mask_dir,
            prefix=h5_path.name.replace(".npy.h5", ""),
        )
        for image_rel, mask_list in case_image_to_masks.items():
            for mask_rel in mask_list:
                label2image_test[mask_rel] = image_rel

    train_cases = sorted({path.stem.split("_slice")[0] for path in train_paths})
    test_cases = sorted(path.name.replace(".npy.h5", "") for path in test_paths)

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_cases)
    write_lines(output_dir / "test_cases.txt", test_cases)
    write_summary(
        output_dir=output_dir,
        dataset_name="synapse",
        train_count=len(train_cases),
        test_count=len(test_cases),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=unique_label_ids,
        label_names=[TRANSUNET_SYNAPSE_LABELS[label_id] for label_id in unique_label_ids if label_id in TRANSUNET_SYNAPSE_LABELS],
    )

    print(
        f"transunet_synapse prepared: train_cases={len(train_cases)}, test_cases={len(test_cases)}, "
        f"train_images={len(image2label_train)}, test_masks={len(label2image_test)}"
    )
    print(output_dir)


def prepare_acdc(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    patient_dirs = [p for p in sorted(input_dir.glob("patient*")) if p.is_dir()]
    unique_label_ids = validate_multiclass_labels(
        "acdc",
        sorted(input_dir.glob("patient*/*_gt.nii.gz")),
        ACDC_LABELS,
    )
    patient_names = [p.name for p in patient_dirs]
    train_patients, test_patients = split_items(
        patient_names,
        train_count=args.train_case_count,
        seed=args.seed,
        shuffle=args.shuffle,
    )
    train_patient_set = set(train_patients)
    test_patient_set = set(test_patients)

    image2label_train = {}
    label2image_test = {}

    for patient_dir in tqdm(patient_dirs, desc="Preparing acdc"):
        patient_name = patient_dir.name
        gt_files = sorted(patient_dir.glob("*_gt.nii.gz"))
        for gt_path in gt_files:
            image_path = patient_dir / gt_path.name.replace("_gt.nii.gz", ".nii.gz")
            if not image_path.exists():
                continue

            prefix = gt_path.name.replace("_gt.nii.gz", "")
            case_image_to_masks = process_volume_pair(
                image_path,
                gt_path,
                ACDC_LABELS,
                image_dir,
                mask_dir,
                prefix,
            )

            if patient_name in train_patient_set:
                image2label_train.update(case_image_to_masks)
            elif patient_name in test_patient_set:
                for image_rel, mask_list in case_image_to_masks.items():
                    for mask_rel in mask_list:
                        label2image_test[mask_rel] = image_rel

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_patients)
    write_lines(output_dir / "test_cases.txt", test_patients)
    write_summary(
        output_dir=output_dir,
        dataset_name="acdc",
        train_count=len(train_patients),
        test_count=len(test_patients),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=unique_label_ids,
        label_names=[ACDC_LABELS[label_id] for label_id in unique_label_ids if label_id in ACDC_LABELS],
    )

    print(
        f"acdc prepared: train_patients={len(train_patients)}, test_patients={len(test_patients)}, "
        f"train_images={len(image2label_train)}, test_masks={len(label2image_test)}"
    )
    print(output_dir)


def prepare_acdc_xsam(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    train_image_dir = input_dir / "Train" / "images"
    train_mask_dir = input_dir / "Train" / "masks"
    test_image_dir = input_dir / "Test" / "images"
    test_mask_dir = input_dir / "Test" / "masks"

    train_image_paths = sorted(train_image_dir.glob("*.nii.gz"))
    test_image_paths = sorted(test_image_dir.glob("*.nii.gz"))
    train_mask_paths = sorted(train_mask_dir.glob("*.nii.gz"))
    test_mask_paths = sorted(test_mask_dir.glob("*.nii.gz"))

    if not train_image_paths or not test_image_paths:
        raise ValueError(
            f"Expected pre-split ACDC data under {input_dir} with Train/Test images and masks directories."
        )

    unique_label_ids = validate_multiclass_labels(
        "acdc_xsam",
        train_mask_paths + test_mask_paths,
        ACDC_LABELS,
    )

    image2label_train = {}
    label2image_test = {}

    for image_path in tqdm(train_image_paths, desc="Preparing acdc_xsam train"):
        mask_path = train_mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing train mask for {image_path.name}")
        image2label_train.update(
            process_volume_pair(
                image_path=image_path,
                label_path=mask_path,
                labels_map=ACDC_LABELS,
                image_dir=image_dir,
                mask_dir=mask_dir,
                prefix=image_path.name.replace(".nii.gz", ""),
            )
        )

    for image_path in tqdm(test_image_paths, desc="Preparing acdc_xsam test"):
        mask_path = test_mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing test mask for {image_path.name}")
        case_image_to_masks = process_volume_pair(
            image_path=image_path,
            label_path=mask_path,
            labels_map=ACDC_LABELS,
            image_dir=image_dir,
            mask_dir=mask_dir,
            prefix=image_path.name.replace(".nii.gz", ""),
        )
        for image_rel, mask_list in case_image_to_masks.items():
            for mask_rel in mask_list:
                label2image_test[mask_rel] = image_rel

    train_cases = sorted({path.stem.split("_")[0] for path in train_image_paths})
    test_cases = sorted({path.stem.split("_")[0] for path in test_image_paths})

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_cases)
    write_lines(output_dir / "test_cases.txt", test_cases)
    write_summary(
        output_dir=output_dir,
        dataset_name="acdc",
        train_count=len(train_cases),
        test_count=len(test_cases),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=unique_label_ids,
        label_names=[ACDC_LABELS[label_id] for label_id in unique_label_ids if label_id in ACDC_LABELS],
    )

    print(
        f"acdc_xsam prepared: train_patients={len(train_cases)}, test_patients={len(test_cases)}, "
        f"train_images={len(image2label_train)}, test_masks={len(label2image_test)}"
    )
    print(output_dir)


def prepare_btcv_xsam(args):
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    labels_map = BTCV_LABELS if args.organ_set == "btcv13" else SYNAPSE_LABELS
    train_image_dir = input_dir / "Train" / "images"
    train_mask_dir = input_dir / "Train" / args.mask_dir_name
    test_image_dir = input_dir / "Test" / "images"
    test_mask_dir = input_dir / "Test" / args.mask_dir_name

    train_image_paths = sorted(train_image_dir.glob("*.png"))
    test_image_paths = sorted(test_image_dir.glob("*.png"))
    train_mask_paths = sorted(train_mask_dir.glob("*.png"))
    test_mask_paths = sorted(test_mask_dir.glob("*.png"))

    if not train_image_paths or not test_image_paths:
        raise ValueError(
            f"Expected pre-split BTCV data under {input_dir} with Train/Test images and {args.mask_dir_name} directories."
        )

    unique_label_ids = validate_unique_ids(
        "btcv_xsam",
        summarize_png_label_ids(train_mask_paths + test_mask_paths, value_scale=args.value_scale),
        labels_map,
    )

    image2label_train = {}
    label2image_test = {}

    for image_path in tqdm(train_image_paths, desc="Preparing btcv_xsam train"):
        mask_path = train_mask_dir / image_path.name.replace("img", "label", 1)
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing train mask for {image_path.name}")
        image2label_train.update(
            process_png_multiclass_pair(
                image_path=image_path,
                mask_path=mask_path,
                labels_map=labels_map,
                image_dir=image_dir,
                mask_dir=mask_dir,
                prefix=image_path.stem,
                value_scale=args.value_scale,
            )
        )

    for image_path in tqdm(test_image_paths, desc="Preparing btcv_xsam test"):
        mask_path = test_mask_dir / image_path.name.replace("img", "label", 1)
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing test mask for {image_path.name}")
        case_image_to_masks = process_png_multiclass_pair(
            image_path=image_path,
            mask_path=mask_path,
            labels_map=labels_map,
            image_dir=image_dir,
            mask_dir=mask_dir,
            prefix=image_path.stem,
            value_scale=args.value_scale,
        )
        for image_rel, mask_list in case_image_to_masks.items():
            for mask_rel in mask_list:
                label2image_test[mask_rel] = image_rel

    train_cases = sorted({path.name.split("_")[0].replace("img", "", 1) for path in train_image_paths})
    test_cases = sorted({path.name.split("_")[0].replace("img", "", 1) for path in test_image_paths})

    write_json(output_dir / "image2label_train.json", image2label_train)
    write_json(output_dir / "label2image_test.json", label2image_test)
    write_lines(output_dir / "train_cases.txt", train_cases)
    write_lines(output_dir / "test_cases.txt", test_cases)
    write_summary(
        output_dir=output_dir,
        dataset_name="btcv" if args.organ_set == "btcv13" else "synapse",
        train_count=len(train_cases),
        test_count=len(test_cases),
        train_images=len(image2label_train),
        test_masks=len(label2image_test),
        unique_label_ids=unique_label_ids,
        label_names=[labels_map[label_id] for label_id in unique_label_ids if label_id in labels_map],
    )

    print(
        f"btcv_xsam prepared: train_cases={len(train_cases)}, test_cases={len(test_cases)}, "
        f"train_images={len(image2label_train)}, test_masks={len(label2image_test)}"
    )
    print(output_dir)


def main():
    args = parse_args()

    if args.dataset == "kvasir":
        prepare_kvasir(args)
    elif args.dataset == "kvasir_xsam":
        prepare_kvasir_xsam(args)
    elif args.dataset == "acdc":
        prepare_acdc(args)
    elif args.dataset == "acdc_xsam":
        prepare_acdc_xsam(args)
    elif args.dataset == "btcv":
        labels_map = BTCV_LABELS if args.organ_set == "btcv13" else SYNAPSE_LABELS
        prepare_btcv_like(args, labels_map)
    elif args.dataset == "btcv_xsam":
        prepare_btcv_xsam(args)
    elif args.dataset == "synapse":
        labels_map = SYNAPSE_LABELS
        prepare_btcv_like(args, labels_map)
    elif args.dataset == "transunet_synapse":
        prepare_transunet_synapse(args)


if __name__ == "__main__":
    main()
