from albumentations.pytorch import ToTensorV2
import cv2
import albumentations as A
import torch
import numpy as np
from torch.nn import functional as F
from skimage.measure import label, regionprops
from matplotlib import pyplot as plt
import random
import torch.nn as nn
import logging
import os
from typing import Optional, Tuple


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y", "t"}:
        return True
    if value in {"false", "0", "no", "n", "f"}:
        return False
    raise ValueError(f"Cannot interpret {value!r} as bool.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(path, data_root):
    if path is None:
        return None

    candidate = os.path.expanduser(path)
    data_root = os.path.abspath(data_root)
    project_root = os.path.abspath(os.path.dirname(data_root))
    project_name = os.path.basename(project_root)

    candidate_list = []
    if os.path.isabs(candidate):
        candidate_list.append(candidate)
    else:
        normalized = candidate.lstrip("./")
        candidate_list.extend(
            [
                os.path.join(project_root, normalized),
                os.path.join(data_root, normalized),
                os.path.join(os.getcwd(), normalized),
            ]
        )

        if normalized.startswith(project_name + os.sep):
            candidate_list.append(
                os.path.join(project_root, normalized[len(project_name) + 1 :])
            )

    candidate_list.append(candidate)

    for item in candidate_list:
        item = os.path.abspath(item)
        if os.path.exists(item):
            return item

    return os.path.abspath(candidate_list[0])


def resolve_data_root(data_path: str, work_dir: str) -> str:
    if os.path.isabs(data_path):
        return data_path
    return os.path.abspath(os.path.join(work_dir, data_path))


def resolve_device(device: str, gpu_id: Optional[int] = None) -> str:
    device = device.strip()
    if not device.startswith("cuda"):
        return device
    if ":" in device:
        return device
    if gpu_id is None:
        gpu_id = 0
    return f"cuda:{gpu_id}"


def get_boxes_from_mask(mask, box_num=1, std = 0.1, max_pixel = 5):
    """
    Args:
        mask: Mask, can be a torch.Tensor or a numpy array of binary mask.
        box_num: Number of bounding boxes, default is 1.
        std: Standard deviation of the noise, default is 0.1.
        max_pixel: Maximum noise pixel value, default is 5.
    Returns:
        noise_boxes: Bounding boxes after noise perturbation, returned as a torch.Tensor.
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.numpy()
        
    label_img = label(mask)
    regions = regionprops(label_img)

    if box_num == 1:
        if len(regions) == 0:
            return torch.zeros(1, 4, dtype=torch.float)
        UNION_BOX_RATIO_LIMIT = 3.0
        if len(regions) > 1:
            y0 = min(r.bbox[0] for r in regions)
            x0 = min(r.bbox[1] for r in regions)
            y1 = max(r.bbox[2] for r in regions)
            x1 = max(r.bbox[3] for r in regions)
            union_area = max(1, (y1 - y0) * (x1 - x0))
            largest = max(regions, key=lambda r: r.area)
            ly0, lx0, ly1, lx1 = largest.bbox
            largest_box_area = max(1, (ly1 - ly0) * (lx1 - lx0))
            if union_area / largest_box_area <= UNION_BOX_RATIO_LIMIT:
                boxes = [(y0, x0, y1, x1)]
            else:
                boxes = [tuple(largest.bbox)]
        else:
            boxes = [tuple(regions[0].bbox)]
    else:
        # Per-component multi-box: one box per connected component, top-K by area,
        # pad by cycling existing boxes when fewer than K components exist.
        if len(regions) == 0:
            return torch.zeros(box_num, 4, dtype=torch.float)
        sorted_regions = sorted(regions, key=lambda r: r.area, reverse=True)
        boxes = [tuple(r.bbox) for r in sorted_regions[:box_num]]
        base = len(boxes)
        while len(boxes) < box_num:
            boxes.append(boxes[len(boxes) % base])

    noise_boxes = [(x0, y0, x1, y1) for (y0, x0, y1, x1) in boxes]
    return torch.as_tensor(noise_boxes, dtype=torch.float)


def select_random_points(pr, gt, point_num = 9):
    """
    Selects random points from the predicted and ground truth masks and assigns labels to them.
    Args:
        pred (torch.Tensor): Predicted mask tensor.
        gt (torch.Tensor): Ground truth mask tensor.
        point_num (int): Number of random points to select. Default is 9.
    Returns:
        batch_points (np.array): Array of selected points coordinates (x, y) for each batch.
        batch_labels (np.array): Array of corresponding labels (0 for background, 1 for foreground) for each batch.
    """
    pred, gt = pr.data.cpu().numpy(), gt.data.cpu().numpy()
    error = np.zeros_like(pred)
    error[pred != gt] = 1

    # error = np.logical_xor(pred, gt)
    batch_points = []
    batch_labels = []
    for j in range(error.shape[0]):
        one_pred = pred[j].squeeze(0)
        one_gt = gt[j].squeeze(0)
        one_erroer = error[j].squeeze(0)

        indices = np.argwhere(one_erroer == 1)
        if indices.shape[0] > 0:
            selected_indices = indices[np.random.choice(indices.shape[0], point_num, replace=True)]
        else:
            indices = np.random.randint(0, 256, size=(point_num, 2))
            selected_indices = indices[np.random.choice(indices.shape[0], point_num, replace=True)]
        selected_indices = selected_indices.reshape(-1, 2)

        points, labels = [], []
        for i in selected_indices:
            x, y = i[0], i[1]
            if one_pred[x,y] == 0 and one_gt[x,y] == 1:
                label = 1
            elif one_pred[x,y] == 1 and one_gt[x,y] == 0:
                label = 0
                
            else:
                label = one_gt[x,y]
                
            points.append((y, x))   #Negate the coordinates
            labels.append(label)

        batch_points.append(points)
        batch_labels.append(labels)
    return np.array(batch_points), np.array(batch_labels)


def init_point_sampling(mask, get_point=1, strategy="mixed", rng=None):
    """
    Initialization samples points from the mask and assigns labels to them.
    Args:
        mask (torch.Tensor): Input mask tensor.
        num_points (int): Number of points to sample. Default is 1.
        strategy (str): Point sampling strategy. "positive" samples only
            foreground points when available, "positive_center" samples
            foreground center-like points using distance transform, while
            "mixed" samples both foreground and background points.
        rng (np.random.Generator, optional): Random generator used to make
            sampling reproducible during testing.
    Returns:
        coords (torch.Tensor): Tensor containing the sampled points' coordinates (x, y).
        labels (torch.Tensor): Tensor containing the corresponding labels (0 for background, 1 for foreground).
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.numpy()

    if get_point < 1:
        raise ValueError("get_point must be at least 1.")

    if rng is None:
        rng = np.random.default_rng()

    # Get coordinates of black/white pixels
    fg_coords = np.argwhere(mask == 1)[:, ::-1]
    bg_coords = np.argwhere(mask == 0)[:, ::-1]

    fg_size = len(fg_coords)
    bg_size = len(bg_coords)

    def sample_coords(coords, sample_num):
        if sample_num <= 0:
            return np.empty((0, 2), dtype=np.int64)
        if len(coords) == 0:
            raise ValueError("Cannot sample from an empty coordinate set.")
        indices = rng.choice(len(coords), size=sample_num, replace=True)
        return coords[indices]

    def sample_center_coords(binary_mask, sample_num):
        if sample_num <= 0:
            return np.empty((0, 2), dtype=np.int64)
        if binary_mask.max() <= 0:
            raise ValueError("Cannot sample center points from an empty foreground mask.")

        distance_map = cv2.distanceTransform(binary_mask.astype(np.uint8), cv2.DIST_L2, 5)
        fg_indices = np.argwhere(binary_mask == 1)
        distances = distance_map[binary_mask == 1]

        if len(fg_indices) == 0:
            raise ValueError("Cannot sample center points from an empty foreground mask.")

        order = np.argsort(-distances, kind="stable")
        ranked = fg_indices[order][:sample_num]
        if len(ranked) < sample_num:
            pad_indices = rng.choice(len(ranked), size=sample_num - len(ranked), replace=True)
            ranked = np.concatenate([ranked, ranked[pad_indices]], axis=0)
        return ranked[:, ::-1].copy()

    if strategy == "positive":
        if fg_size > 0:
            coords = sample_coords(fg_coords, get_point)
            labels = np.ones(get_point, dtype=np.int64)
        elif bg_size > 0:
            coords = sample_coords(bg_coords, get_point)
            labels = np.zeros(get_point, dtype=np.int64)
        else:
            raise ValueError("Mask contains no valid pixels for point sampling.")
    elif strategy == "positive_center":
        if fg_size > 0:
            coords = sample_center_coords(mask, get_point)
            labels = np.ones(get_point, dtype=np.int64)
        elif bg_size > 0:
            coords = sample_coords(bg_coords, get_point)
            labels = np.zeros(get_point, dtype=np.int64)
        else:
            raise ValueError("Mask contains no valid pixels for point sampling.")
    elif strategy == "mixed":
        if fg_size == 0 and bg_size == 0:
            raise ValueError("Mask contains no valid pixels for point sampling.")
        if fg_size == 0:
            coords = sample_coords(bg_coords, get_point)
            labels = np.zeros(get_point, dtype=np.int64)
        elif bg_size == 0:
            coords = sample_coords(fg_coords, get_point)
            labels = np.ones(get_point, dtype=np.int64)
        elif get_point == 1:
            coords = sample_coords(fg_coords, 1)
            labels = np.ones(1, dtype=np.int64)
        else:
            num_fg = get_point // 2
            num_bg = get_point - num_fg
            fg_sampled = sample_coords(fg_coords, num_fg)
            bg_sampled = sample_coords(bg_coords, num_bg)
            coords = np.concatenate([fg_sampled, bg_sampled], axis=0)
            labels = np.concatenate(
                [np.ones(num_fg, dtype=np.int64), np.zeros(num_bg, dtype=np.int64)],
                axis=0,
            )
            indices = rng.permutation(get_point)
            coords = coords[indices]
            labels = labels[indices]
    else:
        raise ValueError(f"Unsupported point sampling strategy: {strategy}")

    coords = torch.as_tensor(coords, dtype=torch.float)
    labels = torch.as_tensor(labels, dtype=torch.int)
    return coords, labels
    

def train_transforms(img_size, ori_h, ori_w):
    transforms = []
    if ori_h < img_size and ori_w < img_size:
        transforms.append(A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    else:
        transforms.append(A.Resize(int(img_size), int(img_size), interpolation=cv2.INTER_NEAREST))
        transforms.append(A.HorizontalFlip(p=0.5))
        transforms.append(A.VerticalFlip(p=0.5))
        transforms.append(A.Rotate(limit=30, p=0.5, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0))
        transforms.append(A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0))
        transforms.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3))

    transforms.append(ToTensorV2(p=1.0))
    return A.ReplayCompose(transforms, p=1.)

def test_transforms(img_size, ori_h, ori_w):
    transforms = []
    if ori_h < img_size and ori_w < img_size:
        transforms.append(A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    else:
        transforms.append(A.Resize(int(img_size), int(img_size), interpolation=cv2.INTER_NEAREST))
        
    transforms.append(ToTensorV2(p=1.0))
    return A.Compose(transforms, p=1.)



def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def generate_point(masks, labels, low_res_masks, batched_input, point_num):
    masks_clone = masks.clone()
    masks_sigmoid = torch.sigmoid(masks_clone)
    masks_binary = (masks_sigmoid > 0.5).float()

    points, point_labels = select_random_points(masks_binary, labels, point_num = point_num)
    batched_input["point_coords"] = torch.as_tensor(points)
    batched_input["point_labels"] = torch.as_tensor(point_labels)
    return batched_input


def setting_prompt_none(batched_input):
    batched_input["point_coords"] = None
    batched_input["point_labels"] = None
    batched_input["boxes"] = None
    return batched_input


def draw_boxes(img, boxes):
    img_copy = np.copy(img)
    for box in boxes:
        cv2.rectangle(img_copy, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    return img_copy


def save_masks(preds, save_path, mask_name, image_size, original_size, pad=None,  boxes=None, points=None, visual_prompt=None):
    ori_h, ori_w = original_size

    preds = torch.sigmoid(preds)
    preds[preds > 0.5] = int(1)
    preds[preds <= 0.5] = int(0)

    mask = preds.squeeze().cpu().numpy()
    mask = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)

    if visual_prompt: #visualize the prompt
        if boxes is not None:
            boxes = boxes.squeeze().cpu().numpy()

            x0, y0, x1, y1 = boxes
            if pad is not None:
                x0_ori = int((x0 - pad[1]) + 0.5)
                y0_ori = int((y0 - pad[0]) + 0.5)
                x1_ori = int((x1 - pad[1]) + 0.5)
                y1_ori = int((y1 - pad[0]) + 0.5)
            else:
                x0_ori = int(x0 * ori_w / image_size) 
                y0_ori = int(y0 * ori_h / image_size) 
                x1_ori = int(x1 * ori_w / image_size) 
                y1_ori = int(y1 * ori_h / image_size)

            boxes = [(x0_ori, y0_ori, x1_ori, y1_ori)]
            mask = draw_boxes(mask, boxes)

        if points is not None:
            point_coords, point_labels = points[0].squeeze(0).cpu().numpy(),  points[1].squeeze(0).cpu().numpy()
            point_coords = point_coords.tolist()
            if pad is not None:
                ori_points = [[int((x * ori_w / image_size)) , int((y * ori_h / image_size))]if l==0 else [x - pad[1], y - pad[0]]  for (x, y), l in zip(point_coords, point_labels)]
            else:
                ori_points = [[int((x * ori_w / image_size)) , int((y * ori_h / image_size))] for x, y in point_coords]

            for point, label in zip(ori_points, point_labels):
                x, y = map(int, point)
                color = (0, 255, 0) if label == 1 else (0, 0, 255)
                mask[y, x] = color
                cv2.drawMarker(mask, (x, y), color, markerType=cv2.MARKER_CROSS , markerSize=7, thickness=2)  
    os.makedirs(save_path, exist_ok=True)
    mask_path = os.path.join(save_path, f"{mask_name}")
    cv2.imwrite(mask_path, np.uint8(mask))


#Loss funcation
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred, mask):
        """
        pred: [B, 1, H, W]
        mask: [B, 1, H, W]
        """
        assert pred.shape == mask.shape, "pred and mask should have the same shape."
        p = torch.sigmoid(pred)
        p = torch.clamp(p, min=1e-7, max=1 - 1e-7)
        num_pos = torch.sum(mask)
        num_neg = mask.numel() - num_pos
        w_pos = (1 - p) ** self.gamma
        w_neg = p ** self.gamma

        loss_pos = -self.alpha * mask * w_pos * torch.log(p)
        loss_neg = -(1 - self.alpha) * (1 - mask) * w_neg * torch.log(1 - p)

        loss = (torch.sum(loss_pos) + torch.sum(loss_neg)) / (num_pos + num_neg + 1e-7)

        return loss


class FocalDiceLoss(nn.Module):
    def __init__(self, focal_weight=1.0, dice_weight=5.0):
        super(FocalDiceLoss, self).__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss()

    def forward(self, pred, mask):
        assert pred.shape == mask.shape, "pred and mask should have the same shape."
        focal_loss = self.focal_loss(pred, mask)
        dice_loss = self.dice_loss(pred, mask)
        return self.focal_weight * focal_loss + self.dice_weight * dice_loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, mask):
        """
        pred: [B, 1, H, W]
        mask: [B, 1, H, W]
        """
        assert pred.shape == mask.shape, "pred and mask should have the same shape."
        p = torch.sigmoid(pred)
        p = torch.clamp(p, min=1e-7, max=1 - 1e-7)
        intersection = torch.sum(p * mask)
        union = torch.sum(p) + torch.sum(mask)
        dice_loss = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1 - dice_loss


class MaskIoULoss(nn.Module):

    def __init__(self, ):
        super(MaskIoULoss, self).__init__()

    def forward(self, pred_mask, ground_truth_mask, pred_iou):
        """
        pred_mask: [B, 1, H, W]
        ground_truth_mask: [B, 1, H, W]
        pred_iou: [B, 1]
        """
        assert pred_mask.shape == ground_truth_mask.shape, "pred_mask and ground_truth_mask should have the same shape."

        p = torch.sigmoid(pred_mask)
        intersection = torch.sum(p * ground_truth_mask)
        union = torch.sum(p) + torch.sum(ground_truth_mask) - intersection
        iou = (intersection + 1e-7) / (union + 1e-7)
        iou_loss = torch.mean((iou - pred_iou) ** 2)
        return iou_loss


class FocalDiceloss_IoULoss(nn.Module):
    
    def __init__(self, weight=20.0, iou_scale=1.0):
        super(FocalDiceloss_IoULoss, self).__init__()
        self.weight = weight
        self.iou_scale = iou_scale
        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss()
        self.maskiou_loss = MaskIoULoss()

    def forward(self, pred, mask, pred_iou):
        """
        pred: [B, 1, H, W]
        mask: [B, 1, H, W]
        """
        assert pred.shape == mask.shape, "pred and mask should have the same shape."

        focal_loss = self.focal_loss(pred, mask)
        dice_loss =self.dice_loss(pred, mask)
        loss1 = 10 * focal_loss + 10 * dice_loss
        loss2 = self.maskiou_loss(pred, mask, pred_iou)
        loss = loss1 + loss2 * self.iou_scale
        return loss


def select_next_points(pred_masks, gt_masks, point_num=3, threshold=0.5):
    pred_probs = torch.sigmoid(pred_masks.detach())
    pred_binary = (pred_probs > threshold).float()
    points, point_labels = select_random_points(pred_binary, gt_masks.detach(), point_num=point_num)
    return torch.as_tensor(points, dtype=torch.float), torch.as_tensor(point_labels, dtype=torch.int)


def merge_point_prompts(
    point_coords: Optional[torch.Tensor],
    point_labels: Optional[torch.Tensor],
    new_coords: torch.Tensor,
    new_labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if point_coords is None or point_labels is None:
        return new_coords, new_labels
    return (
        torch.cat([point_coords, new_coords], dim=1),
        torch.cat([point_labels, new_labels], dim=1),
    )
