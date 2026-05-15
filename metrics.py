import torch
import numpy as np
import cv2

def _threshold(x, threshold=None):
    if threshold is not None:
        return (x > threshold).type(x.dtype)
    else:
        return x


def _list_tensor(x, y):
    m = torch.nn.Sigmoid()
    if type(x) is list:
        x = torch.tensor(np.array(x))
        y = torch.tensor(np.array(y))
        if x.min() < 0:
            x = m(x)
    else:
        x, y = x, y
        if x.min() < 0:
            x = m(x)
    return x, y


def iou(pr, gt, eps=1e-7, threshold = 0.5):
    pr_, gt_ = _list_tensor(pr, gt)
    pr_ = _threshold(pr_, threshold=threshold)
    gt_ = _threshold(gt_, threshold=threshold)
    intersection = torch.sum(gt_ * pr_,dim=[1,2,3])
    union = torch.sum(gt_,dim=[1,2,3]) + torch.sum(pr_,dim=[1,2,3]) - intersection
    return ((intersection + eps) / (union + eps)).cpu().numpy()


def dice(pr, gt, eps=1e-7, threshold = 0.5):
    pr_, gt_ = _list_tensor(pr, gt)
    pr_ = _threshold(pr_, threshold=threshold)
    gt_ = _threshold(gt_, threshold=threshold)
    intersection = torch.sum(gt_ * pr_,dim=[1,2,3])
    union = torch.sum(gt_,dim=[1,2,3]) + torch.sum(pr_,dim=[1,2,3])
    return ((2. * intersection +eps) / (union + eps)).cpu().numpy()

# =================== HD95 =====================

def _surface_distances(src_mask, dst_mask):
    src_mask = src_mask.astype(np.uint8)
    dst_mask = dst_mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)

    src_surface = src_mask - cv2.erode(src_mask, kernel, iterations=1)
    dst_surface = dst_mask - cv2.erode(dst_mask, kernel, iterations=1)

    # Single-pixel or extremely thin regions can vanish after erosion.
    if src_surface.sum() == 0:
        src_surface = src_mask
    if dst_surface.sum() == 0:
        dst_surface = dst_mask

    dist_map = cv2.distanceTransform((dst_surface == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return dist_map[src_surface.astype(bool)]


def _binary_hd95(pr_mask, gt_mask):
    forward = _surface_distances(pr_mask, gt_mask)
    backward = _surface_distances(gt_mask, pr_mask)
    all_distances = np.concatenate([forward, backward])
    if all_distances.size == 0:
        return 0.0
    return float(np.percentile(all_distances, 95))

def hd95(pr, gt, eps=1e-7, threshold = 0.5):
    pr_, gt_ = _list_tensor(pr, gt)
    pr_ = _threshold(pr_, threshold=threshold)
    gt_ = _threshold(gt_, threshold=threshold)
    
    pr_ = pr_.cpu()
    gt_ = gt_.cpu()
    pr_ = np.array(pr_.reshape(pr.shape[2],pr.shape[3]))
    gt_ = np.array(gt_.reshape(gt.shape[2],gt.shape[3]))
    
    if pr_.sum() > 0 and gt_.sum() > 0:
        return _binary_hd95(pr_ > 0, gt_ > 0)
    elif pr_.sum() > 0 and gt_.sum() == 0:
        return 0
    else:
        return 0
    


def SegMetrics(pred, label, metrics):
    metric_list = []  
    if isinstance(metrics, str):
        metrics = [metrics, ]
    for i, metric in enumerate(metrics):
        if not isinstance(metric, str):
            continue
        elif metric == 'iou':
            metric_list.append(np.mean(iou(pred, label)))
        elif metric == 'HD':
            metric_list.append(np.mean(hd95(pred, label)))
        elif metric == 'dice':
            metric_list.append(np.mean(dice(pred, label)))
        else:
            raise ValueError('metric %s not recognized' % metric)
    if pred is not None:
        metric = np.array(metric_list)
    else:
        raise ValueError('metric mistakes in calculations')
    return metric
