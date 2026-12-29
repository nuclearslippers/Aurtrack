"""各追踪器共用的六相机投影与图像框相似度。"""

import numpy as np


CORNERS = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])


def project_boxes(corners, cameras):
    """返回各相机的裁剪像素框和相对面积，深度无效的投影保留空框。"""
    boxes = np.zeros((len(cameras), len(corners), 4))
    ratios = np.zeros((len(cameras), len(corners)))
    for index, (rotation, origin, intrinsics, width, height) in enumerate(cameras):
        camera_corners = (corners - origin) @ rotation
        front = (camera_corners[:, :, 2] > 0.1).all(axis=1)
        pixels = camera_corners[front] @ intrinsics.T
        pixels = pixels[:, :, :2] / pixels[:, :, 2:3]
        pixels = np.clip(pixels, 0, [width, height])
        minimum, maximum = pixels.min(axis=1), pixels.max(axis=1)
        boxes[index, front] = np.column_stack((minimum, maximum))
        ratios[index, front] = np.prod(maximum - minimum, axis=1) / (width * height)
    return boxes, ratios


def image_similarity(projected, detections, *, ciou=False):
    """与单相机融合的 IoU / CIoU 定义一致，批量计算一幅图上的相似度。"""
    a, b = projected[:, None, :], detections[None, :, :]
    sides_a, sides_b = a[..., 2:] - a[..., :2], b[..., 2:] - b[..., :2]
    valid = (sides_a > 0).all(axis=-1) & (sides_b > 0).all(axis=-1)
    inter = np.maximum(0.0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]))
    intersection = np.prod(inter, axis=-1)
    union = np.prod(sides_a, axis=-1) + np.prod(sides_b, axis=-1) - intersection
    iou = intersection / (union + 1e-7)
    if not ciou:
        return np.where(valid, iou, -np.inf)
    enclosing = np.maximum(a[..., 2:], b[..., 2:]) - np.minimum(a[..., :2], b[..., :2])
    diagonal_sq = np.maximum(np.sum(enclosing**2, axis=-1), 1e-7)
    centers_diff = (a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) * 0.5
    center_penalty = np.sum(centers_diff**2, axis=-1) / diagonal_sq
    angle_a = np.arctan2(sides_a[..., 0], sides_a[..., 1])
    angle_b = np.arctan2(sides_b[..., 0], sides_b[..., 1])
    aspect = 4.0 / np.pi**2 * (angle_b - angle_a) ** 2
    return np.where(
        valid, iou - center_penalty - aspect**2 / np.maximum(1 - iou + aspect, 1e-7), -np.inf
    )
