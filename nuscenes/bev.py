"""nuScenes 的旋转 BEV 框几何和同类去重。"""

from collections import Counter

import cv2
import numpy as np


_CORNERS = 0.5 * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])


def _intersection(offset, size_a, angle_a, size_b, angle_b):
    rect_a = ((0.0, 0.0), tuple(size_a), float(angle_a))
    rect_b = (tuple(offset), tuple(size_b), float(angle_b))
    result, points = cv2.rotatedRectangleIntersection(rect_a, rect_b)
    if result == cv2.INTERSECT_FULL:
        return min(size_a.prod(), size_b.prod())
    if points is None or len(points) < 3:
        return 0.0
    return cv2.contourArea(cv2.convexHull(points))


def _half_extent(sizes, yaw):
    cos_sin = np.abs(np.column_stack((np.cos(yaw), np.sin(yaw))))
    return (sizes[:, :1] * cos_sin + sizes[:, 1:] * cos_sin[:, ::-1]) / 2


def _local_corners(sizes, yaw):
    corners = sizes[:, None, :] * _CORNERS
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x, y = corners[..., 0], corners[..., 1]
    return np.stack((x * cos - y * sin, x * sin + y * cos), axis=-1)


def rotated_gdiou_cost(detections, predictions, enclosure_weight, distance_weight):
    """按旋转 BEV 交集与最小外接矩形计算 1 − GDIoU。"""
    sizes_a, sizes_b = detections[:, 3:5], predictions[:, 3:5]
    yaw_a, yaw_b = detections[:, 6], predictions[:, 6]
    area_a, area_b = sizes_a.prod(axis=1), sizes_b.prod(axis=1)
    angles_a, angles_b = np.degrees(yaw_a), np.degrees(yaw_b)
    corners_a, corners_b = _local_corners(sizes_a, yaw_a), _local_corners(sizes_b, yaw_b)
    offsets = predictions[None, :, :2] - detections[:, None, :2]
    distances_sq = np.square(offsets).sum(axis=2)
    limits = _half_extent(sizes_a, yaw_a)[:, None, :] + _half_extent(sizes_b, yaw_b)[None, :, :]
    overlaps = (np.abs(offsets) < limits).all(axis=2)
    costs = np.full(offsets.shape[:2], np.inf)
    valid_a = (sizes_a > 0).all(axis=1) & np.isfinite(detections).all(axis=1)
    valid_b = (sizes_b > 0).all(axis=1) & np.isfinite(predictions).all(axis=1)
    for row, col in np.argwhere(valid_a[:, None] & valid_b[None, :]):
        offset = offsets[row, col]
        intersection = 0.0
        if overlaps[row, col]:
            intersection = _intersection(
                offset, sizes_a[row], angles_a[row], sizes_b[col], angles_b[col]
            )
            intersection = min(intersection, area_a[row], area_b[col])
        union = area_a[row] + area_b[col] - intersection
        corners = np.concatenate((corners_a[row], corners_b[col] + offset), axis=0)
        width, height = cv2.minAreaRect(corners.astype(np.float32))[1]
        enclosing_area = max(width * height, union)
        enclosing_diag_sq = max(width * width + height * height, 1e-12)
        costs[row, col] = (
            1
            - intersection / union
            + enclosure_weight * (1 - union / enclosing_area)
            + distance_weight * distances_sq[row, col] / enclosing_diag_sq
        )
    return costs


def classwise_nms(detections, centers, dimensions, yaw, thresholds, stats: Counter):
    """从高分开始按类抑制重叠框，返回与输入行对齐的保留掩码。"""
    keep = np.ones(len(detections), dtype=bool)
    labels = np.asarray([det.name for det in detections])
    scores = np.asarray([det.score for det in detections])
    sizes = dimensions[:, :2]
    areas = sizes.prod(axis=1)
    angles = np.degrees(yaw)
    extents = _half_extent(sizes, yaw)
    for name, threshold in thresholds.items():
        if not 0 <= threshold <= 1:
            raise ValueError(f"{name} 的 BEV NMS IoU 门必须在 [0, 1] 内")
        indices = np.flatnonzero(labels == name)
        ranked = indices[np.argsort(-scores[indices], kind="stable")]
        xy = centers[ranked, :2]
        offsets = xy[None, :, :] - xy[:, None, :]
        limits = extents[ranked, None, :] + extents[None, ranked, :]
        overlaps = np.triu((np.abs(offsets) < limits).all(axis=2), k=1)
        removed = 0
        for row, index in enumerate(ranked):
            if not keep[index]:
                continue
            for col in np.flatnonzero(overlaps[row] & keep[ranked]):
                other = ranked[col]
                intersection = _intersection(
                    offsets[row, col], sizes[index], angles[index], sizes[other], angles[other]
                )
                if intersection > threshold * (areas[index] + areas[other] - intersection):
                    keep[other] = False
                    removed += 1
        stats[f"bev_nms_removed/{name}"] += removed
    return keep
