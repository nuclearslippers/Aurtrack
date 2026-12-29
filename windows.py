import numpy as np
from typing import List, Tuple


def contiguous_slices(frames: List[int]) -> List[Tuple[int, int]]:
    if not frames:
        return []
    starts = [0]
    ends: List[int] = []
    for index, delta in enumerate(np.diff(frames)):
        if int(delta) != 1:
            ends.append(index + 1)
            starts.append(index + 1)
    ends.append(len(frames))
    return list(zip(starts, ends))


def miss_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    index = 0
    while index < len(mask):
        if int(mask[index]) == 1:
            index += 1
            continue
        start = index
        while index < len(mask) and int(mask[index]) == 0:
            index += 1
        runs.append((start, index))
    return runs


def deployment_episodes(mask: np.ndarray, max_miss: int) -> List[Tuple[int, int]]:
    """按 tracker 寿命切 [start,end)；episode 首帧命中，单次 miss 最多 max_miss。"""
    episodes: List[Tuple[int, int]] = []
    length = len(mask)
    start = next((i for i, value in enumerate(mask) if int(value) == 1), length)
    while start < length:
        index = start + 1
        was_split = False
        while index < length:
            if int(mask[index]) == 1:
                index += 1
                continue
            gap_start = index
            while index < length and int(mask[index]) == 0:
                index += 1
            if index - gap_start > max_miss:
                episodes.append((start, gap_start + max_miss))
                start = index if index < length else length
                was_split = True
                break
        if not was_split:
            episodes.append((start, length))
            break
    return [(a, b) for a, b in episodes if b > a]


def max_gap(mask: np.ndarray) -> int:
    return max((end - start for start, end in miss_runs(mask)), default=0)


def iou_3d_aabb(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    有向 3D box 的 AABB 近似 IoU（配对用，阈值 0.1 量级足够）。
    boxes1: (N,7) [x,y,z,l,w,h,ry]，boxes2: (M,7)。返回 (N,M) IoU。
    """

    def aabb(boxes):
        # 8 角点 (±l/2, ±w/2, ±h/2) 绕 z 旋转 ry 后平移
        x, y, z = boxes[:, 0], boxes[:, 1], boxes[:, 2]
        l, w, h = boxes[:, 3], boxes[:, 4], boxes[:, 5]
        ry = boxes[:, 6]
        o = np.stack(np.meshgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]), -1).reshape(-1, 3)  # (8,3)
        dims = np.stack([l, w, h], 1)[:, None] * o[None]  # (N,8,3)
        c, s = np.cos(ry)[:, None], np.sin(ry)[:, None]
        xr = dims[..., 0] * c - dims[..., 1] * s
        yr = dims[..., 0] * s + dims[..., 1] * c
        zr = dims[..., 2]
        corners = np.stack([xr, yr, zr], -1) + np.stack([x, y, z], 1)[:, None]
        return np.stack([corners.min(1), corners.max(1)], 1)  # (N,2,3)

    a1, a2 = aabb(boxes1), aabb(boxes2)  # (N,2,3),(M,2,3)
    inter_min = np.maximum(a1[:, None, 0], a2[None, :, 0])
    inter_max = np.minimum(a1[:, None, 1], a2[None, :, 1])
    inter = np.clip(inter_max - inter_min, 0, None)
    inter_vol = inter[..., 0] * inter[..., 1] * inter[..., 2]
    vol1 = (a1[:, 1] - a1[:, 0]).prod(1)
    vol2 = (a2[:, 1] - a2[:, 0]).prod(1)
    union = vol1[:, None] + vol2[None, :] - inter_vol
    return np.where(union > 1e-9, inter_vol / union, 0.0)
