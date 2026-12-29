import math

import torch


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """将角度包装到 ``[-pi, pi)``。"""
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def normalize_yaw_mod_pi(detected_yaw: torch.Tensor, prior_yaw: torch.Tensor) -> torch.Tensor:
    """选择与先验最接近的检测等价朝向，残差落在 ``[-pi/2, pi/2)``。"""
    residual = torch.remainder(detected_yaw - prior_yaw + math.pi / 2.0, math.pi) - math.pi / 2.0
    return wrap_to_pi(prior_yaw + residual)


def box_corners(box: torch.Tensor) -> torch.Tensor:
    """计算中心式 7D 框的 8 个 world 系角点。"""
    if box.shape != (7,):
        raise ValueError("box 必须是 shape=(7,) 的张量")
    signs = torch.tensor(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=box.dtype,
        device=box.device,
    )
    offsets = 0.5 * signs * box[3:6]
    cosine, sine = torch.cos(box[6]), torch.sin(box[6])
    rotated = offsets.clone()
    rotated[:, 0] = cosine * offsets[:, 0] - sine * offsets[:, 1]
    rotated[:, 1] = sine * offsets[:, 0] + cosine * offsets[:, 1]
    return box[:3].unsqueeze(0) + rotated


def resize_around_nearest_corner(
    box: torch.Tensor,
    target_dimensions: torch.Tensor,
    sensor_origin: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """修改 l/w/h，同时固定离当前 LiDAR 原点最近的原框角点。"""
    if target_dimensions.shape != (3,):
        raise ValueError("target_dimensions 必须是 shape=(3,)")
    if sensor_origin.shape != (3,):
        raise ValueError("sensor_origin 必须是 shape=(3,)")
    if not bool(torch.all(target_dimensions > 0)):
        raise ValueError("修复后的尺寸必须全部为正")

    original_corners = box_corners(box)
    anchor_index = int(
        torch.argmin(
            torch.linalg.vector_norm(original_corners - sensor_origin.unsqueeze(0), dim=1)
        ).item()
    )
    resized = box.clone()
    resized[3:6] = target_dimensions
    target_corners = box_corners(resized)
    resized[:3] += original_corners[anchor_index] - target_corners[anchor_index]
    return resized, anchor_index


def _length_relation(box_or_dimensions: torch.Tensor) -> bool:
    """返回 l>=w；只用于判断是否需要交换 l/w。"""
    values = box_or_dimensions.reshape(-1)
    if values.numel() == 7:
        length, width = values[3], values[4]
    elif values.numel() == 3:
        length, width = values[0], values[1]
    else:
        raise ValueError("输入必须是 7D 框或 3D 尺寸")
    return bool((length >= width).item())
