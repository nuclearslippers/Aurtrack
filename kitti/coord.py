from __future__ import annotations
import numpy as np

from kitti.geometry import read_pose, read_calib, read_tracking_label, cam_to_velo  # noqa: E401,F401


def convert_bbs_type_numpy(boxes: np.ndarray, input_box_type: str = "Kitti") -> np.ndarray:

    boxes = np.array(boxes)
    assert input_box_type in ("Kitti", "OpenPCDet", "Waymo"), "unsupported box type"
    if input_box_type in ("OpenPCDet", "Waymo"):
        return boxes
    if boxes.shape[1] % 7 != 0:
        raise ValueError("列数须为 7 的倍数")
    num_box_sets = boxes.shape[1] // 7
    new_boxes = np.copy(boxes)
    for i in range(num_box_sets):
        b = i * 7
        h, w, l = boxes[:, b + 0], boxes[:, b + 1], boxes[:, b + 2]
        x, y, z = boxes[:, b + 3], boxes[:, b + 4], boxes[:, b + 5]
        yaw = boxes[:, b + 6]
        new_boxes[:, b + 0] = x
        new_boxes[:, b + 1] = y
        new_boxes[:, b + 2] = z + h / 2  # 盒底 -> 中心
        new_boxes[:, b + 3] = l
        new_boxes[:, b + 4] = w
        new_boxes[:, b + 5] = h
        new_boxes[:, b + 6] = (np.pi - yaw) + (np.pi / 2)  # camera ry -> tracker/lidar yaw
    return new_boxes


def get_registration_angle_numpy(pose_matrices: np.ndarray) -> np.ndarray:

    single = pose_matrices.ndim == 2
    mats = pose_matrices[None] if single else pose_matrices
    cos_theta = np.clip(mats[:, 0, 0], -1.0, 1.0)
    sin_theta = mats[:, 1, 0]
    theta_cos = np.arccos(cos_theta)
    angles = np.where(sin_theta >= 0, theta_cos, 2 * np.pi - theta_cos)
    return angles[0] if single else angles


def register_bbs_numpy_initial(boxes: np.ndarray, poses: np.ndarray) -> np.ndarray:

    if poses is None:
        return boxes
    boxes = np.array(boxes, dtype=np.float32)
    poses = np.array(poses, dtype=np.float32)
    assert boxes.shape[0] == poses.shape[0], "boxes 与 poses 帧数须一致"
    transformed = np.copy(boxes)
    num_box_sets = boxes.shape[1] // 7
    world_yaws = get_registration_angle_numpy(poses)
    ones = np.ones((boxes.shape[0], 1), dtype=np.float32)
    for i in range(num_box_sets):
        b = i * 7
        xyz1 = np.concatenate([boxes[:, b : b + 3], ones], axis=-1)  # (T,4)

        xyz_world = np.einsum("ij,ikj->ik", xyz1, poses)  # (T,4) 逐帧 pose.T
        transformed[:, b : b + 3] = xyz_world[:, :3]
        transformed[:, b + 6] = boxes[:, b + 6] + world_yaws
    return transformed
