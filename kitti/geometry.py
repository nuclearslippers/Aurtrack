import numpy as np
import re
from math import cos, log, pi, sin, tan


def read_calib(calib_path):
    with open(calib_path) as f:
        for line in f.readlines():
            if line[:2] == "P2":
                P2 = re.split(" ", line.strip())
                P2 = np.array(P2[-12:], np.float32)
                P2 = P2.reshape((3, 4))
            if line[:14] == "Tr_velo_to_cam" or line[:11] == "Tr_velo_cam":
                vtc_mat = re.split(" ", line.strip())
                vtc_mat = np.array(vtc_mat[-12:], np.float32)
                vtc_mat = vtc_mat.reshape((3, 4))
                vtc_mat = np.concatenate([vtc_mat, [[0, 0, 0, 1]]])
            if line[:7] == "R0_rect" or line[:6] == "R_rect":
                R0 = re.split(" ", line.strip())
                R0 = np.array(R0[-9:], np.float32)
                R0 = R0.reshape((3, 3))
                R0 = np.concatenate([R0, [[0], [0], [0]]], -1)
                R0 = np.concatenate([R0, [[0, 0, 0, 1]]])
    vtc_mat = np.matmul(R0, vtc_mat)
    return (P2, vtc_mat)


def cam_to_velo(cloud, vtc_mat):
    mat = np.ones(shape=(cloud.shape[0], 4), dtype=np.float32)
    mat[:, 0:3] = cloud[:, 0:3]
    mat = np.asmatrix(mat)
    normal = np.asmatrix(vtc_mat).I
    normal = normal[0:3, 0:4]
    transformed_mat = normal * mat.T
    T = np.array(transformed_mat.T, dtype=np.float32)
    return T


def velo_to_cam(cloud, vtc_mat):
    mat = np.ones(shape=(cloud.shape[0], 4), dtype=np.float32)
    mat[:, 0:3] = cloud[:, 0:3]
    mat = np.asmatrix(mat)
    normal = np.asmatrix(vtc_mat)
    normal = normal[0:3, 0:4]
    transformed_mat = normal * mat.T
    T = np.array(transformed_mat.T, dtype=np.float32)
    return T


def read_tracking_label(path, type):

    frame_dict = {}

    names_dict = {}

    with open(path) as f:
        for line in f.readlines():
            line = line.split()
            this_name = line[2]
            frame_id = int(line[0])
            ob_id = int(line[1])

            if this_name in type:
                line = np.array(line[10:17], np.float32).tolist()
                line.append(ob_id)

                if frame_id in frame_dict.keys():
                    frame_dict[frame_id].append(line)
                    names_dict[frame_id].append(this_name)
                else:
                    frame_dict[frame_id] = [line]
                    names_dict[frame_id] = [this_name]

    return frame_dict, names_dict


def read_pose(path):
    pose_per_seq = {}
    pose_path = path
    with open(pose_path) as f:
        PoseList = f.readlines()
        for id, PoseStr in enumerate(PoseList):
            pose = PoseStr.split()
            pose = np.array(pose, dtype=np.float32).reshape((-1, 4))
            pose = np.concatenate([pose, [[0, 0, 0, 1]]])
            pose_per_seq[id] = pose
    return pose_per_seq


def _rotation_x(angle):
    c, s = cos(angle), sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )


def _rotation_y(angle):
    c, s = cos(angle), sin(angle)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _rotation_z(angle):
    c, s = cos(angle), sin(angle)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def read_oxts_pose(path):
    """把 KITTI tracking OXTS 记录转换为相对首帧的 ego pose。

    每行前六列为 lat lon alt roll pitch yaw。平移使用 KITTI
    devkit/pykitti 的 Mercator 投影，旋转使用 Rz @ Ry @ Rx，最后
    左乘首帧位姿的逆，使坐标约定与仓库已有 pose/<seq>/pose.txt
    一致。返回值沿用 read_pose 的 {frame: 4x4} 接口。
    """
    with open(path) as handle:
        rows = [line.split() for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"OXTS 文件为空: {path}")

    packets = []
    for frame_id, values in enumerate(rows):
        if len(values) < 6:
            raise ValueError(f"OXTS 第 {frame_id} 行不足 6 列: {path}")
        packet = np.asarray(values[:6], dtype=np.float64)
        if not np.isfinite(packet).all():
            raise ValueError(f"OXTS 第 {frame_id} 行含 NaN/Inf: {path}")
        packets.append(packet)

    earth_radius = 6378137.0
    scale = cos(float(packets[0][0]) * pi / 180.0)
    absolute_poses = []
    for lat, lon, alt, roll, pitch, yaw in packets:
        translation = np.array(
            [
                scale * lon * pi * earth_radius / 180.0,
                scale * earth_radius * log(tan((90.0 + lat) * pi / 360.0)),
                alt,
            ],
            dtype=np.float64,
        )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = _rotation_z(yaw) @ _rotation_y(pitch) @ _rotation_x(roll)
        pose[:3, 3] = translation
        absolute_poses.append(pose)

    first_inverse = np.linalg.inv(absolute_poses[0])
    return {
        frame_id: (first_inverse @ pose).astype(np.float32)
        for frame_id, pose in enumerate(absolute_poses)
    }
