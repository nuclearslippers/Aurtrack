"""将 nuScenes 检测接入 AURTrack 的 AQR、SYU 和 TCF-LC。"""

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from .bev import classwise_nms
from .dataset import CAMERAS, Detection, NuScenesDataset
from .multicam import CameraDetection, fuse_frame
from .projection import CORNERS, project_boxes


def load_geometry(dataset: NuScenesDataset, tokens: set[str]) -> dict:
    """用关键帧元数据构造全球坐标系到相机的投影，以及 SYU 的 LiDAR 原点。"""
    channels = {"LIDAR_TOP", *CAMERAS}
    calibration = dataset.calibration(channels)
    frames = dataset.keyframes(tokens, calibration)
    poses = dataset.ego_poses({row["ego_pose_token"] for row in frames.values()})
    extrinsics = {
        token: (
            Rotation.from_quat(row["rotation"], scalar_first=True).as_matrix(),
            row["translation"],
        )
        for token, row in calibration.items()
    }
    geometry = {}
    for token in tokens:
        sensors = {}
        for channel in channels:
            if (token, channel) not in frames:
                raise ValueError(f"sample {token} 缺少 {channel} 关键帧元数据")
            row = frames[token, channel]
            cs_token = row["calibrated_sensor_token"]
            sensor_rotation, sensor_translation = extrinsics[cs_token]
            pose = poses[row["ego_pose_token"]]
            ego_rotation = Rotation.from_quat(pose["rotation"], scalar_first=True).as_matrix()
            origin = ego_rotation @ sensor_translation + pose["translation"]
            if channel == "LIDAR_TOP":
                # 框 yaw 已经在世界系，只平移注册。SYU 仍能读取真正的 LiDAR 原点。
                registration = np.eye(4)
                registration[:3, 3] = origin
            else:
                intrinsics = np.asarray(calibration[cs_token]["camera_intrinsic"])
                sensors[channel] = (
                    ego_rotation @ sensor_rotation,
                    origin,
                    intrinsics,
                    row["width"],
                    row["height"],
                )
        geometry[token] = (
            registration,
            tuple(sensors[channel] for channel in CAMERAS),
            {channel: frames[token, channel]["token"] for channel in CAMERAS},
        )
    return geometry


def prepare_frame(
    detections: list[Detection],
    registration: np.ndarray,
    cameras: tuple,
    cascade: dict | None = None,
    fusion_threshold: float = 0.5,
    *,
    fusion_similarity: str = "ciou",
    bev_nms=None,
    stats: Counter | None = None,
) -> dict:
    """双模态用匹配相机的 3D 投影面积，3D-only 用六视角中最大的可见面积。"""
    if stats is None and bev_nms:
        stats = Counter()
    by_class = {}
    if detections:
        centers = np.asarray([det.center for det in detections])
        dimensions = np.asarray([det.size for det in detections])[:, [1, 0, 2]]
        rotations = Rotation.from_quat(
            [det.rotation for det in detections], scalar_first=True
        ).as_matrix()
        yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
        if bev_nms:
            keep = classwise_nms(detections, centers, dimensions, yaw, bev_nms, stats)
            detections = [det for det, retain in zip(detections, keep) if retain]
            centers, dimensions, rotations, yaw = (
                centers[keep],
                dimensions[keep],
                rotations[keep],
                yaw[keep],
            )
        corners = (CORNERS * dimensions[:, None]) @ rotations.transpose(0, 2, 1) + centers[:, None]
        projected, ratios = project_boxes(corners, cameras)
        boxes = np.column_stack((centers - registration[:3, 3], dimensions, yaw))
        for index, (det, box, area) in enumerate(
            zip(detections, boxes, np.log(ratios.max(axis=0) + 1.0e-8))
        ):
            by_class.setdefault(det.name, []).append(
                (
                    index,
                    CameraDetection(
                        z_3d=True,
                        z_2d=False,
                        z_both=False,
                        box_3d=box,
                        score_3d=det.score,
                        box_2d=None,
                        score_2d=-1.0,
                        projected_area_log=float(area),
                        velocity_xy=det.velocity,
                    ),
                )
            )
    else:
        projected, ratios = np.empty((len(cameras), 0, 4)), np.empty((len(cameras), 0))
    if cascade is not None:
        fuse_frame(
            by_class,
            projected,
            ratios,
            cascade,
            fusion_threshold,
            fusion_similarity=fusion_similarity,
        )

    return {name: [det for _, det in rows] for name, rows in by_class.items()}


def prepare_tracking_frame(detections, registration, cameras, cascade, config):
    categories = config["categories"]

    filtered = [det for det in detections if det.score > categories[det.name]["input_3d_score"]]
    nms = {name: row["bev_nms_iou"] for name, row in categories.items()}
    return prepare_frame(
        filtered, registration, cameras, cascade, config["tracker"]["fusion_threshold"], bev_nms=nms
    )
