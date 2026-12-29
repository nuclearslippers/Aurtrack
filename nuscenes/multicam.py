"""nuScenes 六相机投影、融合和 2D 轨迹延续。"""

from dataclasses import dataclass

import numpy as np

from tracker.detection import Detection, MISSING_SCORE

from .dataset import CAMERAS
from .projection import image_similarity


@dataclass
class CameraDetection(Detection):
    camera_index: int = -1
    velocity_xy: tuple[float, float] | None = None


def fuse_frame(by_class, projected, ratios, cascade, threshold, *, fusion_similarity="ciou"):
    """3D 检测按原顺序选择同类且未占用的最优相机框。"""
    if fusion_similarity not in ("ciou", "iou"):
        raise ValueError(f"不支持的 3D-2D 融合相似度: {fusion_similarity}")
    use_ciou = fusion_similarity == "ciou"
    for class_name in sorted(
        set(by_class) | {label for rows in cascade.values() for label in rows}
    ):
        detections = by_class.setdefault(class_name, [])
        indices = [index for index, _ in detections]
        candidates = []
        similarity = []
        for camera, channel in enumerate(CAMERAS):
            rows = np.asarray(cascade[channel].get(class_name, ()), dtype=float).reshape(-1, 5)
            if not len(rows):
                continue
            if not np.isfinite(rows).all() or ((rows[:, 4] < 0) | (rows[:, 4] > 1)).any():
                raise ValueError(f"{channel}/{class_name}: Cascade 框或分数无效")
            candidates.extend(
                CameraDetection(
                    False,
                    True,
                    False,
                    None,
                    MISSING_SCORE,
                    box[:4],
                    float(box[4]),
                    camera_index=camera,
                )
                for box in rows
            )
            similarity.append(
                image_similarity(projected[camera, indices], rows[:, :4], ciou=use_ciou)
            )
        if not candidates:
            continue
        values = np.concatenate(similarity, axis=1)
        matched = set()
        for i, (index, detection) in enumerate(detections):
            j = int(np.argmax(values[i]))
            if values[i, j] < threshold:
                continue
            support = candidates[j]
            detection.z_2d = detection.z_both = True
            detection.box_2d, detection.score_2d = support.box_2d, support.score_2d
            detection.camera_index = support.camera_index
            detection.projected_area_log = float(np.log(ratios[support.camera_index, index] + 1e-8))
            matched.add(j)
            values[:, j] = -np.inf
        detections.extend((None, det) for j, det in enumerate(candidates) if j not in matched)
