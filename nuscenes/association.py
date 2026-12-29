import numpy as np
from scipy.optimize import linear_sum_assignment


class AssignmentWithRejection:
    """按超过门限的收益分配，允许放弃单条合法但整体收益较低的边。"""

    def match(self, cost_map, all_ids, label_seed, *, both_mask, threshold_both, threshold_only):
        costs = cost_map.cpu().numpy()
        count, track_count = costs.shape
        if both_mask is None:
            both_mask = np.ones(count, dtype=bool)
        limits = np.where(both_mask, threshold_both, threshold_only)
        adjusted = costs - limits[:, None]
        # 每个检测可独立选择不匹配，代价为零。无效边不能取代保留选项。
        objective = np.concatenate(
            (np.where(adjusted < 0, adjusted, np.inf), np.zeros((count, count))), axis=1
        )
        rows, columns = linear_sum_assignment(objective)
        ids = [None] * count
        unmatched = []
        used_tracks = set()
        for detection, track in zip(rows, columns):
            if track < track_count:
                ids[detection] = all_ids[track]
                used_tracks.add(track)
            else:
                ids[detection] = label_seed
                label_seed += 1
                unmatched.append(detection)
        return (
            ids,
            label_seed,
            unmatched,
            [label for index, label in enumerate(all_ids) if index not in used_tracks],
        )


def _sdiou(detection_box, track_boxes):
    """LearnTrack 相机余项的像素 IoU、面积比、中心距离和宽高比。"""
    detection_size = detection_box[2:] - detection_box[:2]
    track_sizes = track_boxes[:, 2:] - track_boxes[:, :2]
    intersection = np.minimum(detection_box[2:], track_boxes[:, 2:]) - np.maximum(
        detection_box[:2], track_boxes[:, :2]
    )
    intersection = np.maximum(intersection + 1, 0).prod(axis=1)
    detection_area = (detection_size + 1).prod()
    track_areas = (track_sizes + 1).prod(axis=1)
    enclosing_size = np.maximum(detection_box[2:], track_boxes[:, 2:]) - np.minimum(
        detection_box[:2], track_boxes[:, :2]
    )
    centers_delta = (
        detection_box[:2] + detection_box[2:] - track_boxes[:, :2] - track_boxes[:, 2:]
    ) / 2
    center_similarity = 1 - np.linalg.norm(centers_delta, axis=1) / np.linalg.norm(
        enclosing_size, axis=1
    )
    area_ratio = np.minimum(detection_area, track_areas) / np.maximum(detection_area, track_areas)
    detection_aspect = detection_size[0] / detection_size[1]
    track_aspects = track_sizes[:, 0] / track_sizes[:, 1]
    aspect_ratio = np.minimum(detection_aspect, track_aspects) / np.maximum(
        detection_aspect, track_aspects
    )
    return (
        intersection / (detection_area + track_areas - intersection)
        + area_ratio * center_similarity * aspect_ratio
    )


def _camera_candidates(detections, raw_boxes, rows, observations, labels, config):
    """按检测顺序对余项贪心分配，每条轨迹只使用一次。"""
    available = [label for label in labels if observations[label][0].z_both]
    if not available:
        return
    prior_dets, prior_boxes = zip(*(observations[label] for label in available))
    gate_boxes = np.stack(prior_boxes)
    camera = np.array([det.camera_index for det in prior_dets])
    image_boxes = np.stack([det.box_2d for det in prior_dets])
    valid = (image_boxes[:, 2:] > image_boxes[:, :2]).all(axis=1)
    for row in rows:
        det = detections[row]
        if not det.z_both or not (det.box_2d[2:] > det.box_2d[:2]).all():
            continue
        box = raw_boxes[row]
        distance = np.linalg.norm(gate_boxes[:, :3] - box[:3], axis=1)
        yaw_delta = (gate_boxes[:, 6] - box[6] + np.pi) % (2 * np.pi) - np.pi
        eligible = np.flatnonzero(
            valid
            & (camera == det.camera_index)
            & (distance <= config.rv_max_distance)
            & (np.abs(yaw_delta) <= config.rv_max_yaw)
        )
        if not len(eligible):
            continue
        similarity = _sdiou(det.box_2d, image_boxes[eligible])
        best = int(np.argmax(similarity))
        if similarity[best] >= config.rv_min_similarity:
            column = eligible[best]
            valid[column] = False
            yield row, available[column]
