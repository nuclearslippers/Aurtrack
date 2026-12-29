import numpy as np
from tracker.geometry import bb3d_2_bb2d_numpy, register_bbs_numpy_initial
from kitti.geometry import velo_to_cam
from tracker.detection import Detection, MISSING_SCORE
from adaptive_qr.model import projected_area_log


def project_3d_to_2d(objects_kitti: np.ndarray, V2C: np.ndarray, P2: np.ndarray) -> np.ndarray:
    N = len(objects_kitti)
    if N == 0:
        return np.zeros((0, 4), dtype=np.float32)

    boxes_2d = np.zeros((N, 4), dtype=np.float32)
    for i in range(N):
        h, w, l = objects_kitti[i, 0], objects_kitti[i, 1], objects_kitti[i, 2]
        xyz_velo = objects_kitti[i, 3:6].reshape(1, 3)
        xyz_cam = velo_to_cam(xyz_velo, V2C)[0, :3]
        yaw = objects_kitti[i, 6]
        # bb3d_2_bb2d_numpy 期望 [x_cam, y_cam_bottom, z_cam, l, w, h, yaw_cam]
        box_cam = np.array([xyz_cam[0], xyz_cam[1], xyz_cam[2], l, w, h, yaw])
        boxes_2d[i] = bb3d_2_bb2d_numpy(box_cam, P2)[0]
    return boxes_2d


def _iou_2d(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / (union + 1e-7)


def _ciou_2d(box_a: np.ndarray, box_b: np.ndarray) -> float:
    box_a = np.asarray(box_a, dtype=np.float64).reshape(-1)
    box_b = np.asarray(box_b, dtype=np.float64).reshape(-1)
    if box_a.size != 4 or box_b.size != 4:
        raise ValueError("2D box 必须包含 4 个坐标")
    if not np.isfinite(box_a).all() or not np.isfinite(box_b).all():
        return -1.0

    width_a = float(box_a[2] - box_a[0])
    height_a = float(box_a[3] - box_a[1])
    width_b = float(box_b[2] - box_b[0])
    height_b = float(box_b[3] - box_b[1])
    if min(width_a, height_a, width_b, height_b) <= 0.0:
        return -1.0

    iou = float(_iou_2d(box_a, box_b))
    center_ax = float((box_a[0] + box_a[2]) * 0.5)
    center_ay = float((box_a[1] + box_a[3]) * 0.5)
    center_bx = float((box_b[0] + box_b[2]) * 0.5)
    center_by = float((box_b[1] + box_b[3]) * 0.5)
    center_distance_sq = (center_ax - center_bx) ** 2 + (center_ay - center_by) ** 2

    enclosing_width = float(max(box_a[2], box_b[2]) - min(box_a[0], box_b[0]))
    enclosing_height = float(max(box_a[3], box_b[3]) - min(box_a[1], box_b[1]))
    enclosing_diagonal_sq = enclosing_width**2 + enclosing_height**2
    distance_penalty = center_distance_sq / max(enclosing_diagonal_sq, 1e-7)

    aspect_penalty = (4.0 / np.pi**2) * (
        np.arctan(width_b / height_b) - np.arctan(width_a / height_a)
    ) ** 2
    alpha = aspect_penalty / max(1.0 - iou + aspect_penalty, 1e-7)
    return float(iou - distance_penalty - alpha * aspect_penalty)


def _fusion_similarity_2d(box_a: np.ndarray, box_b: np.ndarray, similarity: str) -> float:
    name = str(similarity).lower()
    if name == "iou":
        return _iou_2d(box_a, box_b)
    if name == "ciou":
        return _ciou_2d(box_a, box_b)
    raise ValueError(f"不支持的 3D-2D 融合相似度: {similarity}")


def build_fused_detections(
    objects_3d: np.ndarray,
    scores_3d: np.ndarray,
    detections_2d: np.ndarray,
    V2C: np.ndarray,
    P2: np.ndarray,
    iou_threshold: float = 0.1,
    similarity: str = "iou",
):
    similarity = str(similarity).lower()
    if similarity not in ("iou", "ciou"):
        raise ValueError(f"不支持的 3D-2D 融合相似度: {similarity}")
    if not np.isfinite(iou_threshold):
        raise ValueError("3D-2D 融合阈值必须是有限数")

    N = len(objects_3d)
    M = len(detections_2d)

    if N == 0 and M == 0:
        return []
    if N == 0:
        # 无 3D 检测：全部 2D 检测为 D2d_only
        return [
            Detection(
                z_3d=False,
                z_2d=True,
                z_both=False,
                box_3d=None,
                score_3d=MISSING_SCORE,
                box_2d=detections_2d[j, :4].copy(),
                score_2d=float(detections_2d[j, 4]),
            )
            for j in range(M)
        ]
    projected = project_3d_to_2d(objects_3d, V2C, P2)
    area_features = [projected_area_log(box) for box in projected]
    if M == 0:
        # 无 2D 检测：全部 3D 检测为 D3d_only
        return [
            Detection(
                z_3d=True,
                z_2d=False,
                z_both=False,
                box_3d=objects_3d[i].copy(),
                score_3d=float(scores_3d[i]),
                box_2d=None,
                score_2d=MISSING_SCORE,
                projected_area_log=area_features[i],
            )
            for i in range(N)
        ]

    matched_2d_idx = set()
    detections: list = []

    # 3D 检测原序：匹配上 2D -> D_both，否则 D3d_only
    for i in range(N):
        best_similarity, best_j = 0.0, -1
        for j in range(M):
            if j in matched_2d_idx:
                continue
            candidate_similarity = _fusion_similarity_2d(
                projected[i], detections_2d[j, :4], similarity
            )
            if candidate_similarity > best_similarity:
                best_similarity, best_j = candidate_similarity, j

        if best_similarity >= iou_threshold and best_j >= 0:
            matched_2d_idx.add(best_j)
            detections.append(
                Detection(
                    z_3d=True,
                    z_2d=True,
                    z_both=True,
                    box_3d=objects_3d[i].copy(),
                    score_3d=float(scores_3d[i]),
                    box_2d=detections_2d[best_j, :4].copy(),
                    score_2d=float(detections_2d[best_j, 4]),
                    projected_area_log=area_features[i],
                )
            )
        else:
            detections.append(
                Detection(
                    z_3d=True,
                    z_2d=False,
                    z_both=False,
                    box_3d=objects_3d[i].copy(),
                    score_3d=float(scores_3d[i]),
                    box_2d=None,
                    score_2d=MISSING_SCORE,
                    projected_area_log=area_features[i],
                )
            )

    # 2D 检测原序：未被 3D 占用的 -> D2d_only
    for j in range(M):
        if j in matched_2d_idx:
            continue
        detections.append(
            Detection(
                z_3d=False,
                z_2d=True,
                z_both=False,
                box_3d=None,
                score_3d=MISSING_SCORE,
                box_2d=detections_2d[j, :4].copy(),
                score_2d=float(detections_2d[j, 4]),
            )
        )

    return detections


def state_to_kitti(state, pose_inv, v2c, p2):
    """
    功能说明：
    - 输入：state (7,) world-frame 轨迹状态 [x,y,z,l,w,h,yaw]（torch tensor 或 np array）
             pose_inv: pose 的逆矩阵（world→velo），None 表示未做 pose 注册、状态已在 velo 系
             v2c: velodyne→camera 变换矩阵，p2: 3×4 投影矩阵
    - 输出：(box2d, box3d_cam)
             box2d = [x1,y1,x2,y2] 图像坐标 2D 框
             box3d_cam = [x,y,z,l,w,h,ry] 相机系 3D 框（KITTI label 字段顺序）
    - 作用：复用输出写入的投影链（反注册 → ry 变换 → z 中心转底面 → velo_to_cam → bb3d_2_bb2d），
             把 world-frame 轨迹状态投影成 KITTI 输出所需的 2D+3D 框。供 2D 辅助轨迹延续匹配与输出写入共用。
    """
    if hasattr(state, "detach"):
        state = state.detach().cpu().numpy()
    state = np.asarray(state, dtype=np.float32).reshape(-1)

    box = np.zeros((1, 7), dtype=np.float32)
    box[0, 0:3] = state[0:3]  # x, y, z (world)
    box[0, 3:7] = state[3:7]  # l, w, h, yaw (world)
    if pose_inv is not None:
        # register_bbs_numpy_initial 是 in-place 修改：用 pose_inv 把 world 反注册回 velo
        box = register_bbs_numpy_initial(box, pose_inv)
    box[:, 6] = -box[:, 6] - np.pi / 2  # yaw → camera ry 约定
    box[:, 2] -= box[:, 5] / 2  # z 中心 → z 底面
    box[:, 0:3] = velo_to_cam(box[:, 0:3], v2c)[:, 0:3]  # velo → cam
    box3d_cam = box[0]  # (7,) [x,y,z,l,w,h,ry]
    box2d = bb3d_2_bb2d_numpy(box3d_cam, p2)[0]  # [x1,y1,x2,y2]
    return box2d, box3d_cam


def state_to_2d_box(state, pose_inv, v2c, p2):
    """
    功能说明：
    - 输入：同 state_to_kitti
    - 输出：[x1, y1, x2, y2] 图像坐标 2D 框
    - 作用：state_to_kitti 的薄包装，只取 2D 框，供 2D 辅助轨迹延续匹配使用
    """
    box2d, _ = state_to_kitti(state, pose_inv, v2c, p2)
    return box2d


def match_2d_continuation(track_states, avail_dets, pose_inv, v2c, p2, iou_threshold: float = 0.5):
    """
    2D 辅助轨迹延续 -- 关联阶段的 2D-轨迹 匹配（打标签用）。
    本函数只产出"延续标签"（label -> 2D 分），不修改轨迹状态；标签由后续轨迹管理阶段应用。
    功能说明：
    - 输入：track_states: list of (label, predicted_state)——当前帧处于预测态（无 3D 匹配）的轨迹
             avail_dets: List[Detection]--D2d_only (z_3d=0,z_2d=1) [x1,y1,x2,y2,score]——未被 3D 检测占用的 2D 检测
             pose_inv, v2c, p2: 投影所需标定，iou_threshold: 匹配 IoU 阈值
    - 输出：dict {label: 2d_score}——命中的轨迹 label → 其匹配到的 2D 检测 score
    - 作用：构造全部轨迹与 2D-only 检测的 IoU 矩阵，反复选择当前最大可行 IoU 边并消费行列；
             首选检测被占用的轨迹仍会继续尝试第二优检测，每个 2D 检测最多延续一条轨迹
    """
    matches = {}
    K = len(avail_dets)
    if K == 0 or len(track_states) == 0:
        return matches

    projected = [state_to_2d_box(state, pose_inv, v2c, p2) for _, state in track_states]
    ious = np.asarray(
        [[_iou_2d(box2d, detection.box_2d) for detection in avail_dets] for box2d in projected],
        dtype=np.float64,
    )
    return match_2d_continuation_from_iou(
        [label for label, _ in track_states], avail_dets, ious, iou_threshold
    )


def match_2d_continuation_from_iou(labels, avail_dets, ious, iou_threshold):
    """在投影已配对的 IoU 矩阵上做一对一延续，行是轨迹，列是 2D 检测。"""
    matches = {}
    remaining_tracks = list(range(len(labels)))
    remaining_detections = list(range(len(avail_dets)))
    while remaining_tracks and remaining_detections:
        block = ious[np.ix_(remaining_tracks, remaining_detections)]
        feasible = np.isfinite(block) & (block >= iou_threshold)
        if not feasible.any():
            break
        masked = np.where(feasible, block, -np.inf)
        local_track, local_detection = np.unravel_index(int(np.argmax(masked)), masked.shape)
        track_index = remaining_tracks.pop(local_track)
        detection_index = remaining_detections.pop(local_detection)
        label = labels[track_index]
        matches[label] = float(avail_dets[detection_index].score_2d)
    return matches
