from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from windows import contiguous_slices, deployment_episodes

from .dataset import GT_CLASSES, TRACKING_CLASSES, load_detections
from .frame import load_geometry

CLASSES = tuple(sorted(TRACKING_CLASSES))
DT = 0.5
INIT_SCORE = 0.30

CLASS_RANGE = {
    name: 40 if name in ("bicycle", "motorcycle", "pedestrian") else 50 for name in CLASSES
}


def load_ground_truth(dataset, geometry):
    categories = {row["token"]: GT_CLASSES.get(row["name"]) for row in dataset._table("category")}
    instances = {
        row["token"]: categories[row["category_token"]] for row in dataset._table("instance")
    }
    by_frame = defaultdict(lambda: defaultdict(list))
    for row in dataset._table("sample_annotation"):
        sample = row["sample_token"]
        if sample not in geometry:
            continue
        instance = row["instance_token"]
        name = instances[instance]
        if name is None:
            continue
        origin = geometry[sample][0][:3, 3]
        center = np.asarray(row["translation"])
        width, length, height = row["size"]
        if np.linalg.norm(center[:2] - origin[:2]) > CLASS_RANGE[name]:
            continue
        rotation = Rotation.from_quat(row["rotation"], scalar_first=True).as_matrix()
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        box = np.array([*center, length, width, height, yaw])
        if not np.isfinite(box).all() or min(length, width, height) <= 0:
            raise ValueError(f"GT {row['token']} 的框无效")
        has_points = row["num_lidar_pts"] + row["num_radar_pts"] > 0
        by_frame[sample][name].append((instance, box, has_points))
    return by_frame


@dataclass
class Episode:
    scene: str
    instance: str
    frame_start: int
    data: tuple[torch.Tensor, ...]
    starts: np.ndarray
    lengths: np.ndarray
    has_miss: np.ndarray


def retain_starts(episode, length, stride):
    matching = episode.lengths == length
    starts = episode.starts[matching]
    recovery = episode.starts[matching & episode.has_miss]
    if not len(starts):
        return []
    # 先保留最早的恢复窗口，再按起点顺序保留相距至少 stride 的窗口。
    anchor = int(recovery[0] if len(recovery) else starts[0])
    retained = []
    last = -stride
    for start in starts:
        start = int(start)
        if start - last >= stride and (start == anchor or abs(start - anchor) >= stride):
            retained.append(start)
            last = start
    return retained


from scipy.optimize import linear_sum_assignment


def center_distance_matches(labels, boxes, max_dist):
    """Pair GT and detections by ground-plane distance, excluding empty GT boxes."""
    eligible = [i for i, (_, _, has_points) in enumerate(labels) if has_points]
    if not eligible or not len(boxes):
        return {}
    gt_xy = np.stack([labels[i][1][:2] for i in eligible])
    det_xy = boxes[:, :2]
    dist = np.linalg.norm(gt_xy[:, None, :] - det_xy[None, :, :], axis=2)
    cost = np.where(dist <= max_dist, dist, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return {eligible[r]: int(c) for r, c in zip(rows, cols) if dist[r, c] <= max_dist}


def collect_tracks_cv(
    samples, geometry, gt, detections, cascade, *, frame_builder, tracking_gates, windows
):
    tracks = defaultdict(list)
    for index, sample in enumerate(samples):
        token = sample.token
        registration, cameras, _ = geometry[token]
        frame = frame_builder(detections[token], registration, cameras, cascade[token])
        for name, labels in gt.get(token, {}).items():
            gates = tracking_gates[name]
            floor = gates["update_score"]
            rows = [det for det in frame.get(name, ()) if det.z_3d and det.score_3d > floor]
            boxes = np.array([det.box_3d for det in rows], dtype=np.float64).reshape(-1, 7)
            if len(boxes):
                boxes[:, :3] += registration[:3, 3]
            matches = center_distance_matches(labels, boxes, windows["match_distance"])
            for i, (instance, target, _) in enumerate(labels):
                if i in matches:
                    j = matches[i]
                    det = rows[j]
                    quality = (
                        det.score_3d,
                        float(det.z_2d),
                        det.score_2d if det.z_2d else 0.0,
                        det.projected_area_log,
                    )
                    gate = "init_score_both" if det.z_both else "init_score_3d_only"
                    vel = det.velocity_xy if det.velocity_xy is not None else (0.0, 0.0)
                    tracks[name, instance].append(
                        (index, target, boxes[j], 1, quality, vel, det.score_3d > gates[gate])
                    )
                else:
                    tracks[name, instance].append(
                        (index, target, target, 0, (0.0,) * 4, (0.0, 0.0), False)
                    )
    return tracks


def track_episodes_cv(scene, instance, rows, windows):
    frames, gt, observations, mask, features, velocities, can_start = zip(*rows)
    mask = np.asarray(mask)
    features = np.asarray(features, dtype=np.float32)
    velocities = np.asarray(velocities, dtype=np.float32)
    can_start = np.asarray(can_start, dtype=bool)
    for start, end in contiguous_slices(list(frames)):
        for ep_start, ep_end in deployment_episodes(mask[start:end], windows["max_miss"]):
            left, right = start + ep_start, start + ep_end
            hits = mask[left:right]
            starts = np.flatnonzero(hits & can_start[left:right])
            ends = np.flatnonzero(hits) + 1
            lengths = ends[None, :] - starts[:, None]
            counts = np.r_[0, hits.cumsum()]
            hits_per_window = counts[ends][None, :] - counts[starts][:, None]
            i, j = np.nonzero(
                (lengths >= windows["min_length"]) & (hits_per_window >= windows["min_hits"])
            )
            if len(i):
                data = (
                    torch.tensor(np.asarray(gt[left:right]), dtype=torch.float32),
                    torch.tensor(np.asarray(observations[left:right]), dtype=torch.float32),
                    torch.from_numpy(hits),
                    torch.from_numpy(features[left:right]),
                    torch.from_numpy(velocities[left:right]),
                )
                yield Episode(
                    scene,
                    instance,
                    frames[left],
                    data,
                    starts[i],
                    lengths[i, j],
                    hits_per_window[i, j] < lengths[i, j],
                )


def select_windows_cv(episodes, length, windows):
    if length != windows["long_window"]:
        for episode in episodes:
            starts = retain_starts(episode, length, windows["stride"])
            if starts:
                yield episode, starts
        return
    selected = {}
    for episode in episodes:
        for index in np.flatnonzero(episode.lengths == length):
            start = int(episode.starts[index])
            priority = (
                bool(episode.has_miss[index]),
                float(episode.data[3][start, 0]) < INIT_SCORE,
            )
            previous = selected.get(episode.instance)
            if previous is None or priority > previous[0]:
                selected[episode.instance] = (priority, episode, start)
    for _, episode, start in selected.values():
        yield episode, [start]


def pack_group_cv(episodes, length, gates, windows):
    batches, metadata = [], []
    for episode, starts in select_windows_cv(episodes, length, windows):
        starts_t = torch.tensor(starts, dtype=torch.long)
        frames = starts_t[:, None] + torch.arange(length)
        batches.append(tuple(data[frames] for data in episode.data))
        metadata.extend(
            (episode.scene, episode.instance, episode.frame_start + start) for start in starts
        )
    if not batches:
        raise ValueError(f"未构建出 {length} 帧窗口")
    tensors = tuple(torch.cat(column) for column in zip(*batches))
    gt, observations, mask, quality, velocity = tensors
    hits = mask.bool()
    first = quality[:, 0]
    birth_gate = torch.where(
        first[:, 1].bool(), gates["init_score_both"], gates["init_score_3d_only"]
    )
    gap = torch.zeros(len(hits), dtype=torch.long)
    longest_gap = 0
    for hit in hits.T:
        gap = torch.where(hit, 0, gap + 1)
        longest_gap = max(longest_gap, int(gap.max()))
    if (
        not all(t.isfinite().all() for t in tensors)
        or not (gt[..., 3:6] > 0).all()
        or not (observations[..., 3:6] > 0).all()
        or not hits[:, (0, -1)].all()
        or not (hits.sum(1) >= windows["min_hits"]).all()
        or not (first[:, 0] > birth_gate).all()
        or not (quality[..., 0][hits] > gates["update_score"]).all()
        or quality[~hits].any()
        or longest_gap > windows["max_miss"]
    ):
        raise ValueError(f"{length} 帧窗口张量或门控校验失败")
    misses = (~hits.all(1)).tolist()
    stats = dict(
        windows=len(metadata),
        instances=len({row[1] for row in metadata}),
        scenes=len({row[0] for row in metadata}),
        hits=int(hits.sum()),
        miss_frames=int((~hits).sum()),
        max_gap=longest_gap,
        windows_with_miss=sum(misses),
        births_below_030=int((first[:, 0] < INIT_SCORE).sum()),
        updates_below_030=int((hits[:, 1:] & (quality[:, 1:, 0] < INIT_SCORE)).sum()),
    )
    return dict(tensors=tensors, metadata=metadata), stats


def compute_empirical_cv_priors(groups: dict) -> dict:
    """仅从 train 缓存计算 split_cv_cv 的物理 Q0/R0 与经验速度方差。"""
    dxy, dz, dsz, dyaw, dv = [], [], [], [], []
    ax_all, az_all, asz_all, ayaw_all = [], [], [], []
    for g in groups.values():
        gt, obs, mask, _qual, vel = g["tensors"]
        hits = mask.bool()
        diff = obs[hits] - gt[hits]
        dxy.append(diff[:, :2])
        dz.append(diff[:, 2:3])
        dsz.append(diff[:, 3:6])
        dyaw.append(torch.remainder(diff[:, 6] + np.pi / 2, np.pi) - np.pi / 2)
        gt_v = (gt[:, 1:, :2] - gt[:, :-1, :2]) / DT
        hit_v = hits[:, :-1]
        dv.append((vel[:, :-1][hit_v] - gt_v[hit_v]))
        axy = (gt_v[:, 1:] - gt_v[:, :-1]) / DT
        ax_all.append(axy.reshape(-1))
        vz = (gt[:, 1:, 2] - gt[:, :-1, 2]) / DT
        az_all.append(((vz[:, 1:] - vz[:, :-1]) / DT).reshape(-1))
        asz_all.append((gt[:, 1:, 3:6] - gt[:, :-1, 3:6]).reshape(-1))
        vyaw = (torch.remainder(gt[:, 1:, 6] - gt[:, :-1, 6] + np.pi, 2 * np.pi) - np.pi) / DT
        ayaw_all.append(((vyaw[:, 1:] - vyaw[:, :-1]) / DT).reshape(-1))

    def rob_var(chunks, floor=1e-4, pct=99.0):
        arr = torch.cat(chunks).numpy().reshape(-1)
        cap = np.percentile(np.abs(arr), pct)
        arr = np.clip(arr, -cap, cap)
        return max(floor, float(np.mean(arr**2)))

    r_xy = max(1e-3, float(torch.cat(dxy).pow(2).mean()))
    r_z = max(1e-3, float(torch.cat(dz).pow(2).mean()))
    r_sz = max(1e-3, float(torch.cat(dsz).pow(2).mean()))
    r_yaw = max(1e-4, float(torch.cat(dyaw).pow(2).mean()))
    r_vel = rob_var(dv, floor=0.05, pct=99.0)
    q_xy = rob_var(ax_all, floor=0.05, pct=99.0)
    q_z = rob_var(az_all, floor=0.01, pct=99.0)
    q_sz = max(1e-4, rob_var(asz_all, floor=1e-4, pct=99.0) / DT)
    q_yaw = rob_var(ayaw_all, floor=1e-3, pct=99.0)
    return {
        "base_q": [q_xy, q_z, q_sz, q_yaw],
        "base_r": [r_xy, r_z, r_sz, r_yaw],
        "velocity_noise": r_vel,
    }


def collect_split_cv(
    dataset, names, source, load_cascade, *, frame_builder, tracking_gates, windows
):
    scenes = {name: dataset.scene_samples(name) for name in names}
    tokens = {sample.token for samples in scenes.values() for sample in samples}
    print(f"读取 {len(scenes)} 场、{len(tokens)} 帧的检测、标定与 GT", flush=True)
    _, detections = load_detections(source, tokens)
    geometry = load_geometry(dataset, tokens)
    gt = load_ground_truth(dataset, geometry)
    output = {name: [] for name in CLASSES}
    for index, (scene, samples) in enumerate(scenes.items(), 1):
        keyframes = {sample.token: geometry[sample.token][2] for sample in samples}
        cascade = load_cascade(scene, keyframes)
        tracks = collect_tracks_cv(
            samples,
            geometry,
            gt,
            detections,
            cascade,
            frame_builder=frame_builder,
            tracking_gates=tracking_gates,
            windows=windows,
        )
        for (name, instance), rows in tracks.items():
            output[name].extend(track_episodes_cv(scene, instance, rows, windows))
        if index % 100 == 0 or index == len(scenes):
            print(f"已处理 {index}/{len(scenes)} 场", flush=True)
    return output, len(tokens)
