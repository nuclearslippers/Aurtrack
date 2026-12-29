from __future__ import annotations

import os
from kitti.geometry import read_oxts_pose
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np

from kitti.coord import (
    cam_to_velo,
    convert_bbs_type_numpy,
    read_calib,
    read_pose,
    read_tracking_label,
    register_bbs_numpy_initial,
)

Box = np.ndarray


from windows import contiguous_slices, deployment_episodes, max_gap, iou_3d_aabb
from kitti.readers import build_2d_reader, build_3d_reader
from tracker.fusion import build_fused_detections, project_3d_to_2d
from adaptive_qr.model import projected_area_log
from types import SimpleNamespace


class Windows:
    def _load_gt_tracks(self, seq_id: int) -> Dict[int, List[Tuple[int, Box]]]:
        seq = f"{seq_id:04d}"
        label_path = os.path.join(self.cfg.dataset_path, "label_02", f"{seq}.txt")
        pose_path = os.path.join(self.cfg.dataset_path, "pose", seq, "pose.txt")
        calib_path = os.path.join(self.cfg.dataset_path, "calib", f"{seq}.txt")
        _, velo_to_cam = read_calib(calib_path)
        poses = (
            read_pose(pose_path)
            if os.path.isfile(pose_path)
            else read_oxts_pose(os.path.join(self.cfg.dataset_path, "oxts", seq + ".txt"))
        )
        frame_dict, _ = read_tracking_label(label_path, [self.cfg.tracking_type, "Van"])

        camera_tracks: Dict[int, List[Tuple[int, Box]]] = defaultdict(list)
        for frame, rows in frame_dict.items():
            for row in rows:
                camera_tracks[int(row[-1])].append((frame, row[:7].copy()))

        output: Dict[int, List[Tuple[int, Box]]] = {}
        for track_id, rows in camera_tracks.items():
            rows.sort(key=lambda item: item[0])
            frames = [frame for frame, _ in rows]
            boxes = np.stack([box for _, box in rows]).astype(np.float32)
            boxes[:, 3:6] = cam_to_velo(boxes[:, 3:6], velo_to_cam)
            boxes = convert_bbs_type_numpy(boxes, "Kitti")
            pose_array = np.stack([poses[frame] for frame in frames])
            boxes = register_bbs_numpy_initial(boxes, pose_array)
            output[track_id] = [(frame, boxes[index]) for index, frame in enumerate(frames)]
        return output

    def _match_frame(self, gt_boxes: np.ndarray, det_boxes: np.ndarray) -> Dict[int, int]:
        if len(gt_boxes) == 0 or len(det_boxes) == 0:
            return {}
        iou = iou_3d_aabb(gt_boxes, det_boxes)
        pairs = [
            (float(iou[gt_i, det_i]), gt_i, det_i)
            for gt_i in range(len(gt_boxes))
            for det_i in range(len(det_boxes))
            if iou[gt_i, det_i] >= self.cfg.match_iou_threshold
        ]
        pairs.sort(reverse=True)
        used_gt, used_det, matches = set(), set(), {}
        for _iou, gt_i, det_i in pairs:
            if gt_i in used_gt or det_i in used_det:
                continue
            matches[gt_i] = det_i
            used_gt.add(gt_i)
            used_det.add(det_i)
        return matches

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.det_reader = build_3d_reader(
            SimpleNamespace(
                detector_3d=cfg.detector_3d,
                detections_path=cfg.detections_path,
                tracking_type=cfg.tracking_type,
                det_score_gate=None,
            )
        )
        self.det_2d_reader = build_2d_reader(
            SimpleNamespace(
                detector_2d=cfg.detector_2d,
                det_2d_path=cfg.detections_2d_path,
            )
        )

    def _load_detection_frames(self, seq_id: int, frames: Iterable[int]):
        seq = f"{seq_id:04d}"
        calib_path = f"{self.cfg.dataset_path}/calib/{seq}.txt"
        pose_path = f"{self.cfg.dataset_path}/pose/{seq}/pose.txt"
        p2, velo_to_cam = read_calib(calib_path)
        poses = (
            read_pose(pose_path)
            if os.path.isfile(pose_path)
            else read_oxts_pose(os.path.join(self.cfg.dataset_path, "oxts", seq + ".txt"))
        )
        output = {}
        for frame in frames:
            boxes_standard, scores = self.det_reader.read_frame(seq_id, frame, velo_to_cam)
            detections_2d = self.det_2d_reader.read_frame(seq_id, frame)
            projected = project_3d_to_2d(boxes_standard, velo_to_cam, p2)
            fused = build_fused_detections(
                boxes_standard,
                scores,
                detections_2d,
                velo_to_cam,
                p2,
                iou_threshold=self.cfg.fusion_iou_threshold,
                similarity=self.cfg.fusion_similarity,
            )
            count = len(boxes_standard)
            if count == 0:
                output[frame] = (
                    np.zeros((0, 7), dtype=np.float32),
                    np.zeros((0, 4), dtype=np.float32),
                )
                continue
            world_boxes = convert_bbs_type_numpy(boxes_standard.astype(np.float32), "Kitti")
            pose_array = np.repeat(np.asarray(poses[frame], dtype=np.float32)[None], count, axis=0)
            world_boxes = register_bbs_numpy_initial(world_boxes, pose_array).astype(np.float32)
            features = np.zeros((count, 4), dtype=np.float32)
            for index in range(count):
                detection = fused[index]
                features[index] = (
                    float(scores[index]),
                    float(detection.z_2d),
                    float(detection.score_2d) if detection.z_2d else 0.0,
                    projected_area_log(
                        projected[index],
                        self.cfg.image_width,
                        self.cfg.image_height,
                        self.cfg.area_epsilon,
                    ),
                )
            output[frame] = (world_boxes, features)
        return output

    def _aligned_tracks_with_quality(self, seq_id: int):
        tracks = self._load_gt_tracks(seq_id)
        all_frames = sorted({frame for rows in tracks.values() for frame, _box in rows})
        detections = self._load_detection_frames(seq_id, all_frames)

        frame_gt = defaultdict(list)
        for track_id, rows in tracks.items():
            for local_index, (frame, box) in enumerate(rows):
                frame_gt[frame].append((track_id, local_index, box))
        track_detections = {track_id: [None] * len(rows) for track_id, rows in tracks.items()}
        track_features = {track_id: [None] * len(rows) for track_id, rows in tracks.items()}

        for frame, items in frame_gt.items():
            gt_boxes = np.stack([box for _track, _index, box in items])
            det_boxes, det_features = detections[frame]
            for gt_index, det_index in self._match_frame(gt_boxes, det_boxes).items():
                track_id, local_index, _box = items[gt_index]
                track_detections[track_id][local_index] = det_boxes[det_index].copy()
                track_features[track_id][local_index] = det_features[det_index].copy()

        output = {}
        for track_id, rows in tracks.items():
            frames = [frame for frame, _box in rows]
            gt = np.stack([box for _frame, box in rows]).astype(np.float32)
            mask = np.asarray(
                [item is not None for item in track_detections[track_id]], dtype=np.int32
            )
            observation = np.stack(
                [
                    track_detections[track_id][index]
                    if track_detections[track_id][index] is not None
                    else gt[index]
                    for index in range(len(rows))
                ]
            ).astype(np.float32)
            quality = np.stack(
                [
                    track_features[track_id][index]
                    if track_features[track_id][index] is not None
                    else np.zeros(4, dtype=np.float32)
                    for index in range(len(rows))
                ]
            ).astype(np.float32)
            output[track_id] = (frames, gt, observation, mask, quality)
        return output

    def _append_quality_windows(
        self,
        samples: list,
        metadata: list,
        seq_id: int,
        track_id: int,
        frames: list[int],
        gt: np.ndarray,
        observation: np.ndarray,
        mask: np.ndarray,
        quality: np.ndarray,
        start: int,
        end: int,
    ) -> None:
        length = self.cfg.seq_len
        if end - start < length:
            return
        for window_start in range(start, end - length + 1):
            if int(mask[window_start]) != 1:
                continue
            window_end = window_start + length
            mask_window = mask[window_start:window_end].astype(np.int32).copy()
            samples.append(
                (
                    gt[window_start:window_end].copy(),
                    observation[window_start:window_end].copy(),
                    mask_window,
                    quality[window_start:window_end].copy(),
                )
            )
            metadata.append(
                {
                    "seq": int(seq_id),
                    "track_id": int(track_id),
                    "frame_start": int(frames[window_start]),
                    "frame_end": int(frames[window_end - 1]),
                    "max_gap": max_gap(mask_window),
                    "hit_count": int(mask_window.sum()),
                }
            )

    def build_seq(self, seq_id: int):
        samples, metadata = [], []
        aligned = self._aligned_tracks_with_quality(seq_id)
        for track_id, (frames, gt, observation, mask, quality) in aligned.items():
            for segment_start, segment_end in contiguous_slices(frames):
                segment_mask = mask[segment_start:segment_end]
                for episode_start, episode_end in deployment_episodes(
                    segment_mask, self.cfg.max_miss
                ):
                    self._append_quality_windows(
                        samples,
                        metadata,
                        seq_id,
                        track_id,
                        frames,
                        gt,
                        observation,
                        mask,
                        quality,
                        segment_start + episode_start,
                        segment_start + episode_end,
                    )
        return samples, metadata

    def build_split(self, seqs: Iterable[int]):
        samples, metadata = [], []
        for seq_id in seqs:
            print(f"[KITTI] seq={seq_id:04d}", flush=True)
            sequence_samples, sequence_metadata = self.build_seq(seq_id)
            samples.extend(sequence_samples)
            metadata.extend(sequence_metadata)
        return samples, metadata
