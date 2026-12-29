import os
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional

from .geometry import cam_to_velo


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Detection3DReader(ABC):
    @abstractmethod
    def read_frame(self, seq_id: int, frame_id: int, V2C: np.ndarray):
        pass


class VirConv3DReader(Detection3DReader):
    def __init__(self, root_path: str, type_list=("Car",)):
        self.root_path = root_path
        self.type_list = list(type_list)

    def read_frame(self, seq_id: int, frame_id: int, V2C: np.ndarray):
        frame_path = os.path.join(
            self.root_path, str(seq_id).zfill(4), str(frame_id).zfill(6) + ".txt"
        )
        if not os.path.exists(frame_path):
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        objects_list = []
        det_scores = []
        with open(frame_path) as f:
            for line in f:
                infos = line.split()
                if not infos or infos[0] not in self.type_list:
                    continue
                # KITTI label+score: type trunc occ alpha x1 y1 x2 y2 h w l x y z ry score
                objects_list.append(infos[8:15])  # [h,w,l,x,y,z,ry]
                det_scores.append(infos[15])  # score

        if not objects_list:
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        objects = np.array(objects_list, dtype=np.float32)
        objects[:, 3:6] = cam_to_velo(objects[:, 3:6], V2C)[:, :3]  # cam xyz -> velo xyz
        det_scores = np.array(det_scores, dtype=np.float32)
        return objects, det_scores


class EagerMOTPointGNN3DReader(Detection3DReader):
    def __init__(self, root_path: str, type_list=("Car",), score_gate: Optional[float] = None):
        self.root_path = root_path
        self.type_list = list(type_list)
        self.score_gate = score_gate

    def read_frame(self, seq_id: int, frame_id: int, V2C: np.ndarray):
        frame_path = os.path.join(self.root_path, f"{seq_id:04d}", "data", f"{frame_id:06d}.txt")
        if not os.path.exists(frame_path):
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        objects_list = []
        logits = []
        with open(frame_path) as handle:
            for line in handle:
                infos = line.split()
                if not infos or infos[0] not in self.type_list:
                    continue
                if len(infos) < 16:
                    raise ValueError(f"EagerMOT PointGNN 行不足 16 列: {frame_path}")
                objects_list.append(infos[8:15])
                logits.append(infos[15])

        if not objects_list:
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        objects = np.asarray(objects_list, dtype=np.float32)
        raw_logits = np.asarray(logits, dtype=np.float32)
        if not np.isfinite(objects).all() or not np.isfinite(raw_logits).all():
            raise ValueError(f"EagerMOT PointGNN 含 NaN/Inf: {frame_path}")
        if self.score_gate is not None:
            keep = raw_logits >= float(self.score_gate)
            objects = objects[keep]
            raw_logits = raw_logits[keep]
        if objects.shape[0] == 0:
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        objects[:, 3:6] = cam_to_velo(objects[:, 3:6], V2C)[:, :3]
        return objects, _sigmoid(raw_logits).astype(np.float32)


import numpy as np
from abc import ABC, abstractmethod


class BaseDetectionReader(ABC):
    @abstractmethod
    def read_frame(self, seq_id: int, frame_id: int) -> np.ndarray:
        pass


class YOLO2DReader(BaseDetectionReader):
    def __init__(self, root_path: str):
        self.root_path = root_path

    def read_frame(self, seq_id: int, frame_id: int) -> np.ndarray:
        frame_path = os.path.join(
            self.root_path, str(seq_id).zfill(4), str(frame_id).zfill(6) + ".txt"
        )
        if not os.path.exists(frame_path):
            return np.zeros((0, 5), dtype=np.float32)

        rows = []
        with open(frame_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 兼容两种格式：逗号分隔 "x,y,w,h,s" 或空格分隔含 class "x y w h s cls"
                if "," in line:
                    vals = [float(v) for v in line.split(",")]
                else:
                    vals = [float(v) for v in line.split()]
                if len(vals) >= 5:
                    rows.append(vals[:5])

        if not rows:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(rows, dtype=np.float32)


class RRC2DReader(BaseDetectionReader):
    def __init__(self, root_path: str):
        self.root_path = root_path

    def read_frame(self, seq_id: int, frame_id: int) -> np.ndarray:
        frame_path = os.path.join(
            self.root_path, str(seq_id).zfill(4), str(frame_id).zfill(6) + ".txt"
        )
        if not os.path.exists(frame_path):
            return np.zeros((0, 5), dtype=np.float32)

        rows = []
        with open(frame_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vals = [float(v) for v in line.split()]
                if len(vals) >= 5:
                    rows.append(vals[:5])  # 丢弃第 6 列（cls，语义不明）

        if not rows:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(rows, dtype=np.float32)


def build_3d_reader(config):
    if config.detector_3d.startswith("point"):
        return EagerMOTPointGNN3DReader(config.detections_path)
    return VirConv3DReader(config.detections_path)


def build_2d_reader(config):
    return (RRC2DReader if config.detector_2d.startswith("r") else YOLO2DReader)(config.det_2d_path)
