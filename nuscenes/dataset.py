"""按 scene 和 sample token 读取 nuScenes 元数据、关键帧和离线检测。"""

import math
from dataclasses import dataclass
from pathlib import Path

from .json_stream import JsonStream


CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
TRACKING_CLASSES = frozenset(
    {
        "bicycle",
        "bus",
        "car",
        "motorcycle",
        "pedestrian",
        "trailer",
        "truck",
    }
)
# 与官方 tracking devkit 的类别口径一致。
GT_CLASSES = {
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}
DETECTORS = ("centerpoint", "mapillary", "megvii", "pointpillars")


@dataclass(frozen=True)
class Sample:
    token: str
    timestamp: int  # 微秒


@dataclass(frozen=True)
class Detection:
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # width, length, height
    rotation: tuple[float, float, float, float]  # w, x, y, z
    velocity: tuple[float, float]
    name: str
    score: float

    @classmethod
    def from_record(cls, row: dict) -> "Detection":
        def vector(field: str, length: int) -> tuple:
            values = tuple(row[field])
            if len(values) != length or not all(math.isfinite(value) for value in values):
                raise ValueError(f"检测字段 {field} 无效: {values}")
            return values

        center = vector("translation", 3)
        size = vector("size", 3)
        rotation = vector("rotation", 4)
        norm = math.hypot(*rotation)
        score = float(row["detection_score"])
        if min(size) <= 0 or norm == 0 or not 0 <= score <= 1:
            raise ValueError(f"无效的检测尺寸、四元数或分数: {row}")

        # 部分检测器用非有限值表示未知速度，按静止作短时预测。
        velocity = row.get("velocity")
        if (
            not velocity
            or len(velocity) != 2
            or not all(value is not None and math.isfinite(value) for value in velocity)
        ):
            velocity = (0.0, 0.0)
        return cls(
            center,
            size,
            tuple(value / norm for value in rotation),
            tuple(velocity),
            row["detection_name"],
            score,
        )


class NuScenesDataset:
    def __init__(self, root: Path, version: str):
        self.root = root
        nested_metadata = root / "metadata" / version
        self.metadata = nested_metadata if nested_metadata.is_dir() else root / version
        self.assets = root / "key_frames" if (root / "key_frames" / "samples").is_dir() else root
        self.scenes = {row["name"]: row for row in self._table("scene")}
        self.samples = {row["token"]: row for row in self._table("sample")}

    def _table(self, name: str):
        with (self.metadata / f"{name}.json").open(encoding="utf-8") as source:
            yield from JsonStream(source).array()

    def scene_samples(self, name: str) -> list[Sample]:
        if name not in self.scenes:
            raise ValueError(f"{self.metadata.name} 中没有场景 {name}")
        scene = self.scenes[name]
        token = scene["first_sample_token"]
        samples = []
        for _ in range(scene["nbr_samples"]):
            row = self.samples[token]
            if row["scene_token"] != scene["token"] or (
                samples and row["timestamp"] <= samples[-1].timestamp
            ):
                raise ValueError(f"{name} 的 sample 链无效: {token}")
            samples.append(Sample(token, row["timestamp"]))
            token = row["next"]
        if not samples or token or samples[-1].token != scene["last_sample_token"]:
            raise ValueError(f"{name} 的 sample 链与 scene 表不一致")
        return samples

    def calibration(self, channels: set[str]) -> dict[str, dict]:
        sensors = {row["token"]: row["channel"] for row in self._table("sensor")}
        return {
            row["token"]: {**row, "channel": sensors[row["sensor_token"]]}
            for row in self._table("calibrated_sensor")
            if sensors[row["sensor_token"]] in channels
        }

    def keyframes(
        self, tokens: set[str], calibration: dict[str, dict]
    ) -> dict[tuple[str, str], dict]:
        frames = {}
        channels = {row["channel"] for row in calibration.values()}
        if not tokens or not channels:
            return frames
        expected = len(tokens) * len(channels)
        for row in self._table("sample_data"):
            if not row["is_key_frame"] or row["sample_token"] not in tokens:
                continue
            sensor = calibration.get(row["calibrated_sensor_token"])
            if sensor is not None:
                frames[row["sample_token"], sensor["channel"]] = row
                if len(frames) == expected:
                    break
        return frames

    def ego_poses(self, tokens: set[str]) -> dict[str, dict]:
        poses = {}
        if tokens:
            for row in self._table("ego_pose"):
                if row["token"] in tokens:
                    poses[row["token"]] = row
                    if len(poses) == len(tokens):
                        break
        return poses

    def asset_path(self, frame: dict) -> Path:
        return self.assets / frame["filename"]

    def tracking_annotations(self, tokens: set[str]) -> dict[str, list[dict]]:
        """读取指定 sample 的跟踪类标注，保留世界系框和实例 ID。"""
        categories = {row["token"]: GT_CLASSES.get(row["name"]) for row in self._table("category")}
        instances = {
            row["token"]: categories[row["category_token"]] for row in self._table("instance")
        }
        by_sample = {token: [] for token in tokens}
        for row in self._table("sample_annotation"):
            token = row["sample_token"]
            if token in by_sample and (name := instances[row["instance_token"]]) is not None:
                by_sample[token].append(
                    {
                        **row,
                        "tracking_name": name,
                        "tracking_id": row["instance_token"],
                    }
                )
        return by_sample


def load_detections(
    path: Path,
    tokens: set[str] | None,
    *,
    min_score: float = 0.0,
) -> tuple[dict, dict[str, list[Detection]]]:
    """读取 nuScenes detection JSON，空检测与缺失 sample token 分开处理。"""
    remaining = None if tokens is None else set(tokens)
    detections = {}
    meta = None
    with path.open(encoding="utf-8") as source:
        stream = JsonStream(source)
        for key in stream.object_keys():
            if key == "results":
                for token in stream.object_keys():
                    rows = stream.value()
                    if remaining is None or token in remaining:
                        if not isinstance(rows, list) or any(
                            row["sample_token"] != token for row in rows
                        ):
                            raise ValueError(f"{path}: sample {token} 的检测条目无效")
                        detections[token] = [
                            Detection.from_record(row)
                            for row in rows
                            if row["detection_name"] in TRACKING_CLASSES
                            and (min_score == 0.0 or float(row["detection_score"]) >= min_score)
                        ]
                        if remaining is not None:
                            remaining.remove(token)
                            if not remaining and meta is not None:
                                return meta, detections
            elif key == "meta":
                meta = stream.value()
                if not isinstance(meta, dict):
                    raise ValueError(f"{path}: 检测来源 meta 必须为对象")
            else:
                stream.value()

    if meta is None:
        raise ValueError(f"{path}: 缺少检测来源 meta 对象")
    if remaining:
        missing = sorted(remaining)[0]
        raise ValueError(
            f"{path}: 缺少 {len(remaining)} 个 sample token（如 {missing}），请检查场景和 split"
        )
    return meta, detections
