"""读取 EagerMOT 发布的 Cascade X101 六相机检测。"""

import json
from pathlib import Path
from zipfile import ZipFile


CASCADE_CLASSES = {
    "0": "pedestrian",
    "3": "bicycle",
    "4": "bus",
    "5": "car",
    "7": "motorcycle",
    "8": "trailer",
    "9": "truck",
}


def cascade_member(split: str, scene_token: str) -> str:
    version = "test" if split == "test" else "trainval"
    return f"mmdetection_cascade_x101/{split}/{scene_token}_{version}_cascade_mask_rcnn_x101.json"


def load_cascade_scene(
    archive: ZipFile,
    split: str,
    scene_token: str,
    keyframes: dict[str, dict[str, str]],
) -> dict[str, dict[str, dict[str, list[list[float]]]]]:
    """按 sample 和相机名返回 2 Hz 检测框 [x1, y1, x2, y2, score]。"""
    member = cascade_member(split, scene_token)
    with archive.open(member) as source:
        records = json.load(source)
    return _align_scene(records, keyframes, member)


def load_cascade_scene_json(path: Path, keyframes: dict[str, dict[str, str]]):
    """读取单场景 JSON，返回与 ZIP 入口相同的相机及追踪类别映射。"""
    with path.open(encoding="utf-8") as source:
        records = json.load(source)
    return _align_scene(records, keyframes, path)


def _align_scene(records, keyframes, source):
    if not isinstance(records, dict) or records.keys() != keyframes.keys():
        raise ValueError(f"{source} 的 sample token 与场景关键帧不一致")

    aligned = {}
    for sample_token, cameras in keyframes.items():
        detections = records[sample_token]
        if not isinstance(detections, dict) or detections.keys() != set(cameras.values()):
            raise ValueError(f"{source} 的 {sample_token} 相机检测与关键帧不一致")
        if any(not isinstance(boxes, dict) for boxes in detections.values()):
            raise ValueError(f"{source} 的 {sample_token} 相机检测缺少类别映射")
        aligned[sample_token] = {
            cam: {
                CASCADE_CLASSES[label]: boxes
                for label, boxes in detections[token].items()
                if label in CASCADE_CLASSES
            }
            for cam, token in cameras.items()
        }
    return aligned
