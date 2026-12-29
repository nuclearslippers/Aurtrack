"""Record one sequence or scene as a Rerun .rrd, with optional LiDAR context."""

import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import rerun as rr
from scipy.spatial.transform import Rotation


def log_frame(index, rows, points):
    rr.set_time("frame", sequence=index)
    if points is not None:
        rr.log("world/lidar", rr.Points3D(points, colors=[144, 153, 168], radii=0.035))
    if not rows:
        rr.log("world/tracks", rr.Clear(recursive=True))
        return
    names, centers, sizes, orientations = zip(*rows)
    colors = [[64 + i % 192 for i in hashlib.sha256(name.encode()).digest()[:3]] for name in names]
    rr.log(
        "world/tracks",
        rr.Boxes3D(
            centers=centers,
            sizes=sizes,
            quaternions=orientations,
            labels=names,
            colors=colors,
            show_labels=True,
        ),
    )


def kitti(args):
    from kitti.geometry import read_calib, cam_to_velo

    seq = args.tracks.stem
    _, v2c = read_calib(args.root / "calib" / f"{seq}.txt")
    frames = defaultdict(list)
    for line in args.tracks.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        h, w, l, x, y, z, yaw = map(float, fields[10:17])
        center = cam_to_velo(np.array([[x, y, z]]), v2c)[0, :3]
        center[2] += h / 2
        quat = Rotation.from_euler("z", -yaw - np.pi / 2).as_quat()
        frames[int(fields[0])].append((f"{fields[2]} {fields[1]}", center, [l, w, h], quat))
    images = args.root / "image_02" / seq
    for i in range(len(list(images.glob("*.png")))):
        path = args.root / "velodyne" / seq / f"{i:06d}.bin"
        cloud = (
            np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3] if path.is_file() else None
        )
        log_frame(i, frames[i], cloud)


def nuscenes(args):
    from nuscenes.dataset import NuScenesDataset

    dataset = NuScenesDataset(args.root, "v1.0-test" if args.split == "test" else "v1.0-trainval")
    samples = dataset.scene_samples(args.scene)
    results = json.loads(args.tracks.read_text())["results"]
    calibration = dataset.calibration({"LIDAR_TOP"})
    frames = dataset.keyframes({s.token for s in samples}, calibration)
    poses = dataset.ego_poses({v["ego_pose_token"] for v in frames.values()})

    def transform(row):
        return Rotation.from_quat(row["rotation"], scalar_first=True), np.asarray(
            row["translation"]
        )

    for index, s in enumerate(samples):
        frame = frames[s.token, "LIDAR_TOP"]
        sensor, offset = transform(calibration[frame["calibrated_sensor_token"]])
        ego, origin = transform(poses[frame["ego_pose_token"]])
        orientation = ego * sensor
        center = origin + ego.apply(offset)
        points = None
        path = dataset.assets / frame["filename"]
        if path.is_file():
            points = np.fromfile(path, np.float32).reshape(-1, 5)[:, :3]
        rows = []
        for box in results[s.token]:
            w, l, h = box["size"]
            rot = Rotation.from_quat(box["rotation"], scalar_first=True)
            label = box["tracking_id"].split(":", 1)[-1]
            rows.append(
                (
                    label,
                    orientation.inv().apply(box["translation"] - center),
                    [l, w, h],
                    (orientation.inv() * rot).as_quat(),
                )
            )
        log_frame(index, rows, points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("kitti", "nuscenes"))
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scene")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "nuscenes" and not args.scene:
        parser.error("nuScenes requires --scene")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("AURTrack", strict=True)
    rr.save(str(args.output))
    rr.log("world", rr.ViewCoordinates.FLU, static=True)
    (kitti if args.dataset == "kitti" else nuscenes)(args)
    rr.disconnect()


if __name__ == "__main__":
    main()
