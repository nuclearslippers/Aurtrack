"""Scene-level association and nuScenes tracking JSON export."""

import json
import math
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from adaptive_qr.config import AdaptiveQRConfig
from tracker.filter import load_network
from tracker.online import Tracker

from .association import AssignmentWithRejection, _camera_candidates
from .bev import rotated_gdiou_cost
from .cascade import cascade_member, load_cascade_scene, load_cascade_scene_json
from .dataset import NuScenesDataset, load_detections
from .frame import load_geometry, prepare_tracking_frame


class SceneTracker(Tracker):
    def gate(self, scores, cost):
        return scores > self.params.association_score_normal

    def to_world(self, dets, pose):
        world = torch.tensor(np.stack([d.box_3d for d in dets]), dtype=torch.float32)
        world[:, :3] += torch.tensor(pose[:3, 3], dtype=torch.float32)
        self.raw = world.numpy().copy()
        return world

    def cost(self, boxes, dets, previous, dt):
        backward = boxes.numpy().copy()
        backward[:, :2] -= dt * np.asarray([d.velocity_xy for d in dets])
        costs = rotated_gdiou_cost(backward, previous.numpy(), *self.params.bev_cost_weights)
        return boxes.new_tensor(costs)

    def assign(self, cost, dets, boxes):
        labels = [t.label for t in self.tracks]
        threshold = self.params.threshold_3d
        ids, seed, rows, free = AssignmentWithRejection().match(
            cost,
            labels,
            self.seed,
            both_mask=None,
            threshold_both=threshold,
            threshold_only=threshold,
        )
        history = {t.label: (t.last, t.observation) for t in self.tracks}
        for i, label in _camera_candidates(dets, self.raw, rows, history, free, self.params):
            ids[i] = label
        return ids, seed

    def report(self, continuation):
        output = []
        for row, t in enumerate(self.tracks):
            if t.misses > self.params.max_missing_frames:
                t.misses = self.params.max_prediction_num
                continue
            score = min(1.0, max(0.0, float(t.last.score_3d)))
            prediction = self.params.score_decay * t.score
            t.score = prediction if t.misses else 1 - (1 - score) * (1 - prediction)
            if t.misses <= self.params.export_max_misses:
                box = self.filter.boxes()[row].tolist()
                velocity = self.filter.x[row, 2:4, 0].tolist()
                output.append(
                    (
                        t.label,
                        box,
                        velocity,
                        t.score
                        * (1 - self.params.credit_weight + self.params.credit_weight * t.credit),
                    )
                )
        return output


def read_scene(source, split, dataset, scene, keys):
    if source.is_dir():
        path = source / cascade_member(split, dataset.scenes[scene]["token"])
        if not path.is_file():
            path = source / f"{scene}.json"
        return load_cascade_scene_json(path, keys)
    with ZipFile(source) as archive:
        return load_cascade_scene(archive, split, dataset.scenes[scene]["token"], keys)


def track(args):
    version = "v1.0-test" if args.split == "test" else "v1.0-trainval"
    dataset = NuScenesDataset(args.root, version)
    names = args.scenes or sorted(dataset.scenes)
    if args.split == "val":
        from .prepare import SPLITS

        invalid = set(names) - set(SPLITS["val"])
        if invalid:
            raise ValueError(f"Scenes outside validation split: {sorted(invalid)}")
    scenes = {name: dataset.scene_samples(name) for name in names}
    tokens = {s.token for samples in scenes.values() for s in samples}
    geometry = load_geometry(dataset, tokens)
    _, dets = load_detections(args.det3d, tokens)
    results = {s.token: [] for samples in scenes.values() for s in samples}
    categories = args.config["categories"]
    aqr = dict(args.config["aqr"])
    empirical = aqr.pop("priors") == "empirical"
    networks = {}
    for category, row in categories.items():
        prior_file = args.weights / f"{category}.json"
        if prior_file.is_file() and empirical:
            row = json.loads(prior_file.read_text())
        cfg = AdaptiveQRConfig.nuscenes(row, aqr)
        networks[category] = load_network(args.weights / f"{category}.pt", cfg), cfg
    params = {
        name: SimpleNamespace(
            **row, **args.config["tracker"], credit=SimpleNamespace(**args.config["credit"])
        )
        for name, row in categories.items()
    }
    for scene, samples in scenes.items():
        keys = {s.token: geometry[s.token][2] for s in samples}
        cascade = read_scene(args.det2, args.split, dataset, scene, keys)
        trackers = {
            name: SceneTracker(net, cfg, params[name]) for name, (net, cfg) in networks.items()
        }
        previous = None
        for sample in samples:
            token = sample.token
            pose, cameras, _ = geometry[token]
            frame = prepare_tracking_frame(dets[token], pose, cameras, cascade[token], args.config)
            dt = 0.5 if previous is None else (sample.timestamp - previous) * 1e-6
            previous = sample.timestamp
            for name, tracker in trackers.items():
                for label, state, velocity, score in tracker.step(
                    [d for d in frame.get(name, ()) if d.z_3d], pose, dt
                ):
                    x, y, z, length, width, height, yaw = state
                    if min(length, width, height) <= 0:
                        raise ValueError(f"Invalid size in {token}")
                    results[token].append(
                        dict(
                            sample_token=token,
                            translation=[x, y, z],
                            size=[width, length, height],
                            rotation=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
                            velocity=velocity,
                            tracking_id=f"{scene}:{name}:{label}",
                            tracking_name=name,
                            tracking_score=score,
                        )
                    )
            results[token].sort(key=lambda row: -row["tracking_score"])
            del results[token][500:]
        print(scene, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)
    args.output.write_text(json.dumps(dict(meta=meta, results=results), allow_nan=False))
