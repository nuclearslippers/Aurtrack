"""Class-specific paired short and long AQR windows."""

import json
from functools import partial
from pathlib import Path

import torch

from .dataset import NuScenesDataset
from .frame import prepare_tracking_frame
from .track import read_scene
from .windows_data import collect_split_cv, compute_empirical_cv_priors, pack_group_cv

SPLITS = json.loads(Path(__file__).with_name("splits.json").read_text())


def build(args):
    gates_by_class = {
        name: {**row, "init_score_3d_only": row["training_birth_threshold"]}
        for name, row in args.config["categories"].items()
    }
    windows = args.config["windows"]
    dataset = NuScenesDataset(args.root, "v1.0-trainval")
    if set(SPLITS["train"]) & set(SPLITS["val"]):
        raise ValueError("Overlapping scenes")
    for split, names in SPLITS.items():
        archive = args.train_cameras if split == "train" else args.val_cameras

        def read(scene, keyframes, archive=archive, split=split):
            return read_scene(archive, split, dataset, scene, keyframes)

        episodes, _ = collect_split_cv(
            dataset,
            names,
            args.det3d / f"{split}.json",
            read,
            frame_builder=partial(prepare_tracking_frame, config=args.config),
            windows=windows,
            tracking_gates=gates_by_class,
        )
        for name, gates in gates_by_class.items():
            dest = args.output / name
            dest.mkdir(parents=True, exist_ok=True)
            for length in (gates["short_window"], windows["long_window"]):
                payload, stats = pack_group_cv(episodes[name], length, gates, windows)
                print(split, name, length, stats["windows"])
                torch.save(payload["tensors"], dest / f"{split}_{length}.pt")


def train(args):
    from adaptive_qr.config import AdaptiveQRConfig
    from adaptive_qr.train import fit

    aqr = dict(args.config["aqr"])
    empirical = aqr.pop("priors") == "empirical"
    windows = args.config["windows"]
    for name in args.classes:
        params = args.config["categories"][name]

        def batches(split, name=name, short=params["short_window"]):
            return {
                length: torch.load(
                    args.data / name / f"{split}_{length}.pt", map_location="cpu", weights_only=True
                )
                for length in (short, windows["long_window"])
            }

        training = batches("train")
        priors = params
        if empirical:
            priors = compute_empirical_cv_priors({k: dict(tensors=v) for k, v in training.items()})
        cfg = AdaptiveQRConfig.nuscenes(priors, aqr)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{name}.json").write_text(
            json.dumps(
                {key: priors[key] for key in ("base_q", "base_r", "velocity_noise")}, indent=2
            )
        )
        fit(
            cfg,
            training,
            batches("val"),
            args.output / f"{name}.pt",
            args.steps,
            args.config["optimizer"],
        )
