"""Class-specific paired short and long AQR windows."""

from pathlib import Path
import json
import torch
from .track import SETTINGS, read_scene
from .dataset import NuScenesDataset
from .frame import prepare_tracking_frame
from .windows_data import collect_split_cv, pack_group_cv, compute_empirical_cv_priors

SPLITS = json.loads(Path(__file__).with_name("splits.json").read_text())

TRAIN_GATES = {
    name: {**row, "init_score_3d_only": row["training_birth_threshold"]}
    for name, row in SETTINGS.items()
}


def build(args):
    dataset = NuScenesDataset(args.root, "v1.0-trainval")
    if set(SPLITS["train"]) & set(SPLITS["val"]):
        raise ValueError("Overlapping scenes")
    for split, names in SPLITS.items():
        archive = args.train_cameras if split == "train" else args.val_cameras

        def read(scene, keyframes):
            return read_scene(archive, split, dataset, scene, keyframes)

        episodes, _ = collect_split_cv(
            dataset,
            names,
            args.det3 / f"{split}.json",
            read,
            frame_builder=prepare_tracking_frame,
            tracking_gates=TRAIN_GATES,
        )
        for name, gates in TRAIN_GATES.items():
            dest = args.output / name
            dest.mkdir(parents=True, exist_ok=True)
            for length in (gates["short_window"], 15):
                payload, stats = pack_group_cv(episodes[name], length, gates)
                print(split, name, length, stats["windows"])
                torch.save(payload["tensors"], dest / f"{split}_{length}.pt")


def train(args):
    from adaptive_qr.train import fit
    from adaptive_qr.config import AdaptiveQRConfig

    for name in args.classes:
        params = SETTINGS[name]

        def batches(split):
            return {
                length: torch.load(
                    args.data / name / f"{split}_{length}.pt", map_location="cpu", weights_only=True
                )
                for length in (params["short_window"], 15)
            }

        training = batches("train")
        priors = compute_empirical_cv_priors({k: dict(tensors=v) for k, v in training.items()})
        cfg = AdaptiveQRConfig.nuscenes(params)
        cfg.base_q = tuple(priors["base_q"])
        cfg.base_r = tuple(priors["base_r"])
        cfg.velocity_noise = priors["velocity_noise"]
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{name}.json").write_text(json.dumps(priors, indent=2))
        fit(cfg, training, batches("val"), args.output / f"{name}.pt", args.steps)
