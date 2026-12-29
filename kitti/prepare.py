"""Construct 20-frame training samples, with a disjoint development split."""

import numpy as np
import torch
from .track import TRAIN, settings, SETTINGS
from .windows_data import Windows


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    for pair in args.pairs:
        # The public layout uses one directory per detector, shared across pairs.
        spec = SETTINGS[pair]
        path3 = args.det3 / spec["detector_3d"]
        path2 = args.det2 / spec["detector_2d"]
        for folder in [path3, path2]:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
        p, cfg = settings(pair, args.root, path3, path2)
        p.seq_len = 20
        p.max_miss = 18
        p.match_iou_threshold = 0.1
        p.image_width, p.image_height, p.area_epsilon = 1242.0, 375.0, 1e-8
        builder = Windows(p)
        for split, names in [("train", [i for i in TRAIN if i not in (7, 9)]), ("dev", [7, 9])]:
            samples, metadata = builder.build_split(names)
            if not samples:
                raise ValueError(f"No {split} samples for {pair}")
            tensors = tuple(
                torch.as_tensor(np.stack(items), dtype=torch.float32) for items in zip(*samples)
            )
            gt, obs, mask, quality = tensors
            if cfg.score_3d_transform == "sigmoid":
                quality[..., 0].sigmoid_()
            q = torch.tensor(cfg.base_q, dtype=torch.float32).expand(len(gt), -1)
            r = torch.tensor(cfg.base_r, dtype=torch.float32).expand(len(gt), -1)
            torch.save((*tensors, q, r), args.output / f"{pair}_{split}.pt")
            print(pair, split, len(gt))


def train(args):
    from adaptive_qr.train import fit
    from adaptive_qr.config import AdaptiveQRConfig

    def read(pair, split):
        return torch.load(args.data / f"{pair}_{split}.pt", weights_only=True, map_location="cpu")

    groups = [read(pair, "train") for pair in args.pairs]
    dev = {pair: read(pair, "dev") for pair in args.pairs}
    train = tuple(torch.cat(rows) for rows in zip(*groups))
    fit(AdaptiveQRConfig(), train, dev, args.output, args.epochs)
