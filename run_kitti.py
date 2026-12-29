"""Run AURTrack on KITTI Tracking (Car)."""

import argparse
from pathlib import Path
import torch
from kitti.track import SETTINGS, track
from kitti.prepare import build, train


def inputs(sub):
    sub.add_argument("--root", type=Path, required=True, help="KITTI training/ or testing/")
    sub.add_argument("--det3", type=Path, required=True)
    sub.add_argument("--det2", type=Path, required=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(required=True)
    pairs = [name for name in SETTINGS if name != "test"]
    prepare = jobs.add_parser("prepare", help="Match GT and cache 20-frame windows")
    prepare.set_defaults(run=build)
    inputs(prepare)
    prepare.add_argument("--output", type=Path, default=Path("cache/kitti"))
    training = jobs.add_parser("train", help="Fit the shared AQR network")
    training.set_defaults(run=train)
    training.add_argument("--data", type=Path, default=Path("cache/kitti"))
    training.add_argument("--output", type=Path, default=Path("weights/kitti.pt"))
    training.add_argument("--epochs", type=int, default=20)
    for sub in (prepare, training):
        sub.add_argument("--pairs", nargs="+", choices=pairs, default=pairs)
    tracking = jobs.add_parser("track", help="Write KITTI tracking text files")
    tracking.set_defaults(run=track)
    inputs(tracking)
    tracking.add_argument("--weights", type=Path, default=Path("weights/kitti.pt"))
    tracking.add_argument("--pair", choices=SETTINGS, default=next(x for x in pairs if "yolo" in x))
    tracking.add_argument("--sequences", type=int, nargs="+")
    tracking.add_argument("--output", type=Path, default=Path("output/kitti"))
    args = parser.parse_args()
    if (
        args.run is track
        and not args.sequences
        and args.root.name == "testing"
        and args.pair != "test"
    ):
        parser.error("Use --pair test for the KITTI testing split")
    args.run(args)


if __name__ == "__main__":
    main()
