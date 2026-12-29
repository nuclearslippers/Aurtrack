"""Seven-class AURTrack on nuScenes."""

import argparse
from pathlib import Path
import torch
from nuscenes.prepare import SPLITS, build, train
from nuscenes.track import SETTINGS, track


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(required=True)
    prepare = jobs.add_parser("prepare")
    prepare.set_defaults(run=build)
    prepare.add_argument("--train-cameras", type=Path, required=True)
    prepare.add_argument("--val-cameras", type=Path, required=True)
    prepare.add_argument("--output", type=Path, default=Path("cache/nuscenes"))
    training = jobs.add_parser("train")
    training.set_defaults(run=train)
    training.add_argument("--data", type=Path, default=Path("cache/nuscenes"))
    training.add_argument("--classes", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    training.add_argument("--steps", type=int)
    training.add_argument("--output", type=Path, default=Path("weights/nuscenes"))
    tracking = jobs.add_parser("track")
    tracking.set_defaults(run=track)
    for sub in (prepare, tracking):
        sub.add_argument("--root", type=Path, required=True)
        sub.add_argument("--det3", type=Path, required=True)
    tracking.add_argument("--det2", type=Path, required=True)
    tracking.add_argument("--weights", type=Path, default=Path("weights/nuscenes"))
    tracking.add_argument("--scenes", nargs="+")
    tracking.add_argument("--split", choices=["val", "test"], default="val")
    tracking.add_argument("--output", type=Path, default=Path("output/nuscenes.json"))
    args = parser.parse_args()
    if args.run is track and args.split == "val" and args.scenes is None:
        args.scenes = SPLITS["val"]
    args.run(args)


if __name__ == "__main__":
    main()
