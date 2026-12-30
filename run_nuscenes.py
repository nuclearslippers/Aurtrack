"""Seven-class AURTrack on nuScenes."""

import argparse
from pathlib import Path

import torch

from configuration import parse_run
from nuscenes.prepare import SPLITS, build, train
from nuscenes.track import track


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="command", required=True)
    prepare = jobs.add_parser("prepare")
    prepare.set_defaults(run=build)
    prepare.add_argument("--train-cameras", type=Path)
    prepare.add_argument("--val-cameras", type=Path)
    prepare.add_argument("--output", type=Path)
    training = jobs.add_parser("train")
    training.set_defaults(run=train)
    training.add_argument("--data", type=Path)
    training.add_argument("--classes", nargs="+")
    training.add_argument("--steps", type=int)
    training.add_argument("--output", type=Path)
    tracking = jobs.add_parser("track")
    tracking.set_defaults(run=track)
    for sub in (prepare, tracking):
        sub.add_argument("--root", type=Path)
        sub.add_argument("--det3d", "--det3", type=Path)
    tracking.add_argument("--det2", type=Path)
    tracking.add_argument("--weights", type=Path)
    tracking.add_argument("--scenes", nargs="+")
    tracking.add_argument("--split", choices=["val", "test"])
    tracking.add_argument("--output", type=Path)
    for command in (prepare, training, tracking):
        command.add_argument("--cfg", type=Path, help="Dataset YAML file")
    args = parse_run(parser, "nuscenes")
    if args.run is train:
        categories = args.config["categories"]
        if set(args.classes) - set(categories):
            parser.error(f"Unknown categories: {set(args.classes) - set(categories)}")
    if args.run is track and args.split == "val" and args.scenes is None:
        args.scenes = SPLITS["val"]
    args.run(args)


if __name__ == "__main__":
    main()
