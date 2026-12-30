"""Run AURTrack on KITTI Tracking (Car)."""

import argparse
from pathlib import Path

import torch

from configuration import parse_run
from kitti.prepare import build, train
from kitti.track import track


def inputs(sub):
    sub.add_argument("--root", type=Path, help="KITTI training/ or testing/")
    sub.add_argument("--det3d", "--det3", type=Path)
    sub.add_argument("--det2", type=Path)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="command", required=True)
    prepare = jobs.add_parser("prepare", help="Match GT and cache training windows")
    prepare.set_defaults(run=build)
    inputs(prepare)
    prepare.add_argument("--output", type=Path)
    training = jobs.add_parser("train", help="Fit the shared AQR network")
    training.set_defaults(run=train)
    training.add_argument("--data", type=Path)
    training.add_argument("--output", type=Path)
    training.add_argument("--epochs", type=int)
    for sub in (prepare, training):
        sub.add_argument("--pairs", nargs="+")
    tracking = jobs.add_parser("track", help="Write KITTI tracking text files")
    tracking.set_defaults(run=track)
    inputs(tracking)
    tracking.add_argument("--weights", type=Path)
    tracking.add_argument("--pair")
    tracking.add_argument("--split", choices=("val", "test"))
    tracking.add_argument("--sequences", type=int, nargs="+")
    tracking.add_argument("--output", type=Path)
    for command in (prepare, training, tracking):
        command.add_argument("--cfg", type=Path, help="Dataset YAML file")
    args = parse_run(parser, "kitti")
    pairs = args.config["pairs"]
    if args.run is track:
        if (args.split == "test") != (args.pair == "test"):
            parser.error("KITTI testing requires the test pair and split together")
        if args.pair not in pairs:
            parser.error(f"Unknown detector pair: {args.pair}")
    else:
        if any(pair not in pairs or pair == "test" for pair in args.pairs):
            parser.error(f"Invalid training pairs: {args.pairs}")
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
