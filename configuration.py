"""Shared YAML input for AURTrack runners and visualization."""

from pathlib import Path

import yaml


def load_config(parser, dataset, path):
    filename = "kitti_virconv_yolo12.yaml" if dataset == "kitti" else "nuscenes.yaml"
    path = path or Path(__file__).parent / "configs" / filename
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not isinstance(cfg, dict):
        parser.error(f"Expected a YAML mapping in {path}")
    for key in (
        "val",
        "test",
        "prepare",
        "train",
        "tracker",
        "optimizer",
        "windows",
        "credit",
        "aqr",
    ):
        if not isinstance(cfg.get(key), dict):
            parser.error(f"Missing or invalid section '{key}' in {path}")
    for section in ("val", "test", "prepare"):
        paths = cfg[section]
        if "det3" in paths:
            paths.setdefault("det3d", paths.pop("det3"))
    groups = "pairs" if dataset == "kitti" else "categories"
    if not isinstance(cfg.get(groups), dict) or not cfg[groups]:
        parser.error(f"Missing {groups} in {path}")
    if dataset == "nuscenes" and cfg["aqr"].get("priors") not in ("empirical", "yaml"):
        parser.error("aqr.priors must be empirical or yaml")
    size = cfg["optimizer"].get("batch_size")
    if type(size) is not int or size < 1:
        parser.error("optimizer.batch_size must be positive")
    if cfg["aqr"].get("gap_scale", 0) <= 0:
        parser.error("aqr.gap_scale must be positive")
    if dataset == "nuscenes":
        win = cfg["windows"]
        if win["stride"] < 1 or any(
            not win["min_length"] <= row["short_window"] < win["long_window"]
            for row in cfg["categories"].values()
        ):
            parser.error("Use positive stride and min_length <= short_window < long_window")
    return cfg


def parse_run(parser, dataset):
    args = parser.parse_args()
    cfg = load_config(parser, dataset, args.cfg)
    args.config = cfg
    if args.command == "track":
        if dataset == "kitti" and args.pair == "test":
            if args.split == "val":
                parser.error("--pair test conflicts with --split val")
            args.split = "test"
        args.split = args.split or "val"
        defaults = dict(cfg[args.split], weights=cfg.get("weights"))
    elif args.command == "prepare":
        defaults = dict(cfg["prepare"], output=cfg.get("cache"))
    else:
        defaults = dict(cfg["train"], data=cfg.get("cache"))
        if dataset == "kitti":
            defaults["pairs"] = cfg["prepare"].get("pairs")

    # Explicit command-line arguments take precedence over the selected defaults.
    for key, value in vars(args).items():
        if key == "cfg" or value is not None:
            continue
        default = defaults.get(key)
        if default is None:
            if key not in ("scenes", "sequences", "steps"):
                parser.error(f"Provide --{key.replace('_', '-')} or set {key} in the YAML file")
        elif key in ("pairs", "classes", "scenes", "sequences"):
            if not isinstance(default, list) or not default:
                parser.error(f"Expected a non-empty list for {key}")
            if key == "sequences" and any(type(x) is not int for x in default):
                parser.error("KITTI sequences must be integers")
            setattr(args, key, default)
        elif key in ("epochs", "steps"):
            if type(default) is not int or default < 1:
                parser.error(f"Expected a positive integer for {key}")
            setattr(args, key, default)
        elif key == "pair":
            args.pair = default
        else:
            if not isinstance(default, str) or not default.strip():
                parser.error(f"Expected a path for {key}")
            setattr(args, key, Path(default))
    return args
