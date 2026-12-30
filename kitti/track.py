from types import SimpleNamespace

import numpy as np

from adaptive_qr.config import AdaptiveQRConfig
from tracker.filter import load_network
from tracker.fusion import build_fused_detections, match_2d_continuation, state_to_kitti
from tracker.geometry import convert_bbs_type_initial, register_bbs_initial
from tracker.online import Tracker
from tracker.similarity import ciou_3d, giou_3d

from .association import KittiAssociation
from .dataset import KittiTrackingDataset
from .readers import build_2d_reader, build_3d_reader

TRAIN = (0, 2, 3, 4, 5, 7, 9, 11, 17, 20)
VAL = (1, 6, 8, 10, 12, 13, 14, 15, 16, 18, 19)


def settings(config, pair, root, det3d, det2):
    params = SimpleNamespace(
        **config["pairs"][pair],
        **config["tracker"],
        credit=SimpleNamespace(**config["credit"]),
        dataset_path=str(root),
        detections_path=str(det3d),
        det_2d_path=str(det2),
        tracking_type="Car",
    )
    params.detections_2d_path = params.det_2d_path
    cfg = AdaptiveQRConfig(
        **config["aqr"],
        base_q=tuple(params.base_q),
        base_r=tuple(params.base_r),
        score_3d_transform="identity" if params.detector_3d.startswith("point") else "sigmoid",
    )
    return params, cfg


class KittiTracker(Tracker):
    def to_world(self, dets, pose):
        boxes = convert_bbs_type_initial(np.stack([d.box_3d for d in dets]), "Kitti")
        return register_bbs_initial(boxes, pose)

    def cost(self, boxes, dets, previous, dt):
        predicted = self.filter.boxes()
        if self.params.cost_function == "giou_3d":
            return 1 - giou_3d(boxes, predicted)
        return 1 - ciou_3d(boxes, predicted)[0]

    def gate(self, scores, cost):
        return (scores > self.params.association_score_normal) | (
            (scores > self.params.association_score_ok)
            & (cost.min(1).values < self.params.tight_cost_thresh)
        )

    def assign(self, cost, dets, boxes):
        labels, seed, _, _ = KittiAssociation().match(
            cost,
            [t.label for t in self.tracks],
            self.seed,
            np.array([d.z_both for d in dets]),
            self.params.threshold_3d_both,
            self.params.threshold_3d_only,
        )
        return labels, seed

    def continue_2d(self, available, pose):
        states = list(enumerate(self.filter.boxes()))
        return match_2d_continuation(
            states, available, self.inverse, self.v2c, self.p2, self.params.continuation_iou
        )

    def report(self, continuation):
        output = []
        for row, (t, box) in enumerate(zip(self.tracks, self.filter.boxes())):
            if t.misses:
                if row not in continuation:
                    continue
                threshold = self.params.traj_credit_theta_2d
            else:
                threshold = (
                    self.params.theta_both if t.last.z_both else self.params.traj_credit_theta_3d
                )
            if t.credit >= threshold:
                output.append((t.label, box, t.credit))
        return output


def track(args):
    for path in (args.root, args.det3d, args.det2):
        if not path.is_dir():
            raise FileNotFoundError(path)
    p, cfg = settings(args.config, args.pair, args.root, args.det3d, args.det2)
    net = load_network(args.weights, cfg)
    seqs = args.sequences or (range(29) if args.pair == "test" else VAL)
    args.output.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        dataset = KittiTrackingDataset(
            p.dataset_path, seq, det_3d_reader=build_3d_reader(p), det_2d_reader=build_2d_reader(p)
        )
        tracker = KittiTracker(net, cfg, p)
        with (args.output / f"{seq:04d}.txt").open("w") as stream:
            for i in range(len(dataset)):
                p2, v2c, _, _, objects, scores, pose = dataset[i]
                frame = build_fused_detections(
                    objects,
                    scores,
                    dataset.read_det_2d(i),
                    v2c,
                    p2,
                    p.fusion_iou_threshold,
                    similarity=p.fusion_similarity,
                )
                tracker.inverse = np.linalg.inv(pose)
                tracker.v2c, tracker.p2 = v2c, p2
                for label, state, score in tracker.step(frame, pose, 0.1):
                    bbox, box = state_to_kitti(state, tracker.inverse, v2c, p2)
                    values = [*bbox, box[5], box[4], box[3], *box[:3], box[6], score]
                    print(i, label, "Car -1 -1 -10", *(f"{x:.4f}" for x in values), file=stream)
        print(f"{seq:04d}: {len(dataset)} frames", flush=True)
