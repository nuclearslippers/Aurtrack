"""Online lifecycle shared by KITTI and nuScenes. Rows follow the live track order."""

import math
from dataclasses import dataclass

import torch

from .filter import Filter


@dataclass
class Track:
    label: int
    credit: float
    age: int = 0
    hits: int = 0
    misses: int = 0
    gap: int = 0
    streak: int = 0
    recovery: bool = True
    score: float = 0.0
    last: object = None
    observation: object = None

    def observe(self, det, continued, credit):
        self.age += 1
        if det is not None:
            self.hits += 1
            self.misses = 0
            self.last = det
            delta = credit.paired if det.z_both else credit.only_3d
        else:
            self.misses += 1
            delta = (
                credit.only_2d
                if continued
                else -(credit.miss_base + credit.miss_growth * (self.gap + 1))
            )
        self.gap = 0 if det or continued else self.gap + 1
        self.credit = min(1.0, max(0.0, credit.decay * self.credit + delta))
        if self.recovery is not None and self.gap >= credit.recovery_after:
            self.recovery = True
        if self.recovery:
            self.streak = self.streak + 1 if det else 0
            if self.streak >= credit.recovery_hits:
                self.credit = max(credit.stable, self.credit)
                self.recovery = False


class Tracker:
    def __init__(self, net, cfg, params):
        self.params = params
        self.filter = Filter(net, cfg, params)
        self.tracks = []
        self.seed = 0

    @torch.inference_mode()
    def step(self, frame, pose, dt):
        """Predict, associate, update matched rows, and append births after existing tracks."""

        f = self.filter
        p = self.params
        keep = [
            i
            for i, t in enumerate(self.tracks)
            if t.misses < p.max_prediction_num
            and (t.hits > 1 or t.age < p.max_prediction_num_for_new_object)
        ]
        if len(keep) != len(self.tracks):
            f.keep(keep)
            self.tracks = [self.tracks[i] for i in keep]
        previous = f.boxes()
        if self.tracks:
            f.predict()
        dets = [d for d in frame if d.z_3d]
        continuation = set()
        matched = {}
        born = []
        if dets:
            boxes = self.to_world(dets, pose)
            scores = torch.tensor([d.score_3d for d in dets], dtype=torch.float32)
            if self.tracks:
                cost = self.cost(boxes, dets, previous, dt)
                valid = self.gate(scores, cost)
                cost = cost[valid]
            else:
                valid = scores > p.association_score_normal
                cost = None
            boxes, scores = boxes[valid], scores[valid]
            dets = [d for d, k in zip(dets, valid) if k]
            if len(dets) and self.tracks:
                labels, self.seed = self.assign(cost, dets, boxes)
            else:
                labels = list(range(self.seed, self.seed + len(dets)))
                self.seed += len(dets)
            existing = {t.label: i for i, t in enumerate(self.tracks)}
            for i, (label, d) in enumerate(zip(labels, dets)):
                if label in existing:
                    if scores[i] > p.update_score:
                        matched[existing[label]] = i
                elif scores[i] > (p.init_score_both if d.z_both else p.init_score_3d_only):
                    born.append((label, i))
        available = [d for d in frame if not d.z_3d]
        if available and self.tracks:
            continuation = self.continue_2d(available, pose)
        if matched:
            f.update(
                torch.tensor(list(matched)),
                boxes[list(matched.values())],
                [dets[i] for i in matched.values()],
                torch.as_tensor(pose[:3, 3], dtype=torch.float32),
            )
        for row, t in enumerate(self.tracks):
            t.observe(dets[matched[row]] if row in matched else None, row in continuation, p.credit)
            if row in matched:
                t.observation = boxes[matched[row]].numpy()
            if t.misses:
                f.event[row, 8] = math.log1p(t.misses)
        if born:
            f.start(boxes[[i for _, i in born]], [dets[i] for _, i in born])
            for label, i in born:
                t = Track(label, credit=p.credit.initial, recovery=None if f.cv else True)
                t.observe(dets[i], False, p.credit)
                t.observation = boxes[i].numpy()
                self.tracks.append(t)
        return self.report(continuation)
