"""Batched online AQR filtering. Share F, H and the four Q bases with training."""

import math

import torch

from adaptive_qr.model import (
    OBSERVATION_INDICES,
    OBSERVATION_INDICES_CV,
    AdaptiveQRNet,
    SplitCACVRollout,
    SplitCVCVRollout,
    wrap_angle,
)

from .yaw import normalize_yaw_mod_pi, resize_around_nearest_corner


def load_network(path, cfg):
    net = AdaptiveQRNet(cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Detector priors and innovation normalization come from the selected configuration.
    state.update(q0=net.q0, r0=net.r0, innovation_scale=net.innovation_scale)
    net.load_state_dict(state)
    return net.eval()


class Filter:
    def __init__(self, net, cfg, params):
        self.net = net
        self.params = params
        self.cv = cfg.dt == 0.5
        self.motion = (SplitCVCVRollout if self.cv else SplitCACVRollout)(cfg)
        self.obs = list(OBSERVATION_INDICES_CV if self.cv else OBSERVATION_INDICES)
        self.yaw = self.obs[-1]
        self.x = torch.empty(0, len(self.motion.I), 1)
        self.P = torch.empty(0, len(self.motion.I), len(self.motion.I))
        self.hidden = net.initial_hidden(0)
        self.event = net.initial_event(0)
        self.floor = cfg.covariance_floor
        self.velocity_noise = cfg.velocity_noise

    def keep(self, rows):
        self.x = self.x[rows]
        self.P = self.P[rows]
        self.hidden = self.hidden[rows]
        self.event = self.event[rows]

    def start(self, boxes, dets):
        count = len(boxes)
        x = boxes.new_zeros(count, len(self.motion.I), 1)
        x[:, self.obs, 0] = boxes
        x[:, self.yaw, 0] = wrap_angle(x[:, self.yaw, 0])
        if self.cv:
            x[:, 2:4, 0] = x.new_tensor([d.velocity_xy for d in dets])
        self.x = torch.cat([self.x, x])
        self.P = torch.cat(
            [self.P, self.motion.init_covariance * self.motion.I.expand(count, -1, -1)]
        )
        self.event = torch.cat([self.event, self.net.initial_event(count)])
        self.hidden = torch.cat([self.hidden, self.net.initial_hidden(count)])

    def boxes(self):
        return self.x[:, self.obs, 0]

    def predict(self):
        q, self.hidden, _ = self.net.q_step(self.event, self.hidden)
        F = self.motion.F
        noise = torch.einsum("bg,gij->bij", q, self.motion.q_bases) + self.floor * self.motion.I
        self.x = F @ self.x
        self.x[:, self.yaw, 0] = wrap_angle(self.x[:, self.yaw, 0])
        self.P = F @ self.P @ F.T + noise
        self.P = (self.P + self.P.mT) * 0.5
        self.event.zero_()

    def correct(self, rows, H, noise, z):
        state, P = self.x[rows], self.P[rows]
        innovation = z.unsqueeze(-1) - H @ state
        if len(H) == 7:
            innovation[:, 6, 0] = wrap_angle(innovation[:, 6, 0])
        cross = P @ H.T
        gain = torch.linalg.solve(H @ cross + noise, cross.mT).mT
        state = state + gain @ innovation
        state[:, self.yaw, 0] = wrap_angle(state[:, self.yaw, 0])
        residual = self.motion.I - gain @ H
        posterior = residual @ P @ residual.mT + gain @ noise @ gain.mT
        posterior = (posterior + posterior.mT) * 0.5
        self.P[rows] = posterior + torch.diag_embed(
            (self.floor - posterior.diagonal(dim1=1, dim2=2)).clamp_min(0)
        )
        self.x[rows] = state

    def update(self, rows, z, dets, origin):
        """SYU drops only the yaw observation when all three gates agree."""
        features = z.new_tensor(
            [
                [d.score_3d, float(d.z_2d), d.score_2d if d.z_2d else 0.0, d.projected_area_log]
                for d in dets
            ]
        )
        r, _ = self.net.r_step(features)
        R = self.motion._r_matrix(r)
        prior = self.boxes()[rows]
        z = z.clone()
        z[:, 6] = normalize_yaw_mod_pi(z[:, 6], prior[:, 6])
        delta = wrap_angle(z[:, 6] - prior[:, 6])
        p = self.P[rows, self.yaw, self.yaw]
        variance = R[:, 6, 6] if not self.cv else self.net.r0[3]
        reject = (
            (delta.abs() > math.radians(self.params.yaw_threshold_deg))
            & (delta.square() / (p + variance) > self.params.detection_repair_nis_threshold)
            & (p / variance <= self.params.detection_repair_p_threshold)
        )
        z[reject, 6] = prior[reject, 6]
        swap = reject & ((z[:, 3] >= z[:, 4]) != (prior[:, 3] >= prior[:, 4]))
        for i in swap.nonzero().flatten():
            z[i], _ = resize_around_nearest_corner(z[i], z[i, [4, 3, 5]], origin)
        self.event[rows, 0] = 1
        self.event[rows, 1:8] = z - prior
        self.event[rows, 7] = wrap_angle(self.event[rows, 7])
        for mask, width in ((reject, 6), (~reject, 7)):
            if mask.any():
                self.correct(
                    rows[mask], self.motion.H[:width], R[mask, :width, :width], z[mask, :width]
                )
        if self.cv:
            velocity = z.new_tensor([d.velocity_xy for d in dets])
            self.correct(rows, self.motion.H_vel, self.velocity_noise * self.motion.I2, velocity)
