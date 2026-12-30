"""自适应 Q/R 网络与可微 split_ca_cv Kalman rollout。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import AdaptiveQRConfig

OBSERVATION_INDICES = (0, 1, 6, 8, 9, 10, 11)
STATE_DIM = 13
OBSERVATION_INDICES_CV = (0, 1, 4, 6, 7, 8, 9)
STATE_DIM_CV = 11
OBS_DIM = 7


def wrap_angle(value: torch.Tensor) -> torch.Tensor:
    """将角度 wrap 到 [-pi, pi)，与 motion KF 创新一致。"""
    return torch.remainder(value + math.pi, 2.0 * math.pi) - math.pi


def mod_pi_residual(target: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    """车辆矩形朝向按 pi 周期计算最短残差。"""
    return torch.remainder(target - estimate + math.pi / 2, math.pi) - math.pi / 2


def projected_area_log(
    box_2d, width: float = 1242.0, height: float = 375.0, epsilon: float = 1.0e-8
) -> float:
    """把 3D 投影框面积变为稳定、可复现的 log 归一化特征。"""
    import numpy as np

    box = np.asarray(box_2d, dtype=np.float64).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all():
        return float(math.log(epsilon))
    area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    ratio = min(1.0, area / max(float(width * height), epsilon))
    return float(math.log(ratio + epsilon))


class AdaptiveQRNet(nn.Module):
    """Q-GRU + R-MLP；零输出头严格返回训练基座 Q0/R0。"""

    def __init__(self, cfg: AdaptiveQRConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or AdaptiveQRConfig()
        self.q_hidden_dim = int(cfg.q_hidden_dim)
        self.alpha_q, self.alpha_r = cfg.alpha_q, cfg.alpha_r
        self.gap_scale = math.log1p(cfg.gap_scale)
        self.scale_mode = str(getattr(cfg, "scale_mode", "additive")).lower()
        self.log_scale_max = float(getattr(cfg, "log_scale_max", math.log(10.0)))
        self.score_3d_transform = str(cfg.score_3d_transform).lower()
        if not all(0 < a < 1 for a in (self.alpha_q, self.alpha_r)):
            raise ValueError("alpha_q and alpha_r must lie in (0, 1)")
        if len(cfg.innovation_scale) != 7 or min(cfg.innovation_scale) <= 0:
            raise ValueError("innovation_scale needs seven positive values")
        if self.scale_mode not in ("additive", "log"):
            raise ValueError("scale_mode 必须是 additive 或 log")
        if self.log_scale_max <= 0.0 or not math.isfinite(self.log_scale_max):
            raise ValueError("log_scale_max 必须为有限正数")
        if self.score_3d_transform not in ("identity", "sigmoid"):
            raise ValueError("score_3d_transform 必须是 identity 或 sigmoid")

        self.q_encoder = nn.Sequential(
            nn.Linear(cfg.q_input_dim, cfg.mlp_hidden_dim),
            nn.SiLU(),
        )
        self.q_gru = nn.GRUCell(cfg.mlp_hidden_dim, cfg.q_hidden_dim)
        self.q_decoder = nn.Sequential(
            nn.Linear(cfg.q_hidden_dim, cfg.mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.mlp_hidden_dim, 4),
        )
        self.r_network = nn.Sequential(
            nn.Linear(cfg.r_input_dim, cfg.mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.mlp_hidden_dim, cfg.mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.mlp_hidden_dim, 4),
        )

        self.register_buffer("q0", torch.tensor(cfg.base_q, dtype=torch.float32))
        self.register_buffer("r0", torch.tensor(cfg.base_r, dtype=torch.float32))
        self.register_buffer(
            "innovation_scale",
            torch.tensor(
                cfg.innovation_scale,
                dtype=torch.float32,
            ),
        )
        self._zero_output_heads()

    def _zero_output_heads(self) -> None:
        for head in (self.q_decoder[-1], self.r_network[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def initial_hidden(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        reference = self.q0
        return torch.zeros(
            batch_size,
            self.q_hidden_dim,
            device=device or reference.device,
            dtype=dtype or reference.dtype,
        )

    def initial_event(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        """新轨视为刚命中：hit=1、innovation=0、gap=0。"""
        reference = self.q0
        event = torch.zeros(
            batch_size, 9, device=device or reference.device, dtype=dtype or reference.dtype
        )
        event[:, 0] = 1.0
        return event

    def _normalize_q_event(self, event: torch.Tensor) -> torch.Tensor:
        if event.ndim != 2 or event.shape[1] != 9:
            raise ValueError("Q event 必须是 shape=(B,9)")
        output = event.clone()
        output[:, 1:8] = output[:, 1:8] / self.innovation_scale
        output[:, 8] = output[:, 8] / self.gap_scale
        return output

    def _normalize_r_features(self, features: torch.Tensor) -> torch.Tensor:
        """归一化观测质量，保留 3D score 与 3D 投影面积。"""
        if features.ndim != 2 or features.shape[1] != 4:
            raise ValueError("R features 必须是 shape=(B,4)")
        output = features.clone()
        if self.score_3d_transform == "sigmoid":
            output[:, 0] = torch.sigmoid(output[:, 0])
        output[:, 0:3] = output[:, 0:3].clamp(0.0, 1.0)
        output[:, 3] = output[:, 3].clamp(-12.0, 0.0) / 6.0
        return output

    def _strengths(
        self, base: torch.Tensor, raw_delta: torch.Tensor, alpha: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bounded = torch.tanh(raw_delta)
        if self.scale_mode == "log":
            strengths = base * torch.exp(self.log_scale_max * bounded)
        else:
            strengths = base + alpha * base * bounded
        return strengths, bounded

    def q_step(
        self, event: torch.Tensor, hidden: torch.Tensor, *, base_q: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.q_encoder(self._normalize_q_event(event))
        hidden_next = self.q_gru(encoded, hidden)
        strengths, bounded = self._strengths(
            self.q0 if base_q is None else base_q, self.q_decoder(hidden_next), self.alpha_q
        )
        return strengths, hidden_next, bounded

    def r_step(
        self, features: torch.Tensor, *, base_r: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        strengths, bounded = self._strengths(
            self.r0 if base_r is None else base_r,
            self.r_network(self._normalize_r_features(features)),
            self.alpha_r,
        )
        return strengths, bounded


@dataclass
class RolloutResult:
    target: torch.Tensor
    prior: torch.Tensor
    posterior: torch.Tensor
    q_strengths: torch.Tensor | None = None
    r_strengths: torch.Tensor | None = None
    q_deltas: torch.Tensor | None = None
    r_deltas: torch.Tensor | None = None


class SplitCACVRollout(nn.Module):
    """与 KalmanFilterMotion(split_ca_cv) 同构的可微 batch rollout。"""

    def __init__(self, cfg: AdaptiveQRConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or AdaptiveQRConfig()
        self.dt = float(cfg.dt)
        self.covariance_floor = float(cfg.covariance_floor)
        self.init_covariance = float(cfg.init_covariance)
        self.register_buffer("F", self._build_f())
        self.register_buffer("H", self._build_h())
        self.register_buffer("I", torch.eye(STATE_DIM))
        self.register_buffer("q_bases", self._build_q_bases())

    def _build_f(self) -> torch.Tensor:
        dt = self.dt
        matrix = torch.eye(STATE_DIM)
        for position, velocity, acceleration in ((0, 2, 4), (1, 3, 5)):
            matrix[position, velocity] = dt
            matrix[position, acceleration] = 0.5 * dt * dt
            matrix[velocity, acceleration] = dt
        matrix[6, 7] = dt
        matrix[11, 12] = dt
        return matrix

    @staticmethod
    def _build_h() -> torch.Tensor:
        matrix = torch.zeros(OBS_DIM, STATE_DIM)
        for obs_index, state_index in enumerate(OBSERVATION_INDICES):
            matrix[obs_index, state_index] = 1.0
        return matrix

    def _build_q_bases(self) -> torch.Tensor:
        dt = self.dt
        bases = torch.zeros(4, STATE_DIM, STATE_DIM)

        def add_outer(group: int, indices: tuple[int, ...], values: tuple[float, ...]):
            vector = torch.tensor(values)
            index = torch.tensor(indices)
            bases[group][index[:, None], index[None, :]] += torch.outer(vector, vector)

        ca_values = (0.5 * dt * dt, dt, 1.0)
        add_outer(0, (0, 2, 4), ca_values)
        add_outer(0, (1, 3, 5), ca_values)
        add_outer(1, (6, 7), (0.5 * dt * dt, dt))
        for index in (8, 9, 10):
            bases[2, index, index] += dt
        add_outer(3, (11, 12), (0.5 * dt * dt, dt))
        return bases

    @staticmethod
    def _r_matrix(strengths: torch.Tensor) -> torch.Tensor:
        diagonal = torch.stack(
            [
                strengths[:, 0],
                strengths[:, 0],
                strengths[:, 1],
                strengths[:, 2],
                strengths[:, 2],
                strengths[:, 2],
                strengths[:, 3],
            ],
            dim=1,
        )
        return torch.diag_embed(diagonal)

    def forward(
        self,
        network: AdaptiveQRNet,
        observation: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        r_features: torch.Tensor,
        *,
        base_q: torch.Tensor | None = None,
        base_r: torch.Tensor | None = None,
    ) -> RolloutResult:
        if observation.shape != gt.shape or observation.ndim != 3:
            raise ValueError("observation/gt 必须同为 shape=(B,T,7)")
        if mask.shape != observation.shape[:2]:
            raise ValueError("mask 必须是 shape=(B,T)")
        if r_features.shape != (*observation.shape[:2], 4):
            raise ValueError("r_features 必须是 shape=(B,T,4)")
        if not bool((mask[:, 0] > 0.5).all()):
            raise ValueError("每个窗口首帧必须命中")

        batch, length, _ = observation.shape
        base_q = network.q0.expand(batch, -1) if base_q is None else base_q
        base_r = network.r0.expand(batch, -1) if base_r is None else base_r
        if base_q.shape != (batch, 4) or base_r.shape != (batch, 4):
            raise ValueError("Q/R rollout 基座必须是 shape=(B,4)")
        dtype, device = observation.dtype, observation.device
        state = torch.zeros(batch, STATE_DIM, 1, dtype=dtype, device=device)
        state[:, list(OBSERVATION_INDICES), 0] = observation[:, 0]
        covariance = self.I.to(dtype=dtype).unsqueeze(0).repeat(batch, 1, 1)
        covariance = covariance * self.init_covariance
        hidden = network.initial_hidden(batch, device=device, dtype=dtype)
        event = network.initial_event(batch, device=device, dtype=dtype)
        gap = torch.zeros(batch, dtype=dtype, device=device)

        priors, posteriors = [], []
        q_values, r_values, q_deltas, r_deltas = [], [], [], []
        floor_eye = self.covariance_floor * self.I.to(dtype=dtype)
        F, H, I = self.F.to(dtype=dtype), self.H.to(dtype=dtype), self.I.to(dtype=dtype)

        for time_index in range(1, length):
            q_strength, hidden, q_delta = network.q_step(event, hidden, base_q=base_q)
            r_strength, r_delta = network.r_step(r_features[:, time_index], base_r=base_r)

            process_noise = torch.einsum("bg,gij->bij", q_strength, self.q_bases.to(dtype=dtype))
            process_noise = process_noise + floor_eye
            state_prior = F @ state
            state_prior[:, 11, 0] = wrap_angle(state_prior[:, 11, 0])
            covariance_prior = F @ covariance @ F.T + process_noise

            measurement = observation[:, time_index].unsqueeze(-1)
            innovation = measurement - H @ state_prior
            innovation[:, 6, 0] = wrap_angle(innovation[:, 6, 0])
            measurement_noise = self._r_matrix(r_strength)
            ph_t = covariance_prior @ H.T
            innovation_covariance = H @ ph_t + measurement_noise
            gain = torch.linalg.solve(innovation_covariance, ph_t.transpose(1, 2)).transpose(1, 2)
            candidate_state = state_prior + gain @ innovation
            candidate_state[:, 11, 0] = wrap_angle(candidate_state[:, 11, 0])
            residual_map = I - gain @ H
            candidate_covariance = residual_map @ covariance_prior @ residual_map.transpose(
                1, 2
            ) + gain @ measurement_noise @ gain.transpose(1, 2)
            candidate_covariance = 0.5 * (
                candidate_covariance + candidate_covariance.transpose(1, 2)
            )
            diagonal = candidate_covariance.diagonal(dim1=1, dim2=2)
            candidate_covariance = candidate_covariance + torch.diag_embed(
                torch.clamp(self.covariance_floor - diagonal, min=0.0)
            )

            hit = (mask[:, time_index] > 0.5).to(dtype=dtype)
            state_mask = hit.view(batch, 1, 1)
            state = state_mask * candidate_state + (1.0 - state_mask) * state_prior
            covariance = state_mask * candidate_covariance + (1.0 - state_mask) * covariance_prior

            gap = torch.where(hit > 0.5, torch.zeros_like(gap), gap + 1.0)
            event = torch.cat(
                [
                    hit.unsqueeze(1),
                    hit.view(batch, 1) * innovation.squeeze(-1),
                    torch.log1p(gap).unsqueeze(1),
                ],
                dim=1,
            )

            priors.append(state_prior[:, list(OBSERVATION_INDICES), 0])
            posteriors.append(state[:, list(OBSERVATION_INDICES), 0])
            q_values.append(q_strength)
            r_values.append(r_strength)
            q_deltas.append(q_delta)
            r_deltas.append(r_delta)

        return RolloutResult(
            target=gt[:, 1:],
            prior=torch.stack(priors, dim=1),
            posterior=torch.stack(posteriors, dim=1),
            q_strengths=torch.stack(q_values, dim=1),
            r_strengths=torch.stack(r_values, dim=1),
            q_deltas=torch.stack(q_deltas, dim=1),
            r_deltas=torch.stack(r_deltas, dim=1),
        )


def grouped_state_loss(
    target: torch.Tensor, estimate: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """xyz/lwh/yaw 三组 1:1:1；yaw 使用车辆矩形的 mod-pi 残差。"""
    linear = (target[..., :6] - estimate[..., :6]).abs().reshape(-1, 6)
    yaw = mod_pi_residual(target[..., 6], estimate[..., 6]).abs().reshape(-1)
    xyz = linear[:, :3].mean()
    size = linear[:, 3:6].mean()
    yaw_mean = yaw.mean()
    loss = xyz + size + yaw_mean
    return loss, {
        "loss": loss,
        "xyz": xyz,
        "size": size,
        "yaw": yaw_mean,
    }


class SplitCVCVRollout(nn.Module):
    """与 KalmanFilterMotion(split_cv_cv) + 独立速度观测更新同构的可微 rollout。"""

    def __init__(self, cfg: AdaptiveQRConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or AdaptiveQRConfig()
        self.dt = float(cfg.dt)
        self.covariance_floor = float(cfg.covariance_floor)
        self.init_covariance = float(cfg.init_covariance)
        self.init_xy_velocity_std = getattr(cfg, "init_xy_velocity_std", None)
        self.velocity_noise = cfg.velocity_noise
        self.register_buffer("F", self._build_f())
        self.register_buffer("H", self._build_h())
        self.register_buffer("I", torch.eye(STATE_DIM_CV))
        self.register_buffer("H_vel", self.I[2:4].clone())
        self.register_buffer("I2", torch.eye(2))
        self.register_buffer("q_bases", self._build_q_bases())

    def _build_f(self) -> torch.Tensor:
        dt = self.dt
        matrix = torch.eye(STATE_DIM_CV)
        matrix[0, 2] = dt
        matrix[1, 3] = dt
        matrix[4, 5] = dt
        matrix[9, 10] = dt
        return matrix

    @staticmethod
    def _build_h() -> torch.Tensor:
        matrix = torch.zeros(OBS_DIM, STATE_DIM_CV)
        for obs_index, state_index in enumerate(OBSERVATION_INDICES_CV):
            matrix[obs_index, state_index] = 1.0
        return matrix

    def _build_q_bases(self) -> torch.Tensor:
        dt = self.dt
        bases = torch.zeros(4, STATE_DIM_CV, STATE_DIM_CV)

        def add_outer(group: int, indices: tuple[int, ...], values: tuple[float, ...]):
            vector = torch.tensor(values)
            index = torch.tensor(indices)
            bases[group][index[:, None], index[None, :]] += torch.outer(vector, vector)

        cv_values = (0.5 * dt * dt, dt)
        add_outer(0, (0, 2), cv_values)
        add_outer(0, (1, 3), cv_values)
        add_outer(1, (4, 5), cv_values)
        for index in (6, 7, 8):
            bases[2, index, index] += dt
        add_outer(3, (9, 10), cv_values)
        return bases

    @staticmethod
    def _r_matrix(strengths: torch.Tensor) -> torch.Tensor:
        diagonal = torch.stack(
            [
                strengths[:, 0],
                strengths[:, 0],
                strengths[:, 1],
                strengths[:, 2],
                strengths[:, 2],
                strengths[:, 2],
                strengths[:, 3],
            ],
            dim=1,
        )
        return torch.diag_embed(diagonal)

    def forward(
        self,
        network: AdaptiveQRNet,
        observation: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        r_features: torch.Tensor,
        *,
        base_q: torch.Tensor | None = None,
        base_r: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
    ) -> RolloutResult:
        if observation.shape != gt.shape or observation.ndim != 3:
            raise ValueError("observation/gt 必须同为 shape=(B,T,7)")
        if mask.shape != observation.shape[:2]:
            raise ValueError("mask 必须是 shape=(B,T)")
        if r_features.shape != (*observation.shape[:2], 4):
            raise ValueError("r_features 必须是 shape=(B,T,4)")
        if not bool((mask[:, 0] > 0.5).all()):
            raise ValueError("每个窗口首帧必须命中")

        batch, length, _ = observation.shape
        base_q = network.q0.expand(batch, -1) if base_q is None else base_q
        base_r = network.r0.expand(batch, -1) if base_r is None else base_r
        dtype, device = observation.dtype, observation.device
        state = torch.zeros(batch, STATE_DIM_CV, 1, dtype=dtype, device=device)
        state[:, list(OBSERVATION_INDICES_CV), 0] = observation[:, 0]
        if velocity is not None:
            if velocity.ndim == 2 and velocity.shape == (batch, 2):
                state[:, 2:4, 0] = velocity
                per_frame_vel = None
            elif velocity.ndim == 3 and velocity.shape == (batch, length, 2):
                state[:, 2:4, 0] = velocity[:, 0]
                per_frame_vel = velocity
            else:
                raise ValueError("velocity 必须是 shape=(B,2) 或 (B,T,2)")
        else:
            per_frame_vel = None

        covariance = self.I.to(dtype=dtype).unsqueeze(0).repeat(batch, 1, 1) * self.init_covariance
        if self.init_xy_velocity_std is not None:
            v_var = float(self.init_xy_velocity_std) ** 2
            covariance[:, 2, 2] = v_var
            covariance[:, 3, 3] = v_var
        hidden = network.initial_hidden(batch, device=device, dtype=dtype)
        event = network.initial_event(batch, device=device, dtype=dtype)
        gap = torch.zeros(batch, dtype=dtype, device=device)

        priors, posteriors = [], []
        q_values, r_values, q_deltas, r_deltas = [], [], [], []
        floor_eye = self.covariance_floor * self.I.to(dtype=dtype)
        F, H, I = self.F.to(dtype=dtype), self.H.to(dtype=dtype), self.I.to(dtype=dtype)
        H_vel = self.H_vel.to(dtype=dtype)
        R_vel = (
            float(self.velocity_noise) * self.I2.to(dtype=dtype)
            if self.velocity_noise is not None
            else None
        )

        for time_index in range(1, length):
            q_strength, hidden, q_delta = network.q_step(event, hidden, base_q=base_q)
            r_strength, r_delta = network.r_step(r_features[:, time_index], base_r=base_r)

            process_noise = (
                torch.einsum("bg,gij->bij", q_strength, self.q_bases.to(dtype=dtype)) + floor_eye
            )
            state_prior = F @ state
            state_prior[:, 9, 0] = wrap_angle(state_prior[:, 9, 0])
            covariance_prior = F @ covariance @ F.T + process_noise

            measurement = observation[:, time_index].unsqueeze(-1)
            innovation = measurement - H @ state_prior
            innovation[:, 6, 0] = wrap_angle(innovation[:, 6, 0])
            measurement_noise = self._r_matrix(r_strength)
            ph_t = covariance_prior @ H.T
            innovation_covariance = H @ ph_t + measurement_noise
            gain = torch.linalg.solve(innovation_covariance, ph_t.transpose(1, 2)).transpose(1, 2)
            candidate_state = state_prior + gain @ innovation
            candidate_state[:, 9, 0] = wrap_angle(candidate_state[:, 9, 0])
            residual_map = I - gain @ H
            candidate_covariance = residual_map @ covariance_prior @ residual_map.transpose(
                1, 2
            ) + gain @ measurement_noise @ gain.transpose(1, 2)
            candidate_covariance = 0.5 * (
                candidate_covariance + candidate_covariance.transpose(1, 2)
            )
            diagonal = candidate_covariance.diagonal(dim1=1, dim2=2)
            candidate_covariance = candidate_covariance + torch.diag_embed(
                torch.clamp(self.covariance_floor - diagonal, min=0.0)
            )

            if per_frame_vel is not None and R_vel is not None:
                vel_meas = per_frame_vel[:, time_index].unsqueeze(-1)
                v_cross = candidate_covariance @ H_vel.T
                v_gain = torch.linalg.solve(
                    H_vel @ v_cross + R_vel, v_cross.transpose(1, 2)
                ).transpose(1, 2)
                candidate_state = candidate_state + v_gain @ (vel_meas - H_vel @ candidate_state)
                v_res = I - v_gain @ H_vel
                candidate_covariance = v_res @ candidate_covariance @ v_res.transpose(
                    1, 2
                ) + v_gain @ R_vel @ v_gain.transpose(1, 2)
                candidate_covariance = 0.5 * (
                    candidate_covariance + candidate_covariance.transpose(1, 2)
                )
                v_diag = candidate_covariance.diagonal(dim1=1, dim2=2)
                candidate_covariance = candidate_covariance + torch.diag_embed(
                    torch.clamp(self.covariance_floor - v_diag, min=0.0)
                )

            hit = (mask[:, time_index] > 0.5).to(dtype=dtype)
            state_mask = hit.view(batch, 1, 1)
            state = state_mask * candidate_state + (1.0 - state_mask) * state_prior
            covariance = state_mask * candidate_covariance + (1.0 - state_mask) * covariance_prior

            gap = torch.where(hit > 0.5, torch.zeros_like(gap), gap + 1.0)
            event = torch.cat(
                [
                    hit.unsqueeze(1),
                    hit.view(batch, 1) * innovation.squeeze(-1),
                    torch.log1p(gap).unsqueeze(1),
                ],
                dim=1,
            )

            priors.append(state_prior[:, list(OBSERVATION_INDICES_CV), 0])
            posteriors.append(state[:, list(OBSERVATION_INDICES_CV), 0])
            q_values.append(q_strength)
            r_values.append(r_strength)
            q_deltas.append(q_delta)
            r_deltas.append(r_delta)

        return RolloutResult(
            target=gt[:, 1:],
            prior=torch.stack(priors, dim=1),
            posterior=torch.stack(posteriors, dim=1),
            q_strengths=torch.stack(q_values, dim=1),
            r_strengths=torch.stack(r_values, dim=1),
            q_deltas=torch.stack(q_deltas, dim=1),
            r_deltas=torch.stack(r_deltas, dim=1),
        )


def weighted_tracking_loss(
    target: torch.Tensor,
    posterior: torch.Tensor,
    prior: torch.Tensor,
    mask: torch.Tensor,
    *,
    prior_weight: float = 0.5,
    miss_weight: float = 2.0,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """偏重 2D XY 精度与单步预测/缺测平滑的组合状态损失。"""
    step_weights = torch.where(mask[:, 1:] > 0.5, 1.0, miss_weight).to(dtype=posterior.dtype)
    denom = step_weights.sum().clamp_min(1.0)

    def frame_loss(estimate: torch.Tensor):
        xy_err = torch.linalg.vector_norm(target[..., :2] - estimate[..., :2], dim=-1)
        z_err = (target[..., 2] - estimate[..., 2]).abs()
        size_err = (target[..., 3:6] - estimate[..., 3:6]).abs().mean(dim=-1)
        yaw_err = mod_pi_residual(target[..., 6], estimate[..., 6]).abs()
        xy_mean = (xy_err * step_weights).sum() / denom
        aux_mean = ((z_err + size_err + yaw_err) * step_weights).sum() / denom
        return xy_mean + aux_weight * aux_mean, xy_mean, aux_mean

    post_loss, post_xy, post_aux = frame_loss(posterior)
    prior_loss, prior_xy, _ = frame_loss(prior)
    total = post_loss + prior_weight * prior_loss
    return total, {
        "loss": total,
        "post_xy": post_xy,
        "prior_xy": prior_xy,
        "post_aux": post_aux,
    }
