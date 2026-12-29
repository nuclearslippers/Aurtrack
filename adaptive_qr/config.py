from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptiveQRConfig:
    score_3d_transform: str = "identity"
    base_q: tuple[float, ...] = (100.0, 10.0, 0.1, 10.0)
    base_r: tuple[float, ...] = (0.5, 0.25, 0.1, 0.1)
    delta_fraction: float = 0.9
    scale_mode: str = "additive"
    log_scale_max: float = 2.302585092994046
    velocity_noise: float | None = None
    covariance_floor: float = 1.0e-7
    init_covariance: float = 1.0
    init_xy_velocity_std: float | None = None
    dt: float = 0.1

    q_input_dim: int = 9
    r_input_dim: int = 4
    q_hidden_dim: int = 64
    mlp_hidden_dim: int = 64

    @classmethod
    def nuscenes(cls, params):
        return cls(
            dt=0.5,
            scale_mode="log",
            velocity_noise=params["centerpoint_velocity_noise"],
            base_q=tuple(params["base_q"]),
            base_r=tuple(params["base_r"]),
        )
