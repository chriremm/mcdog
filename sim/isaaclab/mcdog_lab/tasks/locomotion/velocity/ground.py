"""Ground height under the feet and foot slip at the contact point (v33, 2026-11-26). Plain torch, no
Isaac Lab imports, so the math can be tested without a simulator (python/tests or a plain pytest run).

Why (docs/policy-history.md, round v33):
  * Since v22 the gait tasks train on contact.uneven_floor() (bumps 0..4 / 0..8 mm, pyramid slopes), but
    every foot-height reward measured the foot against the plane z = 0. On the bump tiles the floor lies
    2-4 mm above z = 0 on average (Isaac Lab's random-uniform heightfield only goes up), on the slope
    tiles the robots start on a raised platform. Now the height is measured against the floor under each
    foot, from a ray grid under the base (``foot_ground_z``).
  * Foot slip was the speed of the foot ball's CENTRE. A foot that rolls over its contact point while the
    shank turns in the stance moves its centre at |omega x r| without slipping (~2 cm/s at 2 rad/s,
    r = 1 cm). ``contact_point_vel_xy`` is the speed of the lowest point of the ball instead.
"""
from __future__ import annotations

import torch


def nearest_ground_z(hits_w: torch.Tensor, points_xy: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    """Height of the nearest ray hit (in x/y) for every point.

    hits_w:    (envs, rays, 3) ray hits in the world frame; misses are inf / nan
    points_xy: (envs, points, 2) query points in the world frame
    returns    (envs, points) z of the nearest valid hit, ``default`` where an env has no valid hit
    """
    valid = torch.isfinite(hits_w).all(dim=-1)                                     # (E, R)
    hxy = torch.where(valid.unsqueeze(-1), hits_w[..., :2], torch.zeros_like(hits_w[..., :2]))
    d2 = torch.sum(torch.square(points_xy.unsqueeze(2) - hxy.unsqueeze(1)), dim=-1)  # (E, P, R)
    d2 = torch.where(valid.unsqueeze(1), d2, torch.full_like(d2, float("inf")))
    best, idx = torch.min(d2, dim=-1)                                              # (E, P)
    hz = torch.where(valid, hits_w[..., 2], torch.full_like(hits_w[..., 2], default))
    z = torch.gather(hz, 1, idx)
    return torch.where(torch.isfinite(best), z, torch.full_like(z, default))


def contact_point_vel_xy(lin_vel_w: torch.Tensor, ang_vel_w: torch.Tensor, radius: float) -> torch.Tensor:
    """Horizontal velocity of the lowest point of a ball (the contact point on a level floor).

    lin_vel_w: (..., 3) velocity of the ball centre, ang_vel_w: (..., 3) angular velocity, world frame.
    v_contact = v_centre + omega x (0, 0, -r) = v_centre + r * (-omega_y, omega_x, 0).
    A ball that rolls without slipping has v_contact = 0."""
    v = lin_vel_w[..., :2]
    if radius <= 0.0:
        return v
    w = ang_vel_w
    return v + radius * torch.stack((-w[..., 1], w[..., 0]), dim=-1)
