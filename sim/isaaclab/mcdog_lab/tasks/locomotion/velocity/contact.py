"""Foot contact realism (2026-11-14): compliant rubber feet and a slightly uneven floor.

Feet: natural rubber hemispheres, 55 Shore A, modelled as a rigid 1 cm collision sphere until now
(PhysX rigid contact, restitution 0). Rubber of 55 Shore A has E ~ 3 MPa (Gent:
E = 0.0981 (56 + 7.62 S) / (0.1375 (254 - 2.54 S)) MPa = 2.97 MPa), nu ~ 0.5 -> E* = E / (1 - nu^2)
~ 4 MPa. A solid rubber ball (Hertz, R = 1 cm) would be soft: 0.6 mm sink and k ~ 1.9e4 N/m at 8 N.
But the feet are a THIN natural rubber layer on a hard core (user, 2026-11-14): a thin, nearly
incompressible layer bonded to a rigid core cannot bulge sideways and is much stiffer. Disc
compression with shape factor S = a / (2 h) (contact radius a = sqrt(2 R d)): E_c = E (1 + 2 S^2),
mean strain ~ d / (2 h), F ~ pi a^2 E_c d / (2 h), roughly F ~ d^2.5, k = 2.5 F / d. For h = 1 mm:
    F  8 N  -> d ~0.17 mm, k ~1.2e5 N/m
    h 0.5 mm -> k ~3e5,  h 2 mm -> k ~5e4
PhysX's compliant contact is a linear implicit spring-damper, so k is drawn log-uniform over
STIFFNESS_RANGE (layer 0.5-2 mm, Shore tolerance, wear, floor coverings). Rubber rebound: natural
rubber is elastic (coefficient of restitution ~0.5-0.8 for a ball), which for a linear spring-damper
is a damping ratio zeta = -ln e / sqrt(pi^2 + ln^2 e) ~ 0.07-0.2; with the leg's effective mass at
touchdown (~0.4 kg, a quarter of the robot) c = 2 zeta sqrt(k m). With compliant contact PhysX
ignores the restitution, the damping is the rebound. A share of the robots keeps the old rigid contact.

PhysX applies material properties per shape at runtime (randomize_rigid_body_material writes
static / dynamic friction and restitution through the tensor API) but has no runtime setter for the
compliant parameters, so this is done in USD before the simulation starts: one material per robot,
bound to its four feet, friction included (the runtime friction event must not run on the feet:
writing the restitution slot would undo the compliant contact). Needs replicate_physics = False.
"""
from __future__ import annotations

import math

import torch

STIFFNESS_RANGE = (4.0e4, 4.0e5)   # N/m, log-uniform (thin layer, h 0.5-2 mm)
ZETA_RANGE = (0.05, 0.3)           # damping ratio
M_EFF = 0.4                        # kg, effective mass at touchdown for the damping
RIGID_SHARE = 0.2                  # robots that keep rigid contact


def foot_contact_material(env, env_ids, foot_names: tuple[str, ...], static_range: tuple[float, float],
                          dynamic_ratio: tuple[float, float], stiffness_range=STIFFNESS_RANGE,
                          zeta_range=ZETA_RANGE, m_eff: float = M_EFF, rigid_share: float = RIGID_SHARE,
                          restitution_range: tuple[float, float] = (0.0, 0.3)):
    """prestartup event: per robot one physics material (friction + compliant contact) on the feet."""
    import isaaclab.sim as sim_utils
    from pxr import UsdShade

    stage = sim_utils.get_current_stage()
    n = env.scene.num_envs
    ids = range(n) if env_ids is None else [int(i) for i in env_ids]
    g = torch.Generator().manual_seed(int(env.cfg.seed or 0) + 7)
    log_lo, log_hi = math.log(stiffness_range[0]), math.log(stiffness_range[1])
    stats = {"k": [], "c": [], "mu": []}
    for i in ids:
        r = torch.rand(6, generator=g).tolist()
        mu_s = static_range[0] + (static_range[1] - static_range[0]) * r[0]
        mu_d = mu_s * (dynamic_ratio[0] + (dynamic_ratio[1] - dynamic_ratio[0]) * r[1])
        if r[2] < rigid_share:
            k = c = 0.0
        else:
            k = math.exp(log_lo + (log_hi - log_lo) * r[3])
            zeta = zeta_range[0] + (zeta_range[1] - zeta_range[0]) * r[4]
            c = 2.0 * zeta * math.sqrt(k * m_eff)
        rest = restitution_range[0] + (restitution_range[1] - restitution_range[0]) * r[5]
        mat_path = f"/World/envs/env_{i}/FootMaterial"
        cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=mu_s, dynamic_friction=mu_d, restitution=rest,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            compliant_contact_stiffness=k, compliant_contact_damping=c)
        cfg.func(mat_path, cfg)
        material = UsdShade.Material(stage.GetPrimAtPath(mat_path))
        for foot in foot_names:
            prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot/{foot}")
            if not prim.IsValid():
                raise RuntimeError(f"foot prim /World/envs/env_{i}/Robot/{foot} not found")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
        stats["k"].append(k)
        stats["c"].append(c)
        stats["mu"].append(mu_s)
    env.foot_contact_stats = stats          # for tests
    ks = [k for k in stats["k"] if k > 0]
    print(f"[mcdog] foot contact: {len(ids)} robots, rigid {len(ids) - len(ks)}, "
          f"k {min(ks or [0]):.0f}-{max(ks or [0]):.0f} N/m, mu_s {min(stats['mu']):.2f}-{max(stats['mu']):.2f}")


def uneven_floor(bump: float = 0.004, rough: float = 0.008, slope: float = 0.05):
    """Floor that is not perfectly flat: tiles of 8 x 8 m, 30 % flat, 40 % bumps up to ``bump`` (cells
    10 cm), 20 % up to ``rough`` (cells 20 cm), 10 % gentle slopes up to ``slope`` (rad/rad, 3 deg).
    Real floors: tiles, laminate joints, rugs - a few mm."""
    import isaaclab.terrains as terrain_gen

    return terrain_gen.TerrainGeneratorCfg(
        size=(8.0, 8.0), border_width=5.0, num_rows=6, num_cols=6,
        horizontal_scale=0.05, vertical_scale=0.001, slope_threshold=0.75, use_cache=False, curriculum=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
            "bumps": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.4, noise_range=(0.0, bump), noise_step=0.001, downsampled_scale=0.1),
            "rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.2, noise_range=(0.0, rough), noise_step=0.001, downsampled_scale=0.2),
            "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.0, slope), platform_width=2.0, border_width=0.25),
        },
    )
