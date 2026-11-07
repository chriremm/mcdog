#!/usr/bin/env python3
"""Numbers for docs/kinematics-dynamics.md from the model (no hardware access).

    .venv/bin/python tools/dynamics_report.py            # all sections
    .venv/bin/python tools/dynamics_report.py --sim      # + closed-loop MuJoCo runs (rate / delay / torque error)

Everything comes from the URDF (mcdog.dynamics) and the measured actuator values in
config/robot.yaml and docs/sim2real.md.
"""
from __future__ import annotations

import argparse

import numpy as np

from mcdog.dynamics import contact_dynamics, eom, foot_positions, forward_kinematics, load_model
from mcdog.dynamics import control as ctl
from mcdog.dynamics.actuator import ServoMotorModel, max_kp_for_margin, pd_loop_margins
from mcdog.dynamics.dynamics import impact, joint_space_inertia_at_foot
from mcdog.dynamics.kinematics import com_position, leg_geometry, point_jacobian


def stand_state(model, pose="stand"):
    q = model.q_from_joints(model.pose(pose))
    q[2] = -foot_positions(model, q)[:, 2].min() + 0.01
    return q


def section(title):
    print(f"\n== {title}")


def geometry(model):
    section("leg geometry (URDF)")
    for leg in model.legs:
        g = leg_geometry(model, leg)
        print(f"{leg}: B_r_BH = {np.round(g.B_r_BH, 4)}, d_y = {g.d_y:+.5f}, d_z = {g.d_z:.3f}, "
              f"l1 = {g.l_1:.3f}, l2 = {g.l_2:.3f}")
    print(f"total mass {model.total_mass:.4f} kg, base {model.bodies[0].mass:.4f} kg, "
          f"leg {sum(model.bodies[i].mass for i in model.legs['LF'].bodies + [model.legs['LF'].foot]):.4f} kg")


def stand(model, act):
    for pose in ("stand", "crouch"):
        section(f"{pose} pose: static torques (min |tau|, S^T tau + J_c^T F_c = g)")
        q = stand_state(model, pose)
        tau, F = ctl.static_torques(model, q)
        print(f"base height {q[2]:.4f} m, CoM {np.round(com_position(model, q), 4)}")
        for i, leg in enumerate(model.legs):
            t = tau[model.legs[leg].joints]
            print(f"{leg}: tau HAA/HFE/KFE = {np.round(t, 3)} N m ({np.round(100 * np.abs(t) / act.stall_torque, 1)} % "
                  f"of stall), F_c = {np.round(F[3 * i:3 * i + 3], 3)} N")
        print(f"sum F_z = {F[2::3].sum():.3f} N (m g = {model.total_mass * 9.81:.3f}), "
              f"max |F_t|/F_n = {np.max(np.hypot(F[0::3], F[1::3]) / F[2::3]):.3f}")
        kp = 3.64
        print(f"position mode (kp {kp} N m/rad): static sag of the knee = {np.max(np.abs(tau)) / kp:.3f} rad "
              f"= {np.degrees(np.max(np.abs(tau)) / kp):.1f} deg")


def inertia(model):
    section("mass matrix at the stand pose")
    q = stand_state(model)
    M0 = eom(model, q, armature=False).M
    M = eom(model, q).M
    d0 = np.diag(M0)[6:]
    print("joint diagonal without armature (LF HAA/HFE/KFE):", np.round(d0[:3], 6), "kg m^2")
    print(f"armature {model.armature[0]} kg m^2 -> armature / link inertia: "
          f"{np.round(model.armature[0] / d0[:3], 0)}")
    print(f"base: mass {M[0, 0]:.4f} kg, "
          f"rotational inertia diag (B frame, with legs) {np.round(np.diag(M[3:6, 3:6]), 5)}")
    for name, arm in (("with armature", True), ("without", False)):
        L = joint_space_inertia_at_foot(model, q, "LF", armature=arm)
        print(f"apparent foot mass Lambda (base fixed, {name}): eig {np.round(np.linalg.eigvalsh(L), 3)} kg")
    # Coriolis vs gravity vs inertia at high speed
    u = np.zeros(18)
    u[6:] = 4.4 * np.sign(np.sin(np.arange(12) + 1))
    e = eom(model, q, u)
    print(f"|b| at 4.4 rad/s on all joints: max {np.abs(e.b[6:]).max():.4f} N m, "
          f"|g_j| max {np.abs(e.g[6:]).max():.4f} N m, armature torque at 50 rad/s^2: {model.armature[0] * 50:.2f} N m")


def hanging_leg(model, act):
    section("leg hanging free (robot on the stand): gravity torques")
    worst = np.zeros(3)
    for hfe in np.linspace(-1.5, 1.5, 31):
        for kfe in np.linspace(-2.8, 0.0, 29):
            q = model.q_from_joints(np.tile([0.0, hfe, kfe], 4), (0, 0, 0.5))
            g = eom(model, q).g[6:9]
            worst = np.maximum(worst, np.abs(g))
    print(f"max |g| over HFE x KFE: HAA {worst[0]:.4f}, HFE {worst[1]:.4f}, KFE {worst[2]:.4f} N m "
          f"(= {np.round(100 * worst / act.stall_torque, 1)} % of stall, friction {act.friction} N m)")
    q = model.q_from_joints(np.tile([0.0, 1.5, 0.0], 4), (0, 0, 0.5))
    print(f"leg horizontal backwards (HFE 1.5, KFE 0): g_HFE = {eom(model, q).g[7]:.4f} N m")
    q = model.q_from_joints(np.tile([0.785, 0.0, 0.0], 4), (0, 0, 0.5))
    print(f"HAA at 45 deg, leg straight: g_HAA = {eom(model, q).g[6]:.4f} N m")


def impacts(model):
    section("touchdown (S7 p29): perfectly inelastic impact, 4 feet")
    q = stand_state(model)
    for arm in (True, False):
        u = np.zeros(18)
        u[2] = -0.3
        e = eom(model, q, u, armature=arm)
        c = contact_dynamics(model, q, u, None, e.M)
        u_plus, P, E = impact(c, u)
        T = 0.5 * u @ e.M @ u
        print(f"armature {'on ' if arm else 'off'}: v = 0.3 m/s, T- = {T * 1000:.1f} mJ, E_loss = {E * 1000:.1f} mJ "
              f"({100 * -E / T:.0f} %), max joint speed after {np.abs(u_plus[6:]).max():.3f} rad/s, "
              f"impulse z {np.round(P[2::3], 4)} N s")


def pwm_step(act, J, kp=8.0, kd=0.15, max_duty=0.8, step_deg=20.0, rate=250.0, delay=0.01, dt=1e-4):
    """t90 of a step with the PD of tools/gain_test.py (duty/rad) on the DC-motor model."""
    target = np.radians(step_deg)
    q = qd = 0.0
    n_sub = int(round(1 / (rate * dt)))
    buf, d_applied, t90 = [], 0.0, None
    for i in range(int(1.0 / dt)):
        t = i * dt
        if i % n_sub == 0:
            buf.append((t + delay, float(np.clip(kp * (target - q) - kd * qd, -max_duty, max_duty))))
        while buf and buf[0][0] <= t:
            d_applied = buf.pop(0)[1]
        tau = act.torque(d_applied, qd) - act.friction * np.sign(qd)
        qd += tau / J * dt
        q += qd * dt
        if t90 is None and q >= 0.9 * target:
            t90 = t
    return t90


def actuator(model, act):
    section("PWM mode: what inertia explains the measured steps (docs/sim2real.md, RH_KFE)")
    print("measured: 20 deg in 116 ms, 40 deg in 185 ms (kp 8000 duty/rad, kd 150, |duty| <= 800, ~250 Hz)")
    link = eom(model, model.q_from_joints(np.zeros(12), (0, 0, 0.5)), armature=False).M[8, 8]
    for J in (0.01, 0.015, 0.02, 0.025, 0.03, 0.048):
        t20, t40 = pwm_step(act, J + link, step_deg=20), pwm_step(act, J + link, step_deg=40)
        print(f"armature {J:.3f}: t90(20 deg) = {t20 * 1000:.0f} ms, t90(40 deg) = {t40 * 1000:.0f} ms")
    print("note: these two step times do not identify the inertia: J from 0.003 to 0.03 fits equally well\n"
          "      with omega_0 4.7-6 rad/s and stall 2.9-4 N m (the steps are speed limited) -> PWM sysid")
    print(f"back-EMF damping tau_stall / omega_0 = {act.back_emf_damping:.3f} N m s/rad, "
          f"torque resolution (1 duty LSB) = {act.stall_torque / 1000 * 1000:.2f} mN m")

    section("joint PD with delay: largest kp for 45 deg phase margin")
    kd = 0.44                                      # 150 duty/(rad/s) = 0.15 * 2.94
    for J in (0.048, 0.025):
        for label, rate, extra in (("position mode", None, 0.05), ("PWM 81 Hz", 81, 0.01), ("PWM 250 Hz", 250, 0.004)):
            T = extra if rate is None else 1.5 / rate + extra   # ZOH + one sample compute + bus
            for c, cl in ((act.back_emf_damping, "back-EMF"), (0.0, "no damping")):
                kp = max_kp_for_margin(kd, J, T, damping=c)
                f = pd_loop_margins(kp, kd, J, T, damping=c)["f_c"]
                print(f"J {J:.3f}, {label:14s} (delay {T * 1000:4.1f} ms), {cl:10s}: kp <= {kp:6.1f} N m/rad "
                      f"(crossover {f:.1f} Hz)")
    print(f"tools/gain_test.py kp 8000 duty/rad = {8.0 * act.stall_torque:.1f} N m/rad, kd 150 = {kd:.2f} N m s/rad")
    for rate in (81, 250):
        T = 1.5 / rate + (0.01 if rate == 81 else 0.004)
        r = pd_loop_margins(8.0 * act.stall_torque, kd, 0.048, T, damping=act.back_emf_damping)
        print(f"  these gains at {rate} Hz (J 0.048, back-EMF kept): phase margin {r['phase_margin_deg']:.0f} deg, "
              f"gain margin {r['gain_margin_db']:.1f} dB")


def simulate(model):
    from mcdog.config import load_config
    from mcdog.dynamics.mjsim import TorqueSim
    kd_mjcf = float(load_config().raw["actuator"]["damping"])
    section("closed loop in MuJoCo: stand WBC, base height step -15 mm (torque actuators)")
    q0 = stand_state(model)
    target = q0[:3] + [0.0, 0.0, -0.015]
    cases = [(250, 0.004, 1.0, 0.0065), (81, 0.012, 1.0, 0.0065), (81, 0.05, 1.0, 0.0065),
             (250, 0.004, 0.7, 0.0065), (250, 0.004, 1.3, 0.0065), (250, 0.004, 1.0, 0.05),
             (220, 0.005, 1.0, 0.15), (220, 0.005, 1.0, 0.3), (220, 0.005, 1.0, 0.44)]
    for rate, delay, scale, fric in cases:
        sim = TorqueSim(model, rate=rate, delay=delay, frictionloss=fric)
        sim.set_state(q0)

        def controller(t, q, u, scale=scale):
            out = ctl.stand_wbc(model, q, u, target, np.eye(3))
            return scale * (out["tau"] + kd_mjcf * u[6:])        # compensate the MJCF joint damping
        log = sim.run(controller, 2.0, log_every=5)
        z = log["q"][:, 2]
        t = log["t"]
        err = z - target[2]
        settled = t > 1.0
        print(f"{rate:3d} Hz, delay {delay * 1000:4.1f} ms, torque x{scale:.1f}, friction {fric:.4f}: "
              f"final error {err[-1] * 1000:+.1f} mm, max |err| after 1 s {np.abs(err[settled]).max() * 1000:.1f} mm, "
              f"tilt {np.degrees(2 * np.abs(log['q'][:, 4:7]).max()):.2f} deg, "
              f"|tau| max {np.abs(log['tau']).max():.2f}")

    section("closed loop in MuJoCo: hanging leg (fixed base), PD vs PD + g, start 10 deg below q*")
    q_des = np.tile([0.3, 1.2, -0.6], 4)
    for kp, fric in ((3.64, 0.0065), (23.5, 0.0065), (3.64, 0.15), (3.64, 0.3), (23.5, 0.3)):
        for use_g in (False, True):
            sim = TorqueSim(model, fixed_base=True, rate=220, delay=0.005, frictionloss=fric)
            q_start = q_des.copy()
            q_start[1::3] -= np.radians(10)
            sim.set_state(model.q_from_joints(q_start, (0, 0, 0.4)))

            def controller(t, q, u, use_g=use_g, kp=kp):
                g_j = eom(model, q).g[6:] if use_g else 0.0
                return ctl.pd_gravity(q[7:], u[6:], q_des, kp, 0.3, g_j)
            log = sim.run(controller, 2.0, log_every=50)
            e = (log["q"][-1][7:] - q_des)[:3]
            print(f"kp {kp:5.2f}, friction {fric:.4f}, {'PD + g' if use_g else 'PD    '}: static error LF "
                  f"HAA/HFE/KFE {np.round(np.degrees(e), 2)} deg")

    section("standing with zero torque (gearbox friction only)")
    for fric in (0.0065, 0.15, 0.3):
        sim = TorqueSim(model, rate=220, frictionloss=fric)
        sim.set_state(q0)
        log = sim.run(lambda t, q, u: np.zeros(12), 1.0, log_every=50)
        print(f"friction {fric:.4f} N m: base drops {(q0[2] - log['q'][-1][2]) * 1000:.1f} mm in 1 s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="also run the closed-loop MuJoCo cases (~1 min)")
    args = ap.parse_args()
    np.set_printoptions(suppress=True)
    model = load_model()
    act = ServoMotorModel()
    geometry(model)
    stand(model, act)
    inertia(model)
    hanging_leg(model, act)
    impacts(model)
    actuator(model, act)
    q = stand_state(model)
    fk = forward_kinematics(model, q)
    J = point_jacobian(model, fk, model.legs["LF"].foot)[0][:, 6:9]
    section("foot Jacobian LF at the stand pose (base frame = world here)")
    print(np.round(J, 4), f"cond {np.linalg.cond(J):.1f}")
    if args.sim:
        simulate(model)


if __name__ == "__main__":
    main()
