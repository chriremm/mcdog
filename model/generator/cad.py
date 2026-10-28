"""
Parametric CAD (build123d / OpenCascade).   pip install build123d ; python cad.py

Outputs (millimetres):
  cad_out/assembly.step        COMPLETE assembly at the zero configuration:
                               printed parts + 12x vendor STS3215 (vendor/sts3215.step),
                               one sub-assembly per link, named like the URDF links
  cad_out/parts/*.step|.stl    printable parts, each in ITS LINK FRAME
                               (origin = joint axis in the servo-case mid-plane)
  cad_out/meshes/<link>.stl    visual mesh per URDF link in the link frame
                               (printed parts + real servo geometry)

Geometry = model.py primitives (mass model, URDF and CAD can't drift apart)
+ manufacturing features here: disc bolt patterns, servo screw holes at the
positions measured from the vendor STEP, insert holes, cover plates, split thigh.
"""
import math, os
import numpy as np
from build123d import (Box, Cylinder, Sphere, Pos, Rot, Compound, Plane, Location, mirror,
                       import_step, export_step, export_stl)
from OCP.gp import gp_Trsf
import params as P
import model as M

K = 1000.0
OUT = "cad_out"
VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vendor", "sts3215.step")
S = P.SERVO
ROT = {"x": Rot(0, 90, 0), "y": Rot(90, 0, 0), "z": Rot(0, 0, 0)}
INSERT_D, INSERT_L = 3.2, 4.5          # M2 heat-set insert pocket
M2, M2_HEAD = P.CASE_HOLE_D * K, P.CASE_CSK_D * K


# ------------------------------------------------------------------ helpers
def prim_solid(p: M.Prim):
    x, y, z = (v * K for v in p.pos)
    if p.kind == "box":
        s = Box(*(v * K for v in p.size))
    elif p.kind == "cyl":
        s = ROT[p.axis] * Cylinder(p.size[0] * K, p.size[1] * K)
    else:
        s = Sphere(p.size[0] * K)
    return Pos(x, y, z) * s


def union(shapes):
    out = shapes[0]
    for s in shapes[1:]:
        out = out + s
    return out


def solid_of(link: M.Link, names=None, prefix=None):
    """Union of the selected positive primitives minus the negatives that belong
    to them (same material, same name prefix)."""
    sel = [p for p in link.prims if (p.visual or p.sign < 0) and p.material not in ("SERVO", "ALU_DISC", "LUMPED")]
    if names is not None:
        sel = [p for p in sel if p.name in names or (p.sign < 0 and any(p.name.startswith(n) for n in names))]
    if prefix is not None:
        sel = [p for p in sel if p.name.startswith(prefix)]
    pos = [prim_solid(p) for p in sel if p.sign > 0]
    if not pos:
        return None
    s = union(pos)
    for p in sel:
        if p.sign < 0:
            s = s - prim_solid(p)
    return s


def cyl_along(c, d, axis_vec, depth):
    """Cylinder of diameter d centred at c (mm) along an arbitrary axis-aligned unit vector."""
    ax = "xyz"[int(np.argmax(np.abs(axis_vec)))]
    return Pos(*c) * (ROT[ax] * Cylinder(d / 2, depth))


def sp(R, o, u, v, s):
    """Servo-frame point (m) -> link frame (mm)."""
    return tuple((np.array(o) + R @ np.array([u, v, s])) * K)


def disc_bolts(R, o, s_mid, depth):
    """Centre hole + 4x M3 on the disc bolt circle, at servo-frame height s_mid."""
    r = S["horn_pcd"] / 2
    cuts = [cyl_along(sp(R, o, 0, 0, s_mid), P.HORN_CENTER_D * K, R[:, 2], depth)]
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        cuts.append(cyl_along(sp(R, o, r * math.cos(a), r * math.sin(a), s_mid), P.HORN_HOLE_D * K, R[:, 2], depth))
    return cuts


def cut(s, tools):
    for t in tools:
        s = s - t
    return s


def cradle_features(R, o, cover=True, body=True, cheeks=True, u_max=None):
    """Holes for one cradle. Returns (cover_cuts, body_cuts)."""
    f, t, w, tw = S["face"], P.CRADLE_T, S["W"] / 2, P.T_WALL
    um = S["far"] if u_max is None else u_max
    cc, bc = [], []
    for u, v in S["holes_front"]:                  # servo -> cover, countersunk from outside
        cc.append(cyl_along(sp(R, o, u, v, f + t / 2), M2, R[:, 2], 3 * t * K))
        cc.append(cyl_along(sp(R, o, u, v, f + t), M2_HEAD, R[:, 2], 2.4))
    for u, v in S["holes_back"]:                   # back pad -> servo
        if u > S["bump_back"][1]:
            bc.append(cyl_along(sp(R, o, u, v, -f - t / 2), M2, R[:, 2], 3 * t * K))
            bc.append(cyl_along(sp(R, o, u, v, -f - t), M2_HEAD, R[:, 2], 2.4))
    if cheeks:                                     # cover -> cheek ends: M2 into inserts
        for u in (P.CRADLE_U0 + 3e-3, um - 4e-3):
            for sv in (1, -1):
                v = sv * (w + tw / 2)
                cc.append(cyl_along(sp(R, o, u, v, f + t / 2), M2, R[:, 2], 3 * t * K))
                bc.append(cyl_along(sp(R, o, u, v, f - INSERT_L / 2 / K), INSERT_D, R[:, 2], INSERT_L))
    return cc, bc


# ------------------------------------------------------------------ vendor servo
_VENDOR = None


def vendor_parts():
    """(static, rotating) solids of the vendor servo in the SERVO frame (mm)."""
    global _VENDOR
    if _VENDOR is None:
        s = import_step(VENDOR)
        sol = sorted(s.solids(), key=lambda q: -q.volume)
        to_servo = Rot(0, 0, 180) * Pos(-12.5, 0, 0)
        moved = [to_servo * x for x in sol]
        rot_idx = {1, 2, 5, 6}                     # horn, idler, spline, horn screw (measured)
        _VENDOR = ([m for i, m in enumerate(moved) if i not in rot_idx],
                   [m for i, m in enumerate(moved) if i in rot_idx])
    return _VENDOR


def place(shapes, R, o):
    t = gp_Trsf()
    oo = np.array(o) * K
    t.SetValues(R[0, 0], R[0, 1], R[0, 2], oo[0], R[1, 0], R[1, 1], R[1, 2], oo[1], R[2, 0], R[2, 1], R[2, 2], oo[2])
    loc = Location(t)
    return [loc * s for s in shapes]


# ------------------------------------------------------------------ servo placements per link
def servo_mounts(leg):
    """Where the servos sit, per link: list of (link, R, o, 'case'|'output')."""
    sx, sy = P.LEGS[leg]
    Mx = np.diag([sx, sy, 1.0])
    out = []
    for nm, R0, o0, case_link, out_link in (
            ("HAA", M.R_HAA, (0, 0, 0), f"{leg}_hip", "base_link"),
            ("HFE", M.R_HFE, M.HFE_REL, f"{leg}_hip", f"{leg}_thigh"),
            ("KFE", M.R_KFE, (0, 0, 0), f"{leg}_shank", f"{leg}_thigh")):
        # mirrored legs: mirror the placement, then restore a proper rotation (real servo, not its mirror image)
        R = Mx @ R0 @ np.diag([1, 1, 1])
        if np.linalg.det(R) < 0:
            R = R @ np.diag([1, -1, 1])            # flip v: same servo, horn still on the same side
        o = Mx @ np.array(o0)
        out.append((nm, R, o, case_link, out_link))
    return out


# ------------------------------------------------------------------ parts
def part_tray(links):
    b = links["base_link"]
    B = P.BODY
    xh, yh, z0, z1, w = (B[k] * K for k in ("x_half", "y_half", "z_min", "z_max", "wall"))
    outer = Pos(0, 0, (z0 + z1 - w) / 2) * Box(2 * xh, 2 * yh, z1 - z0 - w)
    inner = Pos(0, 0, (z0 + w + z1) / 2) * Box(2 * xh - 2 * w, 2 * yh - 2 * w, z1 - z0 - w)
    s = (outer - inner) + solid_of(b, ["fork_inner_F", "fork_inner_H"] +
                                   [f"{l}_HAA_horn_boss" for l in P.LEGS])
    for leg, (sx, sy) in P.LEGS.items():
        R = M.servo_R((-sx, 0, 0), (0, -sy, 0))
        o = (sx * P.HAA["x"], sy * P.HAA["y"], P.HAA["z"])
        s = cut(s, disc_bolts(R, o, S["horn_s"][1] + 5e-3, 30))
    for sx in (1, -1):
        for z in (-7, 7):          # inserts for the fork spine bolts
            s = s - Pos(sx * (xh - 3), 0, z) * (ROT["x"] * Cylinder(INSERT_D / 2, 8))
    win = Box(2 * xh - 60, 4 * w, (z1 - z0) - 22)
    for sy in (1, -1):
        s = s - Pos(0, sy * (yh - w / 2), (z0 + z1) / 2) * win
    for sx in (1, -1):             # lid inserts in the corners
        for sy in (1, -1):
            s = s + Pos(sx * (xh - 6), sy * (yh - 6), z1 - w - 6) * Box(10, 10, 12)
            s = s - Pos(sx * (xh - 6), sy * (yh - 6), z1 - w - 3) * Cylinder(INSERT_D / 2, 6)
    return s


def part_lid():
    B = P.BODY
    xh, yh, z1, w = (B[k] * K for k in ("x_half", "y_half", "z_max", "wall"))
    s = Pos(0, 0, z1 - w / 2) * Box(2 * xh, 2 * yh, w)
    for sx in (1, -1):
        for sy in (1, -1):
            s = s - Pos(sx * (xh - 6), sy * (yh - 6), z1) * Cylinder(1.1, 10)
    return s


def part_fork(links, front=True):
    b = links["base_link"]
    tag, sx = ("F", 1) if front else ("H", -1)
    sides = [l for l in P.LEGS if l.endswith(tag)]
    s = solid_of(b, [f"fork_outer_{tag}", f"spine_{tag}"] + [f"{l}_HAA_idler_standoff" for l in sides])
    for leg in sides:
        sy = P.LEGS[leg][1]
        R = M.servo_R((-sx, 0, 0), (0, -sy, 0))
        o = (sx * P.HAA["x"], sy * P.HAA["y"], P.HAA["z"])
        s = cut(s, disc_bolts(R, o, S["idler_s"][0] - 5e-3, 40))
    xh = P.BODY["x_half"] * K
    for z in (-7, 7):              # M2.5/M3 through the spine into the tray inserts
        s = s - Pos(sx * (xh + 30), 0, z) * (ROT["x"] * Cylinder(1.6, 120))
    return s


def part_hip(links):
    """Hip block (body) + 2 covers, LF."""
    hp = links["LF_hip"]
    body = solid_of(hp, ["HAA_cheek_top", "HAA_cheek_bot", "HAA_back_pad", "top_beam",
                         "HFE_cheek_p", "HFE_cheek_n", "HFE_back_pad"])
    cov_haa = solid_of(hp, ["HAA_cover"])
    cov_hfe = solid_of(hp, ["HFE_cover"])
    for R, o, cov, kw in ((M.R_HAA, (0, 0, 0), "haa", dict(cheeks=False)),
                          (M.R_HFE, M.HFE_REL, "hfe", dict(cheeks=True))):
        cc, bc = cradle_features(R, o, **kw)
        if cov == "haa":
            cov_haa = cut(cov_haa, cc)
            # HAA cover screws onto the top/bottom bar ends: M2 into inserts
            for u in (P.CRADLE_U0 + 3e-3, S["far"] - 4e-3):
                for z in (-(S["W"] / 2 + P.T_WALL / 2), S["W"] / 2 + P.T_WALL / 2):
                    cov_haa = cov_haa - cyl_along((-(S["face"] + P.CRADLE_T / 2) * K, -u * K, z * K), M2, (1, 0, 0), 20)
                    body = body - cyl_along((-(S["face"] - INSERT_L / 2 / K) * K, -u * K, z * K), INSERT_D, (1, 0, 0), INSERT_L)
            # back pad: 2x M2 into the back face holes (back face is +x for LF)
            for u, v in S["holes_back"]:
                if u > S["bump_back"][1]:
                    pt = np.array(sp(R, o, u, v, -S["face"] - P.CRADLE_T / 2))
                    body = body - cyl_along(tuple(pt), M2, (1, 0, 0), 20)
                    body = body - cyl_along(tuple(pt + np.array([P.CRADLE_T / 2 * K, 0, 0])), M2_HEAD, (1, 0, 0), 2.4)
        else:
            cov_hfe = cut(cov_hfe, cc)
        body = cut(body, bc)
    return body, cov_haa, cov_hfe


def part_thigh_halves(links):
    th = links["LF_thigh"]
    horn = solid_of(th, ["arm_horn", "arm_horn_end_hip", "arm_horn_end_knee",
                         "HFE_horn_boss", "KFE_horn_boss", "web"])
    idl = solid_of(th, ["arm_idler", "arm_idler_end_hip", "arm_idler_end_knee",
                        "HFE_idler_standoff", "KFE_idler_standoff", "web"])
    horn = horn - Pos(0, 100, 0) * Box(200, 200, 400)          # keep y <= 0
    idl = idl - Pos(0, -100, 0) * Box(200, 200, 400)           # keep y >= 0
    for R, o in ((M.R_HFE, (0, 0, 0)), (M.R_KFE, (0, 0, -P.THIGH_L))):
        horn = cut(horn, disc_bolts(R, o, S["horn_s"][1] + 5e-3, 30))
        idl = cut(idl, disc_bolts(R, o, S["idler_s"][0] - 5e-3, 40))
    web = next(p for p in th.prims if p.name == "web")
    zc = web.pos[2] * K
    for x in (-7, 7):              # 2x M3 through-bolts joining the halves
        horn = horn - Pos(x, 0, zc) * (ROT["y"] * Cylinder(1.6, 200))
        idl = idl - Pos(x, 0, zc) * (ROT["y"] * Cylinder(1.6, 200))
    return horn, idl


def part_shank(links):
    sh = links["LF_shank"]
    body = solid_of(sh, ["KFE_cheek_p", "KFE_cheek_n", "KFE_back_pad", "KFE_far_wall", "strut"])
    cov = solid_of(sh, ["KFE_cover"])
    cc, bc = cradle_features(M.R_KFE, (0, 0, 0))
    cov, body = cut(cov, cc), cut(body, bc)
    z_bot = -(P.SHANK_L - P.FOOT_R * 0.5) * K
    body = body - Pos(0, 0, z_bot + 4) * Cylinder(4.1, 8)          # foot peg socket
    return body, cov


def part_foot(links):
    f = solid_of(links["LF_foot"])
    peg = Pos(0, 0, P.FOOT_R * K * 0.5 + 4) * Cylinder(4.0, 8)
    return (f - Pos(0, 0, P.FOOT_R * K) * Box(40, 40, P.FOOT_R * K)) + peg


def mirror_to(s, leg):
    sx, sy = P.LEGS[leg]
    if sx < 0 and sy < 0:
        return Rot(0, 0, 180) * s
    if sy < 0:
        return mirror(s, about=Plane.XZ)
    if sx < 0:
        return mirror(s, about=Plane.YZ)
    return s


# ------------------------------------------------------------------ main
def build_all():
    links, joints = M.build()
    hip_body, cov_haa, cov_hfe = part_hip(links)
    th_horn, th_idler = part_thigh_halves(links)
    sh_body, cov_kfe = part_shank(links)
    tray, lid = part_tray(links), part_lid()
    fork_f, fork_h = part_fork(links, True), part_fork(links, False)
    foot = part_foot(links)

    # printable parts (in link frames)
    parts = {"body_tray": tray, "body_lid": lid, "body_fork_front": fork_f, "body_fork_hind": fork_h,
             "thigh_half_horn": th_horn, "thigh_half_idler": th_idler,
             "shank": sh_body, "cover_servo": cov_kfe, "foot_TPU": foot}
    for leg in P.LEGS:
        parts[f"hip_block_{leg}"] = mirror_to(hip_body, leg)
        parts[f"cover_HAA_{leg}"] = mirror_to(cov_haa, leg)

    # per-link printed geometry
    per_link = {"base_link": [tray, lid, fork_f, fork_h]}
    for leg in P.LEGS:
        per_link[f"{leg}_hip"] = [mirror_to(hip_body, leg), mirror_to(cov_haa, leg), mirror_to(cov_hfe, leg)]
        per_link[f"{leg}_thigh"] = [mirror_to(th_horn, leg), mirror_to(th_idler, leg)]
        per_link[f"{leg}_shank"] = [mirror_to(sh_body, leg), mirror_to(cov_kfe, leg)]
        per_link[f"{leg}_foot"] = [mirror_to(foot, leg)]
    # vendor servos: case side to the case link, horn/idler side to the output link
    static, rotating = vendor_parts()
    servos = {n: [] for n in per_link}
    for leg in P.LEGS:
        sx, sy = P.LEGS[leg]
        for nm, R, o, case_link, out_link in servo_mounts(leg):
            if nm == "HAA":
                o_case = np.zeros(3)
                o_out = np.array([sx * P.HAA["x"], sy * P.HAA["y"], P.HAA["z"]])
            elif nm == "HFE":
                o_case, o_out = o, np.zeros(3)
            else:
                o_case, o_out = np.zeros(3), np.array([0, 0, -P.THIGH_L])
            servos[case_link] += place(static, R, o_case)
            servos[out_link] += place(rotating, R, o_out)
    return links, joints, parts, per_link, servos


def main():
    os.makedirs(f"{OUT}/meshes", exist_ok=True)
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    links, joints, parts, per_link, servos = build_all()
    rows = []
    for n, s in parts.items():
        export_step(s, f"{OUT}/parts/{n}.step")
        export_stl(s, f"{OUT}/parts/{n}.stl")
        bb = s.bounding_box()
        rows.append((n, s.volume / 1e3, bb.size.X, bb.size.Y, bb.size.Z, len(s.solids()), s.is_valid))
    T = M.fk(joints, {})
    assembly = []
    for name in per_link:
        mesh = Compound(children=[*per_link[name], *servos[name]])
        export_stl(mesh, f"{OUT}/meshes/{name}.stl", tolerance=0.05, angular_tolerance=0.3)
        sub = Pos(*(T[name][:3, 3] * K)) * Compound(children=[*per_link[name], *servos[name]])
        sub.label = name
        assembly.append(sub)
    asm = Compound(children=assembly)
    asm.label = "quadruped_v1"
    export_step(asm, f"{OUT}/assembly.step")
    return rows


if __name__ == "__main__":
    for n, v, x, y, z, ns, ok in main():
        print(f"{n:18s} {v:7.1f} cm3  {x:6.1f} x {y:6.1f} x {z:6.1f} mm  solids={ns} valid={ok}")
