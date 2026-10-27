"""
Kinematic tree + mass model built from simple primitives.

The same primitive list feeds:
  * urdf_gen.py   -> <inertial>, primitive <visual>/<collision>
  * cad.py        -> build123d solids (STEP/STL per link, in the link frame)
  * analysis.py   -> self-collision sweep, torque check
so CAD, URDF and analysis can never drift apart.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
import params as P

MM = P.MM


# ---------------------------------------------------------------------------
@dataclass
class Prim:
    name: str
    kind: str                      # "box" | "cyl" | "sphere"
    size: tuple                    # box (lx,ly,lz) | cyl (r, length) | sphere (r,)
    pos: tuple                     # centre in link frame [m]
    material: str
    axis: str = "z"                # cylinder axis: "x" | "y" | "z"
    mass: float | None = None      # overrides density*volume*fill
    fill: float | None = None      # overrides material fill
    sign: int = +1                 # -1 = subtract (hollow shell)
    collision: bool = False
    visual: bool = True
    interface: bool = False        # horn/mount face touching neighbour link by design

    def volume(self) -> float:
        if self.kind == "box":
            lx, ly, lz = self.size
            return lx * ly * lz
        if self.kind == "cyl":
            r, h = self.size
            return np.pi * r * r * h
        if self.kind == "sphere":
            (r,) = self.size
            return 4 / 3 * np.pi * r ** 3
        raise ValueError(self.kind)

    def m(self) -> float:
        if self.mass is not None:
            return self.sign * self.mass
        mat = P.MATERIALS[self.material]
        fill = self.fill if self.fill is not None else mat["fill"]
        return self.sign * mat["rho"] * fill * self.volume()

    def inertia_com(self) -> np.ndarray:
        """Inertia tensor about own centre, link-frame axes."""
        m = self.m()
        if self.kind == "box":
            lx, ly, lz = self.size
            return m / 12 * np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
        if self.kind == "cyl":
            r, h = self.size
            ia, it = m * r * r / 2, m * (3 * r * r + h * h) / 12
            d = {"x": [ia, it, it], "y": [it, ia, it], "z": [it, it, ia]}[self.axis]
            return np.diag(d)
        (r,) = self.size
        return np.eye(3) * 0.4 * m * r * r

    def half_extents(self) -> np.ndarray:
        """Axis-aligned bounding half extents in the link frame."""
        if self.kind == "box":
            return np.array(self.size) / 2
        if self.kind == "cyl":
            r, h = self.size
            e = np.array([r, r, r])
            e["xyz".index(self.axis)] = h / 2
            return e
        return np.full(3, self.size[0])

    def mirrored(self, sx: int, sy: int) -> "Prim":
        x, y, z = self.pos
        return replace(self, pos=(sx * x, sy * y, z))


@dataclass
class Link:
    name: str
    prims: list = field(default_factory=list)

    def mass_props(self):
        m = sum(p.m() for p in self.prims)
        c = sum(p.m() * np.array(p.pos) for p in self.prims) / m
        I = np.zeros((3, 3))
        for p in self.prims:
            d = np.array(p.pos) - c
            I += p.inertia_com() + p.m() * (d @ d * np.eye(3) - np.outer(d, d))
        return m, c, I


@dataclass
class Joint:
    name: str
    type: str          # "revolute" | "fixed"
    parent: str
    child: str
    xyz: tuple         # origin in parent frame (rpy always 0 0 0)
    axis: tuple = (0, 0, 0)
    lower: float = 0.0
    upper: float = 0.0
    kind: str = ""     # "HAA" | "HFE" | "KFE"


def bx(name, x0, x1, y0, y1, z0, z1, material="PLA", **kw):
    """Box from bounds (link frame, metres)."""
    return Prim(name, "box", (x1 - x0, y1 - y0, z1 - z0),
                ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), material, **kw)


# ---------------------------------------------------------------------------
S = P.SERVO
MAT = "PLA"
SV = dict(near=S["near"], far=S["far"], w=S["W"] / 2, face=S["face"])


def servo_R(shaft, far):
    """Rotation servo frame (u, v, s) -> link frame. shaft/far: unit link vectors."""
    s, u = np.array(shaft, float), np.array(far, float)
    return np.column_stack([u, np.cross(s, u), s])


def lbox(name, R, o, lo, hi, material=MAT, **kw):
    """Box given by servo-frame bounds lo..hi (u, v, s), placed by (R, o) in the link."""
    c = np.array([[a, b, d] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])])
    w = c @ R.T + np.array(o)
    mn, mx = w.min(0), w.max(0)
    return Prim(name, "box", tuple(mx - mn), tuple((mn + mx) / 2), material, **kw)


def lcyl(name, R, o, r, s0, s1, material=MAT, **kw):
    """Cylinder coaxial with the shaft, from s0 to s1."""
    ax = "xyz"[int(np.argmax(np.abs(R[:, 2])))]
    c = np.array(o) + R[:, 2] * (s0 + s1) / 2
    return Prim(name, "cyl", (r, abs(s1 - s0)), tuple(c), material, axis=ax, **kw)


def servo_case(pre, R, o):
    c = S["connector"]
    return [lbox(f"{pre}_servo", R, o, (-SV["near"], -SV["w"], -SV["face"]),
                 (SV["far"], SV["w"], SV["face"]), "SERVO", mass=S["mass_case"], collision=True),
            # cable plugs on the back face (+ 3 mm for the cable bend), checked for collisions
            lbox(f"{pre}_plugs", R, o, (c[0], -c[2], c[3] - 3 * MM), (c[1], c[2], -SV["face"]),
                 "SERVO", mass=1e-6)]


def clevis_side(pre, R, o):
    """Parts that rotate with the OUTPUT: horn, idler, and the bosses of the clevis arms."""
    return [
        lcyl(f"{pre}_horn", R, o, S["horn_r"], *S["horn_s"], "ALU_DISC", mass=S["disc_mass"], interface=True),
        lcyl(f"{pre}_idler", R, o, S["idler_r"], *S["idler_s"], "ALU_DISC", mass=S["disc_mass"], interface=True),
        lcyl(f"{pre}_horn_boss", R, o, S["horn_r"], S["horn_s"][1], P.ARM_S_HORN, fill=0.9, interface=True),
        lcyl(f"{pre}_idler_standoff", R, o, S["idler_r"], P.ARM_S_IDLER, S["idler_s"][0], fill=0.9, interface=True),
    ]


def cradle(pre, R, o, u_max=None, far_wall=True, cheeks=True, cover_v=None, back_pad=True):
    """Printed cradle on a servo case (servo frame u, v, s):
      * cover   : separate plate on the FRONT (horn) face, 4x M2 into the face
                  holes, screwed onto the cheek ends -> servo + cover drop in
                  along -s, so the cable plugs on the back never collide
      * back pad: at the far end of the BACK face (beyond plugs and bump), 2x M2
      * cheeks  : on both side faces, flush with the front face
      * far wall: optional
    Negative primitives cut the disc clearance and the raised face area."""
    t, f, w, tw = P.CRADLE_T, SV["face"], SV["w"], P.T_WALL
    um = SV["far"] if u_max is None else u_max
    bf, bb = S["bump_front"], S["bump_back"]
    v0, v1 = cover_v if cover_v is not None else (-w - tw, w + tw)
    pr = [
        lbox(f"{pre}_cover", R, o, (P.CRADLE_U0, v0, f), (um, v1, f + t), fill=1.0),
        lbox(f"{pre}_cover_win", R, o, (bf[0], -bf[2], f), (um + 1e-4, bf[2], f + t), fill=1.0, sign=-1, visual=False),
        lcyl(f"{pre}_cover_disc", R, o, P.DISC_CUT_R, f, f + t, fill=1.0, sign=-1, visual=False),
    ]
    pad0 = bb[1] + 0.5e-3
    if back_pad and um > pad0 + 2e-3:
        pr.append(lbox(f"{pre}_back_pad", R, o, (pad0, -w - (tw if cheeks else 0), -f - t),
                       (um, w + (tw if cheeks else 0), -f), fill=1.0))
    if cheeks:
        pr += [lbox(f"{pre}_cheek_{k}", R, o, (-SV["near"], w if sv > 0 else -w - tw, -f - t),
                    (um, w + tw if sv > 0 else -w, f), fill=0.9, collision=True)
               for k, sv in (("p", 1), ("n", -1))]
    if far_wall:
        pr.append(lbox(f"{pre}_far_wall", R, o, (SV["far"], -w - tw, -f - t), (SV["far"] + tw, w + tw, f),
                       fill=0.9, collision=True))
    return pr


def swept_r(far_wall=True):
    tw = P.T_WALL
    u = SV["far"] + (tw if far_wall else 0)
    return float(np.hypot(u, SV["w"] + tw))


# ------------------------------------------------------------------ body
def body_link() -> Link:
    B = P.BODY
    xh, yh, z0, z1, w = B["x_half"], B["y_half"], B["z_min"], B["z_max"], B["wall"]
    zc, lz = (z0 + z1) / 2, z1 - z0
    pr = [
        Prim("tray_outer", "box", (2 * xh, 2 * yh, lz), (0, 0, zc), MAT, fill=1.0, collision=True),
        Prim("tray_inner", "box", (2 * xh - 2 * w, 2 * yh - 2 * w, lz - 2 * w), (0, 0, zc),
             MAT, fill=1.0, sign=-1, visual=False),
    ]
    hx, hy, hz = P.HAA["x"], P.HAA["y"], P.HAA["z"]
    ry = hy + P.DISC_CUT_R
    rz = S["horn_r"] + 2 * MM
    for sx, tag in ((+1, "F"), (-1, "H")):
        x_out0 = hx - P.ARM_S_IDLER            # outer fork plate inner face (idler side)
        pr += [
            Prim(f"fork_inner_{tag}", "box", (P.T_FORK - w, 2 * ry, 2 * rz),
                 (sx * (xh - w - (P.T_FORK - w) / 2), 0, hz), MAT, fill=0.9),
            Prim(f"fork_outer_{tag}", "box", (P.T_FORK, 2 * ry, 2 * rz),
                 (sx * (x_out0 + P.T_FORK / 2), 0, hz), MAT, fill=0.9, collision=True),
            Prim(f"spine_{tag}", "box", (x_out0 - (xh - w), P.SPINE["wy"], P.SPINE["wz"]),
                 (sx * ((xh - w) + x_out0) / 2, 0, hz), MAT, fill=0.6, collision=True),
        ]
        for sy, side in ((+1, "L"), (-1, "R")):
            R = servo_R((-sx, 0, 0), (0, -sy, 0))      # horn inward, far end toward spine
            pr += clevis_side(f"{side}{tag}_HAA", R, (sx * hx, sy * hy, hz))
    bat, el = B["battery"], B["electronics"]
    pr += [
        Prim("battery", "box", bat["size"], bat["pos"], "LUMPED", mass=bat["mass"]),
        Prim("electronics", "box", el["size"], el["pos"], "LUMPED", mass=el["mass"]),
        Prim("wiring", "box", (2 * xh - 2 * w, 2 * yh - 2 * w, lz - 2 * w), (0, 0, zc),
             "LUMPED", mass=B["wiring"]["mass"], visual=False),
        Prim("hardware", "box", (0.1, 0.05, 0.02), (0, 0, zc), "LUMPED",
             mass=4 * P.HARDWARE_PER_JOINT, visual=False),
    ]
    return Link("base_link", pr)


# ---- leg links, defined for the LEFT-FRONT leg, mirrored for the others ----
HFE_REL = (P.HFE_X - P.HAA["x"], P.HFE_Y - P.HAA["y"], P.HFE_Z - P.HAA["z"])
KFE_REL = (0.0, 0.0, -P.THIGH_L)
FOOT_REL = (0.0, 0.0, -P.SHANK_L)
R_HAA = servo_R((-1, 0, 0), (0, -1, 0))     # LF: horn -x (inward), far end -y (to spine)
R_HFE = servo_R((0, -1, 0), (0, 0, 1))      # LF: horn -y (inward), far end up
R_KFE = servo_R((0, -1, 0), (0, 0, -1))     # LF: horn -y (inward), far end down
HAA_U_MAX = 30.0 * MM                        # HAA cheeks stop short: far end sweeps past the spine


def hip_prims():
    hx, hy, hz = HFE_REL
    tw = P.T_WALL
    o_h = (hx, hy, hz)
    top0 = hz + SV["far"]                          # HFE far end = beam underside
    x_half = SV["face"] + P.CRADLE_T               # HAA slab half width (cradle outer faces)
    f, t = SV["face"], P.CRADLE_T
    pr = servo_case("HAA", R_HAA, (0, 0, 0))
    # HAA: v = +z. Cover reaches up over the cheek/beam end so it can be screwed to it.
    # HAA holder = U-frame: top bar + bottom bar on the case side faces, joined by the
    # back pad at the far end (2x M2 into the back face) + front cover (4x M2).
    pr += cradle("HAA", R_HAA, (0, 0, 0), u_max=SV["far"], far_wall=False, cheeks=False,
                 cover_v=(-SV["w"] - tw, top0 + P.T_BEAM), back_pad=False)
    pad0 = S["bump_back"][1] + 0.5e-3
    pr += [
        bx("HAA_cheek_top", -f, f + t, -SV["far"], SV["near"], SV["w"], top0 + P.T_BEAM, fill=0.9, collision=True),
        bx("HAA_cheek_bot", -f, f + t, -SV["far"], SV["near"], -SV["w"] - tw, -SV["w"], fill=0.9, collision=True),
        bx("HAA_back_pad", f, f + t, -SV["far"], -pad0, -SV["w"] - tw, top0 + P.T_BEAM, fill=1.0),
    ]
    pr += servo_case("HFE", R_HFE, o_h)
    pr += cradle("HFE", R_HFE, o_h, far_wall=False)
    pr += [
        # beam: joins HAA block and HFE cradle, crosses the inner arm plane high above the HFE axis
        bx("top_beam", -f, f + t, -SV["far"], hy + SV["face"] + P.CRADLE_T, top0, top0 + P.T_BEAM,
           fill=0.8, collision=True),
        Prim("hardware", "box", (0.01, 0.01, 0.01), (0, hy / 2, top0), "LUMPED",
             mass=P.HARDWARE_PER_JOINT, visual=False),
    ]
    return pr


def thigh_prims():
    Lt, r, ta = P.THIGH_L, P.R_ARM_END, P.T_ARM
    rs = swept_r(True) + P.CLEARANCE                 # knee cradle (with far wall) swept radius
    w0, w1 = -Lt + rs, -rs                           # web band
    pr = clevis_side("HFE", R_HFE, (0, 0, 0)) + clevis_side("KFE", R_KFE, (0, 0, -Lt))
    # horn side = inner (-y), idler side = outer (+y) for the left leg
    for side, y0, y1 in (("horn", -P.ARM_S_HORN - ta, -P.ARM_S_HORN),
                         ("idler", -P.ARM_S_IDLER, -P.ARM_S_IDLER + ta)):
        yc = (y0 + y1) / 2
        pr += [
            bx(f"arm_{side}", -P.ARM_W_MID / 2, P.ARM_W_MID / 2, y0, y1, -Lt, 0, fill=0.9, collision=True),
            Prim(f"arm_{side}_end_hip", "cyl", (r, ta), (0, yc, 0), MAT, axis="y", fill=0.9),
            Prim(f"arm_{side}_end_knee", "cyl", (r, ta), (0, yc, -Lt), MAT, axis="y", fill=0.9),
        ]
    pr += [
        bx("web", -r, r, -P.ARM_S_HORN, -P.ARM_S_IDLER, min(w0, w1), max(w0, w1), fill=0.5, collision=True),
        Prim("hardware", "box", (0.01, 0.01, 0.01), (0, 0, -Lt / 2), "LUMPED",
             mass=2 * P.HARDWARE_PER_JOINT, visual=False),
    ]
    return pr


def shank_prims():
    Ls, fr, tw = P.SHANK_L, P.FOOT_R, P.T_WALL
    sw = P.SHANK_STRUT
    z_bot = -(SV["far"] + tw)
    z_strut_bot = -Ls + fr * 0.5
    pr = servo_case("KFE", R_KFE, (0, 0, 0)) + cradle("KFE", R_KFE, (0, 0, 0), far_wall=True)
    pr += [
        bx("strut", -sw["wx"] / 2, sw["wx"] / 2, -sw["wy"] / 2, sw["wy"] / 2, z_strut_bot, z_bot,
           fill=0.6, collision=True),
        Prim("hardware", "box", (0.01, 0.01, 0.01), (0, 0, -SV["far"]), "LUMPED",
             mass=P.HARDWARE_PER_JOINT, visual=False),
    ]
    return pr


def foot_prims():
    return [Prim("foot", "sphere", (P.FOOT_R,), (0, 0, 0), "TPU95A", collision=True)]


# ---------------------------------------------------------------------------
def build():
    links = {"base_link": body_link()}
    joints = []
    lim = P.JOINT_TARGET
    for leg, (sx, sy) in P.LEGS.items():
        mir = lambda v: (sx * v[0], sy * v[1], v[2])
        for nm, fn in (("hip", hip_prims), ("thigh", thigh_prims),
                       ("shank", shank_prims), ("foot", foot_prims)):
            links[f"{leg}_{nm}"] = Link(f"{leg}_{nm}", [p.mirrored(sx, sy) for p in fn()])
        haa = (sx * P.HAA["x"], sy * P.HAA["y"], P.HAA["z"])
        joints += [
            Joint(f"{leg}_HAA", "revolute", "base_link", f"{leg}_hip", haa, (1, 0, 0), *lim["HAA"], "HAA"),
            Joint(f"{leg}_HFE", "revolute", f"{leg}_hip", f"{leg}_thigh", mir(HFE_REL), (0, 1, 0), *lim["HFE"], "HFE"),
            Joint(f"{leg}_KFE", "revolute", f"{leg}_thigh", f"{leg}_shank", mir(KFE_REL), (0, 1, 0), *lim["KFE"], "KFE"),
            Joint(f"{leg}_foot_fixed", "fixed", f"{leg}_shank", f"{leg}_foot", mir(FOOT_REL)),
        ]
    return links, joints


# ---------------------------------------------------------------------------
def rot(axis, q):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def fk(joints, q: dict, base=np.eye(4)):
    """World transform of every link. q: joint name -> angle."""
    T = {"base_link": base}
    pending = list(joints)
    while pending:
        for j in list(pending):
            if j.parent in T:
                A = np.eye(4)
                A[:3, 3] = j.xyz
                R = np.eye(4)
                if j.type == "revolute":
                    R[:3, :3] = rot(j.axis, q.get(j.name, 0.0))
                T[j.child] = T[j.parent] @ A @ R
                pending.remove(j)
    return T


def pose(kind_values: dict, legs=None):
    """{'HAA':..,'HFE':..,'KFE':..} -> per-joint dict for all (or given) legs."""
    legs = legs or P.LEGS
    return {f"{l}_{k}": v for l in legs for k, v in kind_values.items()}
