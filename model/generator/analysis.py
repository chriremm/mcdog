"""
Design checks: mass budget, self-collision range-of-motion sweep, static torque,
plate stresses, URDF consistency, preview renders.

  python analysis.py          -> prints report, writes build/limits.json, build/*.png
"""
import json, os, itertools
import numpy as np
import params as P
import model as M

OUT = "build"
os.makedirs(OUT, exist_ok=True)
DEG = np.pi / 180


# ---------------------------------------------------------------- collisions
def obb_overlap(c1, R1, e1, c2, R2, e2) -> bool:
    """Separating-axis test for two oriented boxes."""
    R = R1.T @ R2
    t = R1.T @ (c2 - c1)
    A = np.abs(R) + 1e-9
    for i in range(3):
        if abs(t[i]) > e1[i] + e2 @ A[i, :]:
            return False
    for j in range(3):
        if abs(t @ R[:, j]) > e1 @ A[:, j] + e2[j]:
            return False
    for i in range(3):
        for j in range(3):
            i1, i2 = (i + 1) % 3, (i + 2) % 3
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = e1[i1] * A[i2, j] + e1[i2] * A[i1, j]
            rb = e2[j1] * A[i, j2] + e2[j2] * A[i, j1]
            if abs(t[i2] * R[i1, j] - t[i1] * R[i2, j]) > ra + rb:
                return False
    return True


LINKS, JOINTS = M.build()
ADJ = {frozenset((j.parent, j.child)) for j in JOINTS}
RIGID = {frozenset((j.parent, j.child)) for j in JOINTS if j.type == "fixed"}
SOLID = {n: [p for p in l.prims if p.visual and p.sign > 0] for n, l in LINKS.items()}


def bounding_boxes(p):
    """List of (R_local, half_extents) boxes that each contain the primitive.
    The primitive lies in their intersection; cylinders/spheres get a second box
    turned 45 deg about their axis (octagon), which removes corner false-positives."""
    e = p.half_extents() + P.CLEARANCE / 2
    if p.kind == "box":
        return [(np.eye(3), e)]
    ax = "xyz".index(p.axis) if p.kind == "cyl" else 2
    return [(np.eye(3), e), (M.rot(np.eye(3)[ax], np.pi / 4), e)]


def collisions(q, leg_filter=None):
    T = M.fk(JOINTS, q)
    boxes = {}
    for n, prims in SOLID.items():
        Tn = T[n]
        boxes[n] = [(p, Tn[:3, :3] @ np.array(p.pos) + Tn[:3, 3],
                     [(Tn[:3, :3] @ Rl, e) for Rl, e in bounding_boxes(p)]) for p in prims]
    hits = []
    for a, b in itertools.combinations(boxes, 2):
        if leg_filter:
            if not (a.startswith(leg_filter) or b.startswith(leg_filter)):
                continue
            # joint limits come from the leg itself + body; leg-vs-leg contacts are
            # left to the simulator's collision check (they depend on the gait)
            other = b if a.startswith(leg_filter) else a
            if not (other == "base_link" or other.startswith(leg_filter)):
                continue
        if frozenset((a, b)) in RIGID:
            continue
        adj = frozenset((a, b)) in ADJ
        for pa, ca, va in boxes[a]:
            for pb, cb, vb in boxes[b]:
                if adj and (pa.interface or pb.interface):
                    continue
                if all(obb_overlap(ca, Ra, ea, cb, Rb, eb) for Ra, ea in va for Rb, eb in vb):
                    hits.append((a, pa.name, b, pb.name))
    return hits


def sweep(leg, kind, base_pose, step=1.0):
    """Collision-free interval of one joint starting from base_pose."""
    name = f"{leg}_{kind}"
    lo_t, hi_t = P.JOINT_TARGET[kind]
    res, why = [], []
    for direction, bound in ((-1, lo_t), (+1, hi_t)):
        a, hit = 0.0, None
        while abs(a + direction * step * DEG) <= abs(bound) + 1e-9:
            q = dict(base_pose); q[name] = base_pose[name] + a + direction * step * DEG
            h = collisions(q, leg_filter=leg)
            if h:
                hit = h[0]; break
            a += direction * step * DEG
        res.append(base_pose[name] + a)
        why.append(hit)
    return res, why


# ---------------------------------------------------------------- report
def main():
    rep = []
    pr = lambda *s: rep.append(" ".join(str(x) for x in s))

    # mass budget
    pr("== MASS BUDGET ==")
    tot = 0
    for n, l in LINKS.items():
        m, c, I = l.mass_props()
        tot += m
        ev = np.linalg.eigvalsh(I)
        tri = ev[0] + ev[1] >= ev[2] - 1e-12
        if n.startswith(("base", "LF")):
            pr(f"{n:12s} m={m*1e3:7.1f} g  com=({c[0]*1e3:6.1f},{c[1]*1e3:6.1f},{c[2]*1e3:6.1f}) mm  "
               f"I_principal=({ev[0]:.2e},{ev[1]:.2e},{ev[2]:.2e})  pos.def={ev.min()>0} triangle={tri}")
        assert ev.min() > 0 and tri, f"invalid inertia in {n}"
    pr(f"TOTAL {tot:.3f} kg  (servos {12*(P.SERVO['mass_case']+2*P.SERVO['disc_mass']):.3f} kg)")

    # range of motion
    pr("\n== RANGE OF MOTION (self-collision sweep, clearance "
       f"{P.CLEARANCE*1e3:.1f} mm) ==")
    limits, table = {}, []
    for pose_name, pv in (("zero", {"HAA": 0, "HFE": 0, "KFE": 0}), ("stand", P.STAND)):
        base = M.pose(pv)
        for leg in P.LEGS:
            for kind in ("HAA", "HFE", "KFE"):
                (lo, hi), why = sweep(leg, kind, base)
                table.append((pose_name, leg, kind, lo, hi, why))
                if pose_name == "zero":
                    tl, th = P.JOINT_TARGET[kind]
                    lo_l = lo + (P.LIMIT_MARGIN if why[0] else 0)
                    hi_l = hi - (P.LIMIT_MARGIN if why[1] else 0)
                    limits[f"{leg}_{kind}"] = (max(tl, lo_l), min(th, hi_l))
    for pose_name, leg, kind, lo, hi, why in table:
        if leg not in ("LF", "LH"):
            continue
        w = lambda h: f"{h[1]}<->{h[3]}" if h else "target limit"
        pr(f"[{pose_name:5s}] {leg}_{kind}: {lo/DEG:7.1f} .. {hi/DEG:6.1f} deg "
           f"(span {(hi-lo)/DEG:5.1f})   stops: low={w(why[0])}, high={w(why[1])}")
    json.dump(limits, open(f"{OUT}/limits.json", "w"), indent=1)
    assert not collisions(M.pose(P.STAND)), "stand pose collides"

    # static torque
    pr("\n== STATIC TORQUE (stand pose, Jacobian^T F) ==")
    v = P.SERVO_VARIANTS[P.SERVO_VARIANT]
    g = 9.81
    q0 = M.pose(P.STAND)
    T = M.fk(JOINTS, q0)
    feet = {l: T[f"{l}_foot"][:3, 3] for l in P.LEGS}
    pr(f"stand height (base origin above ground): {-feet['LF'][2] + P.FOOT_R:.3f} m; "
       f"foot LF at {np.round(feet['LF']*1e3,1)} mm")
    for n_st, label in ((4, "4 feet"), (2, "trot, 2 feet"), (1, "1 foot (3x dynamic margin ~ landing)")):
        F = np.array([0, 0, tot * g / n_st])
        J = np.zeros((3, 3))
        for k, kind in enumerate(("HAA", "HFE", "KFE")):
            qq = dict(q0); qq[f"LF_{kind}"] += 1e-6
            J[:, k] = (M.fk(JOINTS, qq)["LF_foot"][:3, 3] - feet["LF"]) / 1e-6
        tau = J.T @ F
        rated = v["rated"] or v["stall"] / 3
        pr(f"{label:38s} tau[HAA,HFE,KFE] = {np.round(tau,3)} Nm   "
           f"max/rated = {np.abs(tau).max()/rated:.2f}  max/stall = {np.abs(tau).max()/v['stall']:.2f}")

    # stresses: worst case = servo STALL torque through the part, plus a
    # 3 g vertical / 1 g lateral foot load. PLA, effective section = fill.
    pr("\n== PRINTED PART STRESS (stall torque / 3g landing), PLA ==")
    st = v["stall"]
    mat = P.MATERIALS["PLA"]
    S_ = P.SERVO
    r, ta = P.R_ARM_END, P.T_ARM
    # thigh arms: knee torque shared by both arms, in-plane bending (layers in arm plane)
    s_arm = st / (2 * ta * (2 * r) ** 2 / 6)
    # thigh box: lateral foot load (HAA stall at full leg length), arms act as flanges
    d = P.ARM_S_HORN - P.ARM_S_IDLER + ta
    Ibox = 2 * (2 * r) * ta * (d / 2) ** 2
    F_lat = st / (P.THIGH_L + P.SHANK_L)
    s_box = F_lat * P.SHANK_L * (d / 2 + ta / 2) / Ibox
    # hip block top beam: torsion from HFE stall + bending from 3g vertical load at HFE offset
    tb = next(p for p in LINKS["LF_hip"].prims if p.name == "top_beam")
    bx_, bz_ = tb.size[0], tb.size[2]
    a_t = 0.29                                        # torsion coeff. for b/c ~ 4
    tau_t = st / (a_t * bx_ * bz_ ** 2)
    M_b = 3 * tot * 9.81 * abs(M.HFE_REL[1] + S_["face"])
    s_b = M_b / (bx_ * bz_ ** 2 / 6)
    s_beam = (s_b ** 2 + 3 * tau_t ** 2) ** 0.5       # von Mises
    # shank strut: tip force from knee stall, bending at boot (printed lying on its side)
    sw = P.SHANK_STRUT
    Ftip = st / P.SHANK_L
    arm = P.SHANK_L - S_["far"] - P.T_WALL
    s_sh = Ftip * arm / (sw["wy"] * sw["wx"] ** 2 / 6) / 0.6
    # fork plate: HAA stall torque in-plane, section = plate cross-section below the axis
    fp = next(p for p in LINKS["base_link"].prims if p.name == "fork_outer_F")
    s_fk = st / (P.T_FORK * fp.size[2] ** 2 / 6)
    rows = (("thigh arm, in-plane", s_arm, "yield_"), ("thigh box, lateral", s_box, "yield_"),
            ("hip top beam (vM)", s_beam, "yield_z"), ("shank strut", s_sh, "yield_"),
            ("body fork plate", s_fk, "yield_"))
    for nm, s, key in rows:
        y = mat[key]
        pr(f"{nm:22s} sigma = {s/1e6:6.2f} MPa   SF vs {'interlayer' if key=='yield_z' else 'in-layer'} "
           f"strength = {y/s:6.1f}")
    pr("Note: PLA creeps - keep continuous stress < ~10 MPa; screws only into heat-set inserts.")

    # printed material budget
    pr("\n== PRINT MATERIAL (PLA, from mass model) ==")
    g_pla = 0
    for n, l in LINKS.items():
        g = sum(p.m() for p in l.prims if p.material == "PLA")
        g_pla += g
    pr(f"PLA total ~{g_pla*1e3:.0f} g  (per leg ~{sum(p.m() for n in ('LF_hip','LF_thigh','LF_shank') for p in LINKS[n].prims if p.material=='PLA')*1e3:.0f} g, "
       f"body ~{sum(p.m() for p in LINKS['base_link'].prims if p.material=='PLA')*1e3:.0f} g)")

    # URDF consistency: independent closed-form FK vs parsed URDF
    pr("\n== URDF CHECK ==")
    import urdf_gen, xml.etree.ElementTree as ET
    xml = urdf_gen.generate(limits=limits)
    root = ET.fromstring(xml)
    pj = []
    for j in root.findall("joint"):
        o = [float(x) for x in j.find("origin").get("xyz").split()]
        ax = j.find("axis")
        a = [float(x) for x in ax.get("xyz").split()] if ax is not None else (0, 0, 0)
        pj.append(M.Joint(j.get("name"), j.get("type"), j.find("parent").get("link"),
                          j.find("child").get("link"), tuple(o), tuple(a)))
    rng = np.random.default_rng(0)
    err = 0
    for _ in range(200):
        q = {j.name: rng.uniform(-np.pi, np.pi) for j in pj if j.type == "revolute"}
        Tu = M.fk(pj, q)
        for leg, (sx, sy) in P.LEGS.items():
            Rx = M.rot((1, 0, 0), q[f"{leg}_HAA"]); Ry1 = M.rot((0, 1, 0), q[f"{leg}_HFE"])
            Ry2 = M.rot((0, 1, 0), q[f"{leg}_KFE"])
            mir = np.array([sx, sy, 1])
            p = (np.array([P.HAA["x"], P.HAA["y"], 0]) * mir
                 + Rx @ (np.array(M.HFE_REL) * mir + Ry1 @ (np.array(M.KFE_REL)
                 + Ry2 @ (np.array(M.FOOT_REL) * mir))))
            err = max(err, np.abs(Tu[f"{leg}_foot"][:3, 3] - p).max())
    n_links, n_j = len(root.findall("link")), len(root.findall("joint"))
    pr(f"links={n_links} joints={n_j} (revolute={sum(j.type=='revolute' for j in pj)}), "
       f"max FK error URDF vs closed form over 200 random poses: {err:.2e} m")
    assert err < 1e-9

    open(f"{OUT}/report.txt", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    return limits


# ---------------------------------------------------------------- renders
def prim_mesh(p):
    """Triangle soup (n,3,3) of a primitive in its link frame."""
    if p.kind == "box":
        e = np.array(p.size) / 2
        v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * e
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        tris = [[v[a], v[b], v[c]] for a, b, c, d in quads] + [[v[a], v[c], v[d]] for a, b, c, d in quads]
        return np.array(tris) + p.pos
    if p.kind == "cyl":
        r, h = p.size
        n = 24
        th = np.linspace(0, 2 * np.pi, n + 1)
        ring = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        tris = []
        for i in range(n):
            a0, a1 = ring[i], ring[i + 1]
            P0 = [[a0[0], a0[1], -h / 2], [a1[0], a1[1], -h / 2], [a1[0], a1[1], h / 2], [a0[0], a0[1], h / 2]]
            tris += [[P0[0], P0[1], P0[2]], [P0[0], P0[2], P0[3]],
                     [[0, 0, h / 2], P0[3], P0[2]], [[0, 0, -h / 2], P0[1], P0[0]]]
        t = np.array(tris)
        perm = {"z": [0, 1, 2], "x": [2, 0, 1], "y": [1, 2, 0]}[p.axis]
        return t[..., perm] + p.pos
    r = p.size[0]
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 9))
    X = np.stack([r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v), r * np.cos(v)], -1)
    tris = []
    for i in range(X.shape[0] - 1):
        for j in range(X.shape[1] - 1):
            tris += [[X[i, j], X[i + 1, j], X[i + 1, j + 1]], [X[i, j], X[i + 1, j + 1], X[i, j + 1]]]
    return np.array(tris) + p.pos


def render(q, fname, title, views=((22, -58), (0, -90), (90, -90), (0, 0))):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    T = M.fk(JOINTS, q)
    fig = plt.figure(figsize=(16, 4.6))
    names = ["iso", "side (from +y)", "top", "front (from +x)"]
    for k, (el, az) in enumerate(views):
        ax = fig.add_subplot(1, len(views), k + 1, projection="3d")
        for n, prims in SOLID.items():
            Tn = T[n]
            for p in prims:
                tri = prim_mesh(p) @ Tn[:3, :3].T + Tn[:3, 3]
                col = P.MATERIALS[p.material]["color"]
                pc = Poly3DCollection(tri, facecolor=col[:3], edgecolor="none", alpha=0.9 if n != "base_link" else 0.35)
                ax.add_collection3d(pc)
        for j in JOINTS:
            if j.type != "revolute":
                continue
            Tc = T[j.child]
            o = Tc[:3, 3]
            for i, c in enumerate("rgb"):
                d = Tc[:3, i] * 0.03
                ax.plot(*np.stack([o, o + d]).T, color=c, lw=1.2)
            a = Tc[:3, :3] @ np.array(j.axis) * 0.05
            ax.plot(*np.stack([o - a, o + a]).T, color="orange", lw=1.0, ls="--")
        o = np.zeros(3)
        for i, c in enumerate("rgb"):
            ax.plot(*np.stack([o, np.eye(3)[i] * 0.06]).T, color=c, lw=2.5)
        ax.set_xlim(-0.2, 0.2); ax.set_ylim(-0.2, 0.2); ax.set_zlim(-0.25, 0.15)
        ax.set_box_aspect((0.4, 0.4, 0.4))
        ax.view_init(el, az)
        ax.set_title(names[k], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle(title + "   (frames: x red, y green, z blue; dashed orange = joint axis)", fontsize=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
    render(M.pose({"HAA": 0, "HFE": 0, "KFE": 0}), f"{OUT}/pose_zero.png", "Zero configuration")
    render(M.pose(P.STAND), f"{OUT}/pose_stand.png", "Stand pose (HFE 0.70, KFE -1.40 rad)")
