"""
Single source of truth for the quadruped  (v1: minimal, large range of motion,
all load-bearing parts FDM-printed in PLA, every servo supported on BOTH sides).

UNITS: SI everywhere (m, kg, rad, N, Pa). Comments give mm.

COORDINATE CONVENTIONS (REP-103 / REP-105; URDF, ROS, MuJoCo, Isaac):
  base_link : origin at the centre of the body tray box.
              +x forward, +y left, +z up.
  Every link frame is PARALLEL to base_link at the zero configuration
  -> every <joint><origin rpy="0 0 0">, only xyz offsets.
  Each child link frame lies ON its joint axis, in the MID-PLANE of the servo
  case (halfway between horn face and back face). Because the servo sits in
  a symmetric fork, the mid-plane is also the symmetry plane of the clevis:
  left/right and front/hind parts are exact mirror images.

  Joints per leg (LF, RF, LH, RH = left/right, front/hind):
    <leg>_HAA  hip ab/adduction   axis +x
    <leg>_HFE  hip flexion        axis +y
    <leg>_KFE  knee flexion       axis +y
  Same axis vector on all legs -> same command = same rotation in base
  coordinates:  +HFE swings the foot backward, +KFE swings the shank
  backward, +HAA rolls the leg counter-clockwise seen from behind.
  Zero configuration: all legs straight down.
  Servo sign mapping (shaft direction vs URDF axis) in SERVO_SIGN.

DUAL-SIDED SUPPORT ("beide Flanschseiten"):
  STS3215 is a dual-axis servo: output horn on the front, passive idler
  disc on the back, coaxial. Every joint is a clevis: the two arms of the
  driven part are bolted to horn AND idler disc; the servo case belongs to
  the other part.
    HAA: body fork (horn + idler)        <- case on hip block
    HFE: thigh arms (horn + idler)       <- case on hip block
    KFE: thigh arms (horn + idler)       <- case on shank
  -> the thigh is a closed box: two arms + a web, carrying 4 servo flanges.
"""
from math import pi

MM = 1e-3

# ---------------------------------------------------------------------------
# Actuator: Feetech STS3215 - MEASURED from the vendor STEP
# (servo-motor_sts3215-v10.step, copied to vendor/sts3215.step)
#
# SERVO FRAME (used everywhere below):  origin on the shaft axis in the case
# mid-plane;  s = along the shaft toward the horn (front),  u = along the case
# length toward the FAR end,  v = s x u.
# Vendor STEP -> servo frame:  p_servo = Rz(180deg) * (p_step - (12.5, 0, 0)).
# ---------------------------------------------------------------------------
SERVO = dict(
    L=45.4 * MM, W=24.8 * MM,
    near=10.2 * MM,           # shaft axis -> near end
    far=35.2 * MM,            # shaft axis -> far end
    face=15.9 * MM,           # main front/back case faces at s = +-15.9 (14.4 next to the shaft)
    mass_case=0.047,          # 55 g total incl. horn + idler
    disc_mass=0.004,
    horn_r=10.0 * MM, horn_s=(14.7 * MM, 18.7 * MM),       # front disc horn
    idler_r=10.0 * MM, idler_s=(-17.7 * MM, -14.6 * MM),   # back idler disc
    horn_pcd=14.0 * MM,       # 4x M3 (tapped 2.5) at +-45 deg on both discs
    screw_head=(2.8 * MM, 21.07 * MM),   # horn centre screw: radius, top s
    # mounting holes (blind, d1.5 -> M2 self-tapping), (u, v) in servo frame
    holes_front=[(8.3 * MM, 10.25 * MM), (8.3 * MM, -10.25 * MM), (28.95 * MM, 10.25 * MM), (28.95 * MM, -10.25 * MM)],
    holes_back=[(8.3 * MM, 10.25 * MM), (8.3 * MM, -10.25 * MM), (32.85 * MM, 10.25 * MM), (32.85 * MM, -10.25 * MM)],
    # raised areas on the faces (u0, u1, v_half, s_top) and the CABLE CONNECTORS
    bump_front=(8.4 * MM, 35.2 * MM, 7.6 * MM, 17.0 * MM),
    bump_back=(19.4 * MM, 30.4 * MM, 9.7 * MM, -17.7 * MM),
    connector=(11.55 * MM, 16.55 * MM, 10.05 * MM, -21.04 * MM),   # sticks 5 mm out of the BACK face
)
# Clevis arm faces in the servo frame. The idler side needs room for the two
# cable plugs (out to s = -21) plus the cable bend -> arm on a 9.8 mm standoff.
ARM_S_HORN = 21.0 * MM
ARM_S_IDLER = -27.5 * MM
CRADLE_T = 3.0 * MM           # printed plate on the servo front face / back pad
CRADLE_U0 = 5.0 * MM          # cradle plate starts this far from the shaft
DISC_CUT_R = 11.0 * MM        # clearance around the rotating discs
GAP = 0.3 * MM

SERVO_VARIANTS = {
    "C001_7V4": dict(stall=19.5 * 0.0980665, rated=6.5 * 0.0980665,
                     vel=(pi / 3) / 0.238, voltage=7.4),     # 0.238 s/60deg @6V
    "C018_12V": dict(stall=30.0 * 0.0980665, rated=None,
                     vel=(pi / 3) / 0.238, voltage=12.0),    # speed unconfirmed -> conservative
}
SERVO_VARIANT = "C018_12V"

# ---------------------------------------------------------------------------
# Materials. fill = effective solid fraction of the printed part
# (thin parts with 4 perimeters are almost solid; blocks less so).
# ---------------------------------------------------------------------------
MATERIALS = {
    "PLA": dict(rho=1240, fill=0.85, E=3.5e9, nu=0.36, yield_=50e6,
                yield_z=20e6,             # across layer lines (approx. 40 %)
                glass_transition=60.0,    # degC - keep away from hot servo cases, avoid creep
                color=(0.15, 0.35, 0.65, 1.0),
                note="structural FDM: 0.4 mm nozzle, 0.2 mm layers, 4 perimeters, "
                     "5 top/bottom, 30 % gyroid. Brittle + creeps: no thin snap features, "
                     "screws into heat-set inserts, not into plastic."),
    "TPU95A": dict(rho=1210, fill=1.0, E=0.026e9, nu=0.48, yield_=None, yield_z=None,
                   color=(0.10, 0.10, 0.10, 1.0), note="feet, 100 % infill"),
    "SERVO": dict(rho=None, fill=1.0, E=None, nu=None, yield_=None, yield_z=None,
                  color=(0.08, 0.08, 0.08, 1.0), note="lumped 55 g over case volume"),
    "ALU_DISC": dict(rho=None, fill=1.0, E=None, nu=None, yield_=None, yield_z=None,
                     color=(0.75, 0.77, 0.80, 1.0), note="servo horn / idler disc"),
    "LUMPED": dict(rho=None, fill=1.0, E=None, nu=None, yield_=None, yield_z=None,
                   color=(0.55, 0.20, 0.20, 1.0), note="battery, electronics, screws"),
}
CONTACT = dict(mu=0.9, restitution=0.0, kp=2e4, kd=50.0)   # TPU foot on floor

# Wall / plate thicknesses of printed parts
T_FORK = 6.0 * MM        # body fork plates (HAA)
T_ARM = 5.0 * MM         # thigh arms
T_WALL = 5.0 * MM        # cradle cheeks / far walls (room for M2 heat-set inserts)
T_BEAM = 10.0 * MM       # hip-block top beam (weakest part: carries the whole leg)
R_ARM_END = 14.0 * MM    # rounded arm end around a servo axis (holds disc pattern)
ARM_W_MID = 20.0 * MM    # thigh arm width between the rounded ends
CLEARANCE = 1.5 * MM     # min. gap counted as collision-free in the sweep
LIMIT_MARGIN = 5 * pi / 180

# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------
BODY = dict(
    x_half=85.0 * MM,        # tray outer end face (= inner fork plate outer face)
    y_half=50.0 * MM,
    z_min=-20.0 * MM,
    z_max=26.0 * MM,
    wall=2.0 * MM,
    battery=dict(mass=0.120, size=(75 * MM, 35 * MM, 25 * MM), pos=(0, 0, -6 * MM)),   # 3S 1300 mAh
    electronics=dict(mass=0.060, size=(80 * MM, 60 * MM, 12 * MM), pos=(0, 0, 16 * MM)),
    wiring=dict(mass=0.040),
)
SPINE = dict(wy=12 * MM, wz=24 * MM)   # central bridge joining inner and outer fork plates

# HAA: axis along x, case on the HIP, horn+idler bolted to the body fork.
# Horn points INWARD (tray end wall = horn-side arm), idler + cable plugs face
# outward (outer fork plate on the long standoff). Case length along y with the
# FAR end pointing toward the spine -> leg stays close to the HAA axis.
HAA = dict(x=BODY["x_half"] + ARM_S_HORN, y=52.0 * MM, z=0.0)   # y: HAA U-frame sweep clears the spine
# HFE: axis along y, case on the hip block, far end UP, horn INWARD.
# Inner (horn-side) thigh arm must clear the HAA case near end:
HFE_Y = HAA["y"] + SERVO["near"] + 2 * CLEARANCE + ARM_S_HORN + T_ARM
HFE_X = HAA["x"]
HFE_Z = -20.0 * MM

THIGH_L = 100.0 * MM      # HFE -> KFE
SHANK_L = 100.0 * MM      # KFE -> foot sphere centre
FOOT_R = 12.0 * MM
SHANK_STRUT = dict(wx=18 * MM, wy=24 * MM)

HARDWARE_PER_JOINT = 0.008   # M3/M2 screws, inserts per joint

CASE_HOLE_D = 2.2 * MM       # M2 clearance (servo face holes)
CASE_CSK_D = 4.2 * MM        # M2 countersink in the 3 mm cradle plate
HORN_HOLE_D = 3.2 * MM       # M3 clearance (disc bolts)
HORN_CENTER_D = 7.0 * MM     # access to horn centre screw / idler retaining screw

LEGS = {"LF": (+1, +1), "RF": (+1, -1), "LH": (-1, +1), "RH": (-1, -1)}
# All horns point INWARD: HAA horn -x on front legs, +x on hind; HFE/KFE horns
# -y on left legs, +y on right.  q_servo = SERVO_SIGN * q_urdf + offset
SERVO_SIGN = {leg: {"HAA": -sx, "HFE": -sy, "KFE": -sy} for leg, (sx, sy) in LEGS.items()}

JOINT_TARGET = {"HAA": (-pi / 2, pi / 2), "HFE": (-pi, pi), "KFE": (-pi, pi)}
STAND = {"HAA": 0.0, "HFE": 0.70, "KFE": -1.40}
