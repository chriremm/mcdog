import numpy as np
import yaml

from mcdog.config import expand_pose, load_config
from mcdog.policy import DeploySpec, ObservationBuilder, RobotObservation, projected_gravity, quat_to_matrix


def test_config_loads_with_urdf_limits():
    cfg = load_config()
    assert len(cfg.joints) == 12
    assert cfg.ids == list(range(1, 13))
    kfe = cfg.joint("LF_KFE")
    assert kfe.lower < -2.0 and kfe.upper > 2.0  # from the URDF, not the defaults
    assert set(cfg.pose("stand")) == set(cfg.joint_names)


def test_expand_pose_full_name_wins():
    p = expand_pose({"HAA": 0.0, "HFE": 0.5, "KFE": -1.0, "LF_KFE": -1.2}, ["LF_KFE", "RF_KFE"])
    assert p == {"LF_KFE": -1.2, "RF_KFE": -1.0}


def test_projected_gravity_level_and_tilted():
    assert np.allclose(projected_gravity(np.eye(3)), [0, 0, -1])
    # pitched nose-down by 90 deg about +y: gravity points along +x of the base... check sign
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    assert np.allclose(projected_gravity(R), [1, 0, 0], atol=1e-9)
    assert np.allclose(quat_to_matrix([1, 0, 0, 0]), np.eye(3))


def test_observation_builder(tmp_path):
    names = load_config().joint_names
    spec = {
        "joint_names": names,
        "default_joint_pos": [0.1] * 12,
        "action_scale": 0.25,
        "control_dt": 0.02,
        "observations": [
            {"name": "base_ang_vel", "dim": 3},
            {"name": "projected_gravity", "dim": 3},
            {"name": "velocity_commands", "dim": 3},
            {"name": "joint_pos", "dim": 12},
            {"name": "joint_vel", "dim": 12, "scale": 0.05},
            {"name": "actions", "dim": 12},
        ],
    }
    p = tmp_path / "deploy.yaml"
    p.write_text(yaml.safe_dump(spec))
    s = DeploySpec.load(p)
    b = ObservationBuilder(s)
    o = RobotObservation(np.zeros(3), np.eye(3), dict.fromkeys(names, 0.1), dict.fromkeys(names, 2.0),
                         np.array([0.3, 0, 0]))
    obs = b.build(o)
    assert obs.shape == (s.obs_dim,) == (45,)
    assert np.allclose(obs[9:21], 0) and np.allclose(obs[21:33], 0.1)
    t = b.targets(np.ones(12))
    assert np.isclose(t[names[0]], 0.35)


def test_action_filter_low_passes_targets_and_resets():
    import numpy as np

    from mcdog.config import load_config
    from mcdog.policy import DeploySpec, ObservationBuilder, ObsTerm

    cfg = load_config()
    names = cfg.joint_names
    default = np.array([cfg.pose("stand")[n] for n in names], dtype=np.float32)
    spec = DeploySpec(names, default, 0.25, [ObsTerm("joint_pos", 12), ObsTerm("actions", 12)], 0.02,
                      action_filter=0.5)
    b = ObservationBuilder(spec)
    q1 = np.array(list(b.targets(np.ones(12)).values()))
    assert np.allclose(q1, default + 0.125)                 # half way to default + 0.25
    q2 = np.array(list(b.targets(np.ones(12)).values()))
    assert np.allclose(q2, default + 0.1875)
    assert np.allclose(b.last_action, 1.0)                  # the observation keeps the raw action
    b.reset()
    assert np.allclose(b.filtered, default) and np.allclose(b.last_action, 0.0)
    plain = ObservationBuilder(DeploySpec(names, default, 0.25, spec.obs_terms, 0.02))
    assert np.allclose(np.array(list(plain.targets(np.ones(12)).values())), default + 0.25)
