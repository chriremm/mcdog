import json
import math

import numpy as np

from mcdog.web.slam import SlamFeed, fit_similarity_2d


def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_fit_recovers_scale_rotation_and_mirror():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 2))
    for mirror in (False, True):
        r = _rot(0.7) @ (np.diag([1.0, -1.0]) if mirror else np.eye(2))
        dst = 2.5 * src @ r.T + [1.0, -2.0]
        s, rr, t, rms = fit_similarity_2d(src, dst)
        assert abs(s - 2.5) < 1e-9 and rms < 1e-9
        assert np.allclose(rr, r) and np.allclose(t, [1.0, -2.0])


def test_feed_aligns_slam_to_odometry():
    odo = {"x": 0.0, "y": 0.0, "yaw": 0.0, "age": 0.0}
    feed = SlamFeed(lambda: odo)
    # the robot walks an L (1 m forward, 0.5 m left); SLAM sees it at scale 0.2, camera upside down
    # (x of the camera points left instead of right), level camera looking forward
    path = [(i * 0.05, 0.0) for i in range(21)] + [(1.0, j * 0.05) for j in range(1, 11)]
    for x, y in path:
        odo.update(x=x, y=y)
        pose = [y * 0.2, 0.0, x * 0.2, 0.0, 0.0, 0.0, 1.0]   # camera x = left (upside down), z = forward
        feed.datagram_received(json.dumps({"t": 0, "state": 2, "tracked": 100, "kf": 3, "mp": 200, "map": 0,
                                           "big": 0, "ms": 20, "pose": pose}).encode(), None)
    st = feed.status()
    assert st["aligned"] and abs(st["scale"] - 5.0) < 1e-6
    assert abs(st["x"] - 1.0) < 1e-6 and abs(st["y"] - 0.5) < 1e-6 and abs(st["yaw"]) < 1e-6
    feed.datagram_received(b'{"points_begin": 1}', None)
    feed.datagram_received(json.dumps({"points": [[0.1, -0.1, 0.2]], "last": 1, "map": 0}).encode(), None)
    pts = feed.points_floor()
    assert pts["aligned"] and np.allclose(pts["points"][0][:2], [1.0, 0.5])
