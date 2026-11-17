#!/usr/bin/env python3
"""ros2 bags from tools/actuator_excite.py -> one npz per bag (run with a ROS 2 Python).

    python sysid/actuator/extract_bags.py logs/actuator_data/actuator_* -o logs/actuator_data/npz

npz keys: t (s), volt (V), q_target, q, qd, duty, current (N x 12, current = magnitude in A),
joint_names, phase (air | stand | walk | updown).
"""
import argparse
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import Float64MultiArray

NAMES = "LF_HAA LF_HFE LF_KFE RF_HAA RF_HFE RF_KFE LH_HAA LH_HFE LH_KFE RH_HAA RH_HFE RH_KFE".split()


def read(uri: Path) -> np.ndarray:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(uri), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/servo_bridge/actuator"]))
    rows = []
    while r.has_next():
        _, data, _ = r.read_next()
        rows.append(deserialize_message(data, Float64MultiArray).data)
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for b in args.bags:
        if b.name.startswith("broken"):
            continue
        a = read(b)
        j = a[:, 2:].reshape(len(a), 12, 5)
        phase = b.name.rsplit("_", 1)[-1]
        np.savez_compressed(args.out / f"{b.name}.npz", t=a[:, 0], volt=a[:, 1], q_target=j[:, :, 0], q=j[:, :, 1],
                            qd=j[:, :, 2], duty=j[:, :, 3], current=j[:, :, 4], joint_names=np.array(NAMES),
                            phase=phase)
        print(f"{b.name}: {len(a)} samples")


if __name__ == "__main__":
    main()
