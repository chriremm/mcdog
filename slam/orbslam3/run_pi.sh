#!/bin/bash
# Live SLAM on the robot (docs/slam.md): ORB-SLAM3 mono on the camera service's stream.
#   ~/mcdog/slam/orbslam3/run_pi.sh [fps=20]          Ctrl-C ends it and saves the run
# Output in ~/slam_runs/<time>/ (frames.csv, CameraTrajectory_euroc.txt, mappoints.txt), live poses as
# JSON lines over UDP to 127.0.0.1:9870. CPUs 0-2 only (CPU 3: servo bridge control thread).
set -e
FPS=${1:-20}
ROOT=${SLAM_ROOT:-$HOME/slam}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HOME/slam_runs/$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p "$OUT"
T=$ROOT/ORB_SLAM3
export LD_LIBRARY_PATH=$ROOT/local/lib:$T/lib:$T/Thirdparty/DBoW2/lib:$T/Thirdparty/g2o/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "run: $OUT"
exec taskset -c 0-2 nice -n 5 "$ROOT/ORB_SLAM3/bin/mcdog_slam" "$ROOT/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  "$HERE/fisheye_640x480.yaml" "http://127.0.0.1:8081/stream.mjpg?fps=$FPS" "$OUT"
