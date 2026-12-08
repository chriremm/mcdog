#!/bin/bash
# Build ORB-SLAM3 (mono) natively on the Pi 5 (Ubuntu 24.04) with mcdog's live program, docs/slam.md.
# Same pinned commit and patches as the Docker image on the PC. Takes ~1 h with 2 jobs; runs at low
# priority on CPUs 0-2 (CPU 3 is the servo bridge's control thread):
#   setsid nohup taskset -c 0-2 nice -n 15 ~/mcdog/slam/orbslam3/build_pi.sh > ~/slam/build.log 2>&1 &
# Result: ~/slam/ORB_SLAM3/bin/mcdog_slam
set -ex
J=${J:-2}                          # 4 GB RAM: more jobs run out of memory on the big files
ROOT=${SLAM_ROOT:-$HOME/slam}
SRC=$(cd "$(dirname "$0")" && pwd)
CXXFLAGS_FIX="-include cstdint"     # GCC 13 no longer pulls <cstdint> in by itself (Pangolin, ORB-SLAM3)
mkdir -p "$ROOT" && cd "$ROOT"

sudo -n apt-get install -y -qq build-essential cmake git pkg-config libeigen3-dev libopencv-dev libglew-dev \
  libgl1-mesa-dev libegl1-mesa-dev libepoxy-dev libboost-serialization-dev libssl-dev python3

# Pangolin: ORB-SLAM3 needs it to build, even without the viewer
if [ ! -f local/lib/cmake/Pangolin/PangolinConfig.cmake ]; then
  [ -d Pangolin ] || git clone --depth 1 -b v0.8 https://github.com/stevenlovegrove/Pangolin.git
  cmake -S Pangolin -B Pangolin/build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF \
    -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$ROOT/local" -DCMAKE_CXX_FLAGS="$CXXFLAGS_FIX"
  cmake --build Pangolin/build -j"$J"
  cmake --install Pangolin/build
fi

if [ ! -d ORB_SLAM3 ]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
  cd ORB_SLAM3
  git checkout 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
  # newer GCC: two fixes in LoopClosing.h (allocator type, a counter declared as bool)
  sed -i "s/std::pair<const KeyFrame\*, g2o::Sim3>/std::pair<KeyFrame* const, g2o::Sim3>/" include/LoopClosing.h
  sed -i "s/bool mnFullBAIdx;/int mnFullBAIdx;/" include/LoopClosing.h
  cd ..
fi
cd ORB_SLAM3
# only the library and mcdog's live program (the dataset examples are not needed); from the pristine
# file every time, so the script can run again
git checkout -q -- CMakeLists.txt
sed -i "s/-std=c++11/-std=c++17/; s/-std=c++0x/-std=c++17/" CMakeLists.txt
python3 - "$SRC" <<'PY'
import sys
src = sys.argv[1]
p = "CMakeLists.txt"; s = open(p).read()
i = s.index("# Build examples")
s = s[:i] + f"""# Build examples (mcdog: only the live program)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${{PROJECT_SOURCE_DIR}}/bin)
add_executable(mcdog_slam {src}/mcdog_slam.cc)
target_link_libraries(mcdog_slam ${{PROJECT_NAME}})
"""
open(p, "w").write(s)
PY
for d in DBoW2 g2o Sophus; do
  [ -d Thirdparty/$d/build ] || cmake -S Thirdparty/$d -B Thirdparty/$d/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF \
    -DCMAKE_CXX_FLAGS="$CXXFLAGS_FIX"
  cmake --build Thirdparty/$d/build -j"$J"
done
[ -f Vocabulary/ORBvoc.txt ] || (cd Vocabulary && tar -xf ORBvoc.txt.tar.gz)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROOT/local" -DCMAKE_CXX_FLAGS="$CXXFLAGS_FIX"
cmake --build build -j"$J"
echo "BUILD_DONE: $ROOT/ORB_SLAM3/bin/mcdog_slam"
