# Documentation

0. [Workstation setup](setup-workstation.md): conda env, Isaac Sim / Isaac Lab, servo tools
1. [Conventions](conventions.md): frames, names, IDs, signs, units. Read this first.
2. [Model pipeline](model-pipeline.md): CAD → URDF → simulation and ROS
3. [Assembly](assembly.md): build order
4. [Servo setup and calibration](servo-setup.md): `mcdog-servo`
5. [Simulation and training](simulation.md): Isaac Lab
6. [Sim-to-real and system identification](sim2real.md): `mcdog-sysid`
7. [Deployment](deployment.md): Raspberry Pi 5 + ROS 2 Jazzy
8. [Web remote control](web-control.md): phone joysticks, emotes, video; [camera and SLAM recording](camera.md); [SLAM on the robot](slam.md)
9. [Safety](safety.md)
10. [IMU dropouts (open issue)](imu-issue.md): BNO055 on I2C stalls while walking, fix: UART2
11. [LiDAR shake test](lidar-shake-test.md): is the body calm enough for a 2D LiDAR? IMU recording while walking

Hardware: [BOM](../hardware/BOM.md) · [wiring](../hardware/wiring.md) · [servo map](../hardware/servo-map.md)
