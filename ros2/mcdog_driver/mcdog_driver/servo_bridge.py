"""Servo bus <-> ROS 2.

Publishes   /joint_states            sensor_msgs/JointState  (rad, rad/s, N*m estimated)
            /diagnostics             diagnostic_msgs/DiagnosticArray (1 Hz: voltage, temperature, errors)
Subscribes  /joint_commands          sensor_msgs/JointState  (name + position targets in rad)
            /estop                   std_msgs/Bool           (latched e-stop state, transient local)
Services    ~/enable                 std_srvs/SetBool        (torque on / off)
            ~/estop                  std_srvs/SetBool        (true: E-STOP, false: release)

Safety: targets are clamped to the URDF limits; commands older than
``safety.command_timeout`` are not repeated (the servos hold the last goal);
over-temperature switches the torque off. ``virtual:=true`` runs against
simulated servos, handy for testing the whole stack on a laptop.

E-STOP: ``~/estop true`` switches the torque off here, at the last node before the servos,
so it works even when policy_node hangs. It stays latched: commands and ``~/enable true``
are refused until ``~/estop false``; after the release the torque is still off (Stand again).

Drive mode (``control.mode`` in robot.yaml, or the ``mode`` parameter):
  position  the servo firmware closes the loop on the goal position (timer at control.bus_rate)
  pwm       the servos only apply a motor duty, this node runs the controller of
            mcdog.servo.pwm (PD + back-EMF and friction feedforward, docs/sim2real.md
            #pwm-controller-on-the-pi) in its own thread at control.pwm.rate (~220 Hz: duty write
            and state read share one USB transfer), real-time priority (control.pwm.rt_priority,
            needs CAP_SYS_NICE from the unit) on control.pwm.cpu, towards the joint_commands
            extrapolated between the 50 Hz updates. Publishes /joint_states at control.bus_rate.
            A servo in PWM mode keeps its last duty when nobody writes: a bus error writes duty 0
            (with the torque off: duty 0 and torque off), three in a row switch the torque off;
            no control cycle for control.pwm.watchdog s brakes (duty 0, the gear holds the pose),
            for control.pwm.watchdog_off s switches the torque off; shutdown (also systemd
            ExecStopPost, tools/servo_safe_off.py) leaves the servos in position mode with the
            torque off. Publishes the duty on ~/duty (JointState, effort = duty -1..1).

            ~/actuator (std_msgs/Float64MultiArray), EVERY control cycle, for the actuator model /
            network (record it with ros2 bag, tools/record_actuator_data.sh):
              [t (s, monotonic), supply voltage (V, mean),
               then per joint in config order: q_target (rad), q (rad), qd (rad/s),
               duty (-1..1, positive = towards positive angles), motor current (A, magnitude only:
               the servo reports no sign)]
            The current is read in the same SYNC_READ only with control.pwm.read_current (default
            false: the longer read costs a USB frame and gives servo 11 bad checksums); else 0.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from contextlib import contextmanager

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray
from std_srvs.srv import SetBool

from mcdog.config import load_config
from mcdog.servo import Robot, ServoBus
from mcdog.servo.pwm import PwmController, PwmGains, TargetFilter
from mcdog.servo.robot import MODE_POSITION, MODE_PWM
from mcdog.servo.temperature import TemperatureFilter
from mcdog.servo.virtual import VirtualSerial, VirtualServo

# live-tunable PWM gains (ROS parameter: (PwmGains field, lowest, highest)); the limits keep a
# typo from making the joints unstable. v3 measured: kp 7 / kd 1.3 oscillates, kp <= 5.5 (docs/sim2real.md)
GAIN_PARAMS = {"pwm_kp": ("kp", 0.5, 12.0), "pwm_kd": ("kd", 0.0, 2.5), "pwm_backemf": ("backemf", 0.0, 1.0)}

# late subscribers (web app, policy_node restarted) get the current e-stop state at once
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class ServoBridge(Node):
    def __init__(self):
        super().__init__("servo_bridge")
        self.declare_parameter("config", "")
        self.declare_parameter("calibration", "")
        self.declare_parameter("port", "")
        self.declare_parameter("virtual", False)
        self.declare_parameter("rate", 0.0)
        self.declare_parameter("torque_limit", 1.0)
        self.declare_parameter("mode", "")  # position | pwm, default control.mode in robot.yaml

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cfg = load_config(p("config") or None, p("calibration") or None)
        if not self.cfg.is_calibrated and not p("virtual"):
            self.get_logger().warn(f"no calibration in {self.cfg.calibration_path} - run `mcdog-servo calibrate`")
        if p("virtual"):
            bus = ServoBus(VirtualSerial([VirtualServo(j.id) for j in self.cfg.joints]), timeout=0.01)
        else:
            bus = ServoBus(p("port") or self.cfg.bus["port"], int(self.cfg.bus["baudrate"]),
                           float(self.cfg.bus.get("timeout", 0.02)))
        self.robot = Robot(self.cfg, bus)
        self.robot.supply = None  # voltage goes to /diagnostics
        control = self.cfg.raw["control"]
        self.mode = (p("mode") or control.get("mode", "position")).lower()
        if self.mode not in ("position", "pwm"):
            raise ValueError(f"unknown drive mode {self.mode!r} (position | pwm)")
        self.pwm = self.mode == "pwm"
        self.robot.set_operating_mode(MODE_PWM if self.pwm else MODE_POSITION)
        self.robot.torque(False)
        self.robot.set_torque_limit(float(p("torque_limit")))
        self.robot.set_profile(0, 0)
        self.gains = PwmGains.from_config(control, self.robot.stall, float(self.cfg.servo["max_velocity"]))
        self.lock = threading.Lock()  # PWM mode: the bus is used from the control thread and the services
        # services waiting for the bus: the control loop yields it to them (a plain Lock is not fair: with
        # a 0.1 ms gap per cycle the e-stop never got it, 2026-11-07)
        self.bus_waiters = 0

        self.enabled = False
        self.estop = False
        self.estop_torque_off = True   # False: the torque-off write of an e-stop failed, retry
        self.targets: dict[str, float] = {}
        self.target_stamp = 0.0
        self.bus_errors = 0
        self.last_state = None
        self.temp_filter = TemperatureFilter()  # median: Present_Temperature has single glitches
        self.temperature = None
        self.safety = self.cfg.safety

        self.pub_js = self.create_publisher(JointState, "joint_states", qos_profile_sensor_data)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_subscription(JointState, "joint_commands", self.on_command, qos_profile_sensor_data)
        self.create_service(SetBool, "~/enable", self.on_enable)
        self.create_service(SetBool, "~/estop", self.on_estop)
        self.pub_estop = self.create_publisher(Bool, "/estop", LATCHED)
        self.pub_estop.publish(Bool(data=False))
        rate = float(p("rate")) or float(control["bus_rate"])
        self.create_timer(1.0, self.publish_diagnostics)
        if self.pwm:
            pw = control.get("pwm", {}) or {}
            self.pwm_rate = float(pw.get("rate", 250.0))
            self.watchdog_s = float(pw.get("watchdog", 0.05))
            self.watchdog_off_s = float(pw.get("watchdog_off", 0.5))
            self.rt_priority = int(pw.get("rt_priority", 0))
            self.rt_cpu = pw.get("cpu")
            self.profile_s = float(pw.get("profile", 0.0))   # s between timing reports, 0 = off
            self.braked = False
            names = [j.name for j in self.cfg.joints]
            self.ctrl = PwmController(self.gains, names)
            pc = control.get("pwm") or {}
            self.tfilter = TargetFilter(len(names), 1.0 / float(control.get("rate", 50)),
                                        extrapolate=bool(pc.get("extrapolate", False)))
            self.cmd_lock = threading.Lock()   # joint_commands (executor thread) vs control thread
            self.publish_period = 1.0 / rate
            self.hold: dict[str, float] = {}
            self.last_cycle = time.monotonic()
            self.loop_hz = 0.0
            self.pub_duty = self.create_publisher(JointState, "~/duty", qos_profile_sensor_data)
            self.pub_act = self.create_publisher(Float64MultiArray, "~/actuator", 50)
            self.robot.read_current = bool(pw.get("read_current", False))
            self.pub_gains = self.create_publisher(Float64MultiArray, "~/pwm_gains", LATCHED)
            for name, (field_, _, _) in GAIN_PARAMS.items():
                self.declare_parameter(name, float(getattr(self.gains, field_)))
            self.add_on_set_parameters_callback(self._on_gain_params)
            self._publish_gains()
            self.running = True
            self.thread = threading.Thread(target=self._pwm_loop, name="pwm_loop", daemon=True)
            self.watchdog = threading.Thread(target=self._pwm_watchdog, name="pwm_watchdog", daemon=True)
            self.thread.start()
            self.watchdog.start()
            g = self.gains
            self.get_logger().info(f"{len(self.cfg.joints)} servos in PWM mode: PD kp {g.kp} N*m/rad, kd {g.kd}, "
                                   f"ff_velocity {g.ff_velocity}, backemf {g.backemf}, friction {g.friction}, "
                                   f"extrapolate {self.tfilter.extrapolate}, deadband "
                                   f"{g.deadband} rad, |duty| <= {g.max_duty}, loop {self.pwm_rate:.0f} Hz, "
                                   f"joint_states {rate:.0f} Hz, torque OFF")
        else:
            self.create_timer(1.0 / rate, self.step)
            self.get_logger().info(f"{len(self.cfg.joints)} servos at {rate:.0f} Hz, torque OFF")

    # ------------------------------------------------------------------ callbacks
    @contextmanager
    def _bus(self):
        """The bus lock for a service: tells the control loop to make room, then waits for it."""
        self.bus_waiters += 1
        try:
            with self.lock:
                yield
        finally:
            self.bus_waiters -= 1

    def _on_gain_params(self, params) -> SetParametersResult:
        """pwm_kp / pwm_kd / pwm_backemf set at runtime (web app, ros2 param set): checked against
        GAIN_PARAMS, then used by the very next control cycle."""
        new = {}
        for prm in params:
            if prm.name not in GAIN_PARAMS:
                continue
            field_, lo, hi = GAIN_PARAMS[prm.name]
            try:
                v = float(prm.value)
            except (TypeError, ValueError):
                return SetParametersResult(successful=False, reason=f"{prm.name}: not a number")
            if not lo <= v <= hi:
                return SetParametersResult(successful=False, reason=f"{prm.name} {v} outside [{lo}, {hi}]")
            new[field_] = v
        if new:
            for field_, v in new.items():
                setattr(self.gains, field_, v)   # the controller holds this object: no restart needed
            g = self.gains
            self.get_logger().info(f"PWM gains set: kp {g.kp}, kd {g.kd}, backemf {g.backemf}")
            self._publish_gains()
        return SetParametersResult(successful=True)

    def _publish_gains(self) -> None:
        g = self.gains
        self.pub_gains.publish(Float64MultiArray(data=[float(g.kp), float(g.kd), float(g.backemf)]))

    def on_enable(self, req: SetBool.Request, resp: SetBool.Response):
        if req.data and self.estop:
            resp.success, resp.message = False, "E-STOP active - release it first"
            self.get_logger().warn(resp.message)
            return resp
        try:
            if self.pwm:
                with self._bus():
                    if req.data:  # hold where the joints are until the first command
                        s = self.robot.read_state(retries=2)
                        self.hold = dict(zip(s.names, s.position.tolist()))
                        with self.cmd_lock:
                            self.tfilter.reset(s.position)
                        self.ctrl.reset()
                    self.targets = {}
                    self.robot.torque_pwm(req.data)
                    self.enabled = req.data
                    self.last_cycle = time.monotonic()
            else:
                self.robot.torque(req.data)
                self.enabled = req.data
                self.targets = {}
            resp.success, resp.message = True, f"torque {'on' if req.data else 'off'}"
        except Exception as e:  # noqa: BLE001
            resp.success, resp.message = False, str(e)
        self.get_logger().info(resp.message)
        return resp

    def on_estop(self, req: SetBool.Request, resp: SetBool.Response):
        if req.data:
            self.estop_torque_off = False
            self.estop, self.enabled, self.targets = True, False, {}
            self._estop_torque_off()
            resp.message = "E-STOP: torque off" + ("" if self.estop_torque_off else " (bus error, retrying)")
            self.get_logger().error(resp.message)
        else:
            was = self.estop
            self.estop = False
            resp.message = "E-STOP released, torque stays off - Stand to continue" if was else "no E-STOP active"
            self.get_logger().warn(resp.message)
        resp.success = True
        self.pub_estop.publish(Bool(data=self.estop))
        return resp

    def _estop_torque_off(self) -> None:
        try:
            if self.pwm:
                # the control loop also does it (below): an e-stop must not wait for the bus
                with self._bus():
                    self.robot.torque_pwm(False)
            else:
                self.robot.torque(False)
            self.estop_torque_off = True
        except Exception as e:  # noqa: BLE001
            self.estop_torque_off = False
            self.get_logger().error(f"E-STOP torque off failed: {e} - retrying", throttle_duration_sec=1.0)

    def on_command(self, msg: JointState):
        if len(msg.name) != len(msg.position):
            self.get_logger().warn("joint_commands: name and position length differ", throttle_duration_sec=2.0)
            return
        self.targets.update(zip(msg.name, msg.position))
        self.target_stamp = time.monotonic()
        if self.pwm and self.enabled:
            q = np.array([self.robot.clamp(j.name, self.targets.get(j.name, self.hold.get(j.name, 0.0)))
                          for j in self.cfg.joints])
            with self.cmd_lock:
                self.tfilter.update(q, self.target_stamp)

    def step(self):
        if self.estop and not self.estop_torque_off:
            self._estop_torque_off()
        try:
            s = self.robot.read_state()
            if self.enabled and self.targets and time.monotonic() - self.target_stamp < self.safety["command_timeout"]:
                self.robot.command(self.targets)
            self.bus_errors = 0
        except Exception as e:  # noqa: BLE001
            self.bus_errors += 1
            self.get_logger().error(f"bus error: {e}", throttle_duration_sec=1.0)
            return
        self._publish_state(s)
        if self._too_hot(s):
            self.robot.torque(False)
            self.enabled = False

    def _publish_state(self, s) -> None:
        self.last_state = s
        if not self.pwm:  # PWM mode: the control loop filters every cycle (_too_hot_pwm)
            self.temperature = self.temp_filter.update(s.temperature)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = s.names
        msg.position, msg.velocity, msg.effort = s.position.tolist(), s.velocity.tolist(), s.effort.tolist()
        self.pub_js.publish(msg)

    def _too_hot(self, s) -> bool:
        temp = self.temperature
        if self.enabled and self.temp_filter.full and temp.max() >= self.safety["max_temperature"]:
            hot = [f"{n} {t:.0f} C" for n, t in zip(s.names, temp) if t >= self.safety["max_temperature"]]
            self.get_logger().error(f"over temperature on {hot} - torque OFF")
            return True
        return False

    # ------------------------------------------------------------------ PWM mode
    def _realtime(self) -> None:
        """Real-time priority and a CPU of its own for the control thread (best effort, logged).
        Seen on the robot: all processes frozen for ~0.33 s now and then; at SCHED_FIFO the
        control thread is the last one the scheduler holds back."""
        msg = []
        if self.rt_cpu is not None:
            try:
                os.sched_setaffinity(0, {int(self.rt_cpu)})
                msg.append(f"cpu {self.rt_cpu}")
            except OSError as e:
                msg.append(f"cpu {self.rt_cpu} failed ({e})")
        if self.rt_priority > 0:
            try:
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(self.rt_priority))
                msg.append(f"SCHED_FIFO {self.rt_priority}")
            except OSError as e:
                msg.append(f"SCHED_FIFO failed ({e}) - the unit needs AmbientCapabilities=CAP_SYS_NICE")
        if msg:
            self.get_logger().info("PWM control thread: " + ", ".join(msg))

    def _pwm_loop(self) -> None:
        self._realtime()
        names = [j.name for j in self.cfg.joints]
        period = 1.0 / self.pwm_rate
        next_pub, n_cycles, t_rate = 0.0, 0, time.monotonic()
        s = None
        prof = _LoopProfile(self.profile_s)
        while self.running:
            t0 = time.monotonic()
            prof.start(t0)
            with self.lock:
                prof.mark("lock")
                if self.estop and not self.estop_torque_off:   # e-stop: torque off from here at once
                    try:
                        self.robot.torque_pwm(False)
                        self.estop_torque_off = True
                    except Exception:  # noqa: BLE001 - next cycle again
                        pass
                try:
                    duty = None
                    if s is None or not self.enabled:
                        s = self.robot.read_state()
                        q_t = s.position
                    if self.enabled:
                        with self.cmd_lock:
                            if self.tfilter.q_new is None:   # no hold pose yet: hold where we are
                                self.tfilter.reset(s.position)
                            q_t, v_t = self.tfilter.target(t0)
                        q_t = np.array([self.robot.clamp(n, q) for n, q in zip(names, q_t)])
                        duty = self.ctrl.duty(q_t, v_t, s.position, s.velocity, t0)
                        prof.mark("control")
                        # the duty goes out with the next state read, in one USB transfer
                        s = self.robot.read_state(duty=dict(zip(names, duty.tolist())))
                    prof.mark("bus")
                    self.bus_errors = 0
                    self.braked = False
                except Exception as e:  # noqa: BLE001
                    self.bus_errors += 1
                    s = None
                    self.get_logger().error(f"bus error: {e}", throttle_duration_sec=1.0)
                    self._pwm_stop(off=self.bus_errors >= 3, why="3 bus errors in a row")
                    time.sleep(0.002)
                    continue
                self.last_cycle = time.monotonic()
                if self._too_hot_pwm(s) and self.enabled:
                    self._pwm_stop(off=True, why="over temperature")
            prof.mark("checks")
            n_cycles += 1
            cur = s.current if s.current is not None else np.zeros(len(names))
            d_out = duty if duty is not None else np.zeros(len(names))
            row = np.stack([q_t, s.position, s.velocity, d_out, cur], axis=1).ravel()
            if not rclpy.ok():   # shutting down: the publishers are gone, shutdown() takes over the bus
                break
            try:
                self.pub_act.publish(Float64MultiArray(data=[s.stamp, float(np.mean(s.voltage)), *row.tolist()]))
                if t0 >= next_pub:
                    next_pub = t0 + self.publish_period
                    self._publish_state(s)
                    if duty is not None:
                        m = JointState(name=names, effort=duty.tolist())
                        m.header.stamp = self.get_clock().now().to_msg()
                        self.pub_duty.publish(m)
            except Exception:  # noqa: BLE001 - RCLError "context is invalid" while ROS shuts down
                if not rclpy.ok():
                    break
                raise
            prof.mark("publish")
            if t0 - t_rate >= 5.0:
                self.loop_hz, n_cycles, t_rate = n_cycles / (t0 - t_rate), 0, t0
            # give up the bus lock for a moment; a waiting service (enable, e-stop) gets 2 ms for it
            if self.bus_waiters:
                time.sleep(0.002)
            else:
                time.sleep(max(period - (time.monotonic() - t0), 0.0001))
            prof.mark("sleep")
            line = prof.report(time.monotonic())
            if line:
                self.get_logger().info(line)

    def _too_hot_pwm(self, s) -> bool:
        temp = self.temp_filter.update(s.temperature)
        self.temperature = temp
        return bool(self.temp_filter.full and temp.max() >= self.safety["max_temperature"])

    def _pwm_stop(self, off: bool, why: str = "") -> None:
        """Bus lock held. Duty 0 always (the servo would keep the last one); ``off``: torque off too.
        With the torque off it is always duty 0 AND torque off: writing GOAL_PWM switches the
        torque of an STS3215 on, and torque on + duty 0 brakes the motor (stiff joints while the
        software says "torque off"; triggered by every bus error, 2026-11-07)."""
        try:
            if off or not self.enabled:
                self.robot.torque_pwm(False)
            else:
                self.robot.write_duty({j.name: 0.0 for j in self.cfg.joints})
        except Exception:  # noqa: BLE001
            pass
        if off and self.enabled:
            self.enabled = False
            self.get_logger().error(f"PWM: {why} - torque OFF")

    def _pwm_watchdog(self) -> None:
        """No control cycle for watchdog s: brake (duty 0 - the 1:345 gear holds the pose, a short
        stall does not drop the robot); still none after watchdog_off s: torque off."""
        while self.running:
            time.sleep(self.watchdog_s / 2)
            age = time.monotonic() - self.last_cycle
            if not self.enabled or age <= self.watchdog_s:
                continue
            self.bus_waiters += 1
            got = self.lock.acquire(timeout=0.1)
            self.bus_waiters -= 1
            if got:
                try:
                    age = time.monotonic() - self.last_cycle
                    if self.enabled and age > self.watchdog_off_s:
                        self._pwm_stop(off=True, why=f"no control cycle for {age * 1e3:.0f} ms")
                    elif self.enabled and age > self.watchdog_s and not self.braked:
                        self._pwm_stop(off=False)
                        self.braked = True
                        self.get_logger().warn(f"PWM: no control cycle for {age * 1e3:.0f} ms - braking (duty 0)")
                finally:
                    self.lock.release()

    def publish_diagnostics(self):
        s, temp = self.last_state, self.temperature
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        if s is None or temp is None:
            st = DiagnosticStatus(name="mcdog/servo_bus", level=DiagnosticStatus.ERROR, message="no data")
            arr.status.append(st)
        else:
            for i, n in enumerate(s.names):
                level, msg = DiagnosticStatus.OK, "ok"
                if temp[i] >= self.safety["max_temperature"] - 5:
                    level, msg = DiagnosticStatus.WARN, "hot"
                if s.voltage[i] <= self.safety["min_voltage"]:
                    level, msg = DiagnosticStatus.ERROR, "low voltage - charge the battery"
                err = self.robot.bus.last_errors.get(self.cfg.joint(n).id)
                if err:
                    level, msg = DiagnosticStatus.ERROR, f"servo error {err!r}"
                arr.status.append(DiagnosticStatus(
                    name=f"mcdog/servo/{n}", level=level, message=msg, hardware_id=f"sts3215-id{self.cfg.joint(n).id}",
                    values=[KeyValue(key="voltage", value=f"{s.voltage[i]:.1f}"),
                            KeyValue(key="temperature", value=f"{temp[i]:.0f}"),
                            KeyValue(key="torque_enabled", value=str(self.enabled)),
                            KeyValue(key="drive_mode", value=self.mode)]
                    + ([KeyValue(key="pwm_loop_hz", value=f"{self.loop_hz:.0f}")] if self.pwm else [])))
        self.pub_diag.publish(arr)

    def shutdown(self):
        """Duty 0 + torque off first, then position mode (the servo tools expect it). A second
        SIGINT / SIGTERM must not cut this short: they are ignored from here on (on a stop, systemd
        and ros2 launch both signal the node). tools/servo_safe_off.py runs after it anyway."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        if self.pwm:
            self.running = False
            self.thread.join(timeout=1.0)
        try:
            if self.pwm:
                self.robot.torque_pwm(False)
                self.robot.set_operating_mode(MODE_POSITION)  # the servo tools expect position mode
            self.robot.torque(False)
            self.robot.bus.close()
        except Exception:  # noqa: BLE001
            pass



class _LoopProfile:
    """Where a PWM control cycle spends its time (control.pwm.profile: report every N s)."""

    def __init__(self, every: float):
        self.every = every
        self.t = {}
        self.n = 0
        self.t_last = self.t_report = time.monotonic()
        self.worst = 0.0

    def start(self, t: float) -> None:
        if self.every > 0:
            self.worst = max(self.worst, t - self.t_cycle) if hasattr(self, "t_cycle") else 0.0
            self.t_cycle = self.t_last = t

    def mark(self, name: str) -> None:
        if self.every > 0:
            now = time.monotonic()
            self.t[name] = self.t.get(name, 0.0) + now - self.t_last
            self.t_last = now

    def report(self, now: float) -> str | None:
        if self.every <= 0:
            return None
        self.n += 1
        if now - self.t_report < self.every:
            return None
        total = sum(self.t.values())
        parts = ", ".join(f"{k} {v / self.n * 1e3:.2f}" for k, v in self.t.items())
        line = (f"PWM cycle {total / self.n * 1e3:.2f} ms ({self.n / (now - self.t_report):.0f} Hz): {parts} ms; "
                f"worst cycle {self.worst * 1e3:.1f} ms")
        self.t, self.n, self.t_report, self.worst = {}, 0, now, 0.0
        return line

def main():
    rclpy.init()
    node = ServoBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
