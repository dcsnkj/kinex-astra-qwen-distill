"""Kinex-compatible device layer on top of real LIBERO (robosuite 1.5.2).

Reproduces the teacher's semantics, verified against the Astra traces:
  * `world` frame origin = robot base position  (local_world = teacher_world + base_pos)
  * `flange` = robot0_link7 ... actually gripper0_right_eef mount; teacher "flange" pose
    equals robosuite `robot0_eef_pos` +tcp offset chain. We expose:
        tcp     = grip site position (obs robot0_eef_pos)
        flange  = tcp - R_tcp @ [0,0,0.097]
  * gripper: +1 closes, -1 opens, 0 holds; aperture in metres (max 0.079)
  * `wait(duration_s)` advances the sim at 20 Hz (native action frames)
  * arm/`write` submits joint buffers; steppy semantics for distillation fidelity
"""
import numpy as np
import robosuite.utils.transform_utils as T
from scipy.spatial.transform import Rotation, Slerp

TCP_OFFSET = np.array([0.0, 0.0, 0.097])   # flange -> tcp, in flange frame
CTRL_FREQ = 20
OUT_MAX_POS = 0.05      # OSC_POSE output_max for position (metres per frame)
OPERATE_Z = 0.0


def quat_error(q_cur, q_tgt):
    """Small-angle rotation vector (world) taking q_cur -> q_tgt, xyzw."""
    a = Rotation.from_quat(q_cur)
    b = Rotation.from_quat(q_tgt)
    return (b * a.inv()).as_rotvec()


class KinexLibero:
    """Device API (arm/gripper/camera/world) wrapping a LIBERO OffScreenRenderEnv."""

    # Measured on task02/01 (alphabet soup): the teacher's xyz are correct in
    # xy (its grasp target (-0.102,-0.158) is within 7 mm of the can at
    # (-0.100,-0.152)) but the Kinex TCP frame sits ~8 cm HIGHER than this
    # harness's. Sweep (test_z_offset.py) on the teacher's own 14 programs:
    #   dz  0.000/-0.02/-0.04/-0.05/-0.06 -> success=False, objects move 0.000
    #   dz -0.070                         -> alphabet moves 0.455, still False
    #   dz -0.080                         -> success=True, used=403
    #   dz -0.100                         -> success=True, used=401
    # This is a constant robot-frame calibration, NOT a change to the teacher's
    # policy: every xyz the teacher emitted is preserved verbatim.
    FRAME_OFFSET_Z = -0.08

    def __init__(self, env, task_instruction="", budget=600, init_state=None):
        self.env = env
        self.instruction = task_instruction
        self.budget = budget
        self.used = 0
        self.terminated = False
        self.obs = None
        self.last_grip = 0.0
        self.frame_offset = np.array([0.0, 0.0, self.FRAME_OFFSET_Z])
        self._cum_actions = 0
        self._pending_arm_buffer = None
        self._pending_grip = None
        self.init_state = init_state
        self.reset(init_state)

    # ---------------- lifecycle ----------------
    def reset(self, init_state=None):
        if init_state is not None:
            self.obs = self.env.reset()
            self.env.set_init_state(init_state)
            self.obs = self.env.env._get_observations()
            # LIBERO's init states place objects slightly ABOVE the table: measured
            # on libero_spatial task 2, akita_black_bowl_1 sits at z=0.970 right
            # after set_init_state and settles to z=0.898 within 5 zero-action
            # steps.  Replaying before that settle makes every grasp miss (the
            # object drops ~7 cm during the approach) and every "moved" statistic
            # meaningless, so advance the sim to rest first - exactly what the
            # teacher's environment had already done before its first call.
            self.settle()
        else:
            self.obs = self.env.reset()
            self.settle()
        self.used = 0
        self.terminated = False
        self.last_grip = 0.0
        self._pending_arm_buffer = None
        self._pending_grip = None
        return self.obs

    def settle(self, max_steps=40, vel_tol=1e-3, min_steps=5):
        """Advance with zero actions until object/robot velocities vanish."""
        act = np.zeros(7)
        for i in range(max_steps):
            self.obs, _, _, _ = self.env.step(act)
            rob = self.env.env.robots[0]
            vmax = float(np.max(np.abs(np.asarray(rob._joint_velocities, float)))) \
                if hasattr(rob, "_joint_velocities") else 0.0
            if i + 1 >= min_steps and vmax < vel_tol:
                break
        return self.obs

    # ---------------- geometry ----------------
    @property
    def base_pos(self):
        return np.array(self.env.env.robots[0].base_pos, dtype=float)

    def tcp_pos(self):
        return np.array(self.obs["robot0_eef_pos"], dtype=float)

    def tcp_quat(self):
        return np.array(self.obs["robot0_eef_quat"], dtype=float)

    def flange_pose(self):
        """Teacher 'flange' = tcp - R @ [0,0,0.097] (world frame)."""
        p = self.tcp_pos(); q = self.tcp_quat()
        R = Rotation.from_quat(q)
        return np.concatenate([p - R.apply(TCP_OFFSET), q])

    def aperture(self):
        qp = np.array(self.obs["robot0_gripper_qpos"], dtype=float)
        # aperture_m ~ 2 * finger qpos (each finger moves half the opening)
        return float(qp[0] - qp[1])

    def world_to_teacher(self, p):
        return np.asarray(p, dtype=float) - self.frame_offset

    def teacher_to_world(self, p):
        return np.asarray(p, dtype=float) + self.frame_offset

    # ---------------- device ops ----------------
    def read_arm(self):
        rob = self.env.env.robots[0]
        return {
            "positions": np.array(rob._joint_positions, dtype=float).tolist(),
            "velocities": np.array(getattr(rob, "_joint_velocities", np.zeros(7))).tolist(),
            "faults": [],
            "timestamp": self.used / CTRL_FREQ,
        }

    def read_gripper(self):
        return {"aperture_m": self.aperture(), "faults": [], "timestamp": self.used / CTRL_FREQ}

    def read_camera(self, which):
        key = "agentview_image" if which == "camera" else "robot0_eye_in_hand_image"
        return self.obs[key]

    def _step(self, act, advance=True):
        act = np.asarray(act, dtype=float).reshape(7)
        if self.terminated:
            return 0.0, True
        try:
            o, r, done, info = self.env.step(act)
        except ValueError as e:
            # LIBERO raises "executing action in terminated episode" once its own
            # time limit trips; treat it as termination instead of crashing.
            if "terminated" in str(e).lower():
                self.terminated = True
                return 0.0, True
            raise
        self.obs = o
        if advance:
            self.used += 1
        if done:
            self.terminated = True
        return r, done

    def _delta_to(self, target_tcp, grip=None, steps=1, max_delta=0.05):
        """Move toward target_tcp using OSC_POSE deltas.

        OSC_POSE takes NORMALISED input in [-1,1] mapping to output_max = 0.05 m
        per frame, so metres must be divided by 0.05 before being sent.
        """
        for _ in range(steps):
            cur = self.tcp_pos()
            err = np.asarray(target_tcp, dtype=float) - cur
            dpos = np.clip(err, -max_delta, max_delta)
            norm = np.clip(dpos / OUT_MAX_POS, -1.0, 1.0)   # metres -> controller input
            g = self.last_grip if grip is None else float(grip)
            act = np.concatenate([norm, np.zeros(3), [g]])
            self._step(act)
            if grip is not None:
                self.last_grip = float(grip)
            if self.terminated:
                break
        return self.tcp_pos()

    def move_to(self, world_xyz, seconds=1.0, grip=None, hold=0.0, quat=None):
        """Teacher `move(xyz, seconds, quat, grip)`: linear path over `seconds` seconds."""
        n = max(2, int(round(seconds * CTRL_FREQ)))
        start = self.tcp_pos()
        goal = self.teacher_to_world(np.asarray(world_xyz, dtype=float))
        for i in range(1, n + 1):
            t = i / n
            p = (1 - t) * start + t * goal
            self._delta_to(p, grip=grip, steps=1)
            if self.terminated:
                break
        if hold > 0:
            self.wait(hold, grip=grip)
        return self.tcp_pos()

    _given_in_teacher_frame = True

    def wait(self, duration_s, grip=None):
        n = max(1, int(round(duration_s * CTRL_FREQ)))
        for _ in range(n):
            act = np.concatenate([np.zeros(3), np.zeros(3),
                                  [self.last_grip if grip is None else float(grip)]])
            self._step(act)
            if self.terminated:
                break
        return self.tcp_pos()

    def servo(self, pose, speed=0.5):
        """Teacher `servo(device='arm', pose=[x,y,z,qw,qx,qy,qz], speedFraction=s)`.

        Direct absolute move: we drive the TCP toward `pose[:3]` and then match
        orientation by rotating toward the target quaternion with small deltas.
        `speed` scales how many frames we allow (lower = slower/shorter steps).
        """
        target_p = np.asarray(pose[:3], dtype=float)
        target_q = np.asarray(pose[3:7], dtype=float) if len(pose) >= 7 else None
        # position first
        for _ in range(30):
            err = target_p - self.tcp_pos()
            if np.linalg.norm(err) < 0.006:
                break
            d = np.clip(err, -OUT_MAX_POS, OUT_MAX_POS) / OUT_MAX_POS
            act = np.concatenate([np.clip(d, -1, 1), np.zeros(3), [self.last_grip]])
            self._step(act)
            if self.terminated:
                return self.tcp_pos()
        # orientation
        if target_q is not None:
            for _ in range(12):
                cur_q = self.tcp_quat()
                dq = quat_error(cur_q, target_q)
                if np.linalg.norm(dq) < 0.02:
                    break
                rot = np.clip(dq, -0.3, 0.3) / 0.5
                act = np.concatenate([np.zeros(3), np.clip(rot, -1, 1), [self.last_grip]])
                self._step(act)
                if self.terminated:
                    break
        return self.tcp_pos()

    def servo_pose(self, flange_pose7, duration_s=None, max_velocity=0.7, tol=0.005,
                   grip=None, max_steps=400, frame="flange", speed_fraction=None):
        """Teacher `move()` / `call('servo', pose=...)` replayed as a timed servo.

        `speed_fraction` (the helper's `speed=` / servo's `speedFraction=`) caps the
        Cartesian speed: OSC_POSE maps input 1.0 to output_max = 0.05 m/frame at
        20 Hz, i.e. 1.0 m/s, so a fraction f allows at most f*1.0 m/s.  Without it
        every approach runs at full speed and BOWLS THE OBJECT OVER before the
        gripper can close - which is exactly what made grasps fail even though the
        clamp itself worked.

        `frame`: 'flange' means pose[:3] is the flange; 'tcp' means it is the TCP.
        """
        pose = np.asarray(flange_pose7, dtype=float)
        tgt = pose[:3]
        q_t = np.asarray(pose[3:7] if len(pose) >= 7 else self.tcp_quat(), dtype=float)
        R_t = Rotation.from_quat(q_t)
        target_tcp = tgt + R_t.apply(TCP_OFFSET) if frame == "flange" else tgt

        # per-frame position step cap (metres)
        if speed_fraction:
            step_cap = float(np.clip(speed_fraction, 0.05, 1.0)) * OUT_MAX_POS
        else:
            step_cap = OUT_MAX_POS

        if duration_s and duration_s > 0:
            n = max(2, int(round(duration_s * CTRL_FREQ)))
        else:
            dist = float(np.linalg.norm(target_tcp - self.tcp_pos()))
            v = max(float(max_velocity or 0.7), 1e-3)
            n = max(2, int(round(dist / v * CTRL_FREQ)))
        n = min(n, max_steps)

        for _ in range(n):
            err = target_tcp - self.tcp_pos()
            dang = quat_error(self.tcp_quat(), q_t)
            g = self.last_grip if grip is None else float(grip)
            if np.linalg.norm(err) < tol and np.linalg.norm(dang) < 0.03:
                act = np.concatenate([np.zeros(3), np.zeros(3), [g]])
            else:
                dpos = np.clip(err, -step_cap, step_cap) / OUT_MAX_POS
                drot = np.clip(dang, -0.3, 0.3) / 0.5
                act = np.concatenate([np.clip(dpos, -1, 1), np.clip(drot, -1, 1), [g]])
            self._step(act)
            if self.terminated:
                break

        # The real servo GUARANTEES arrival (its result reports position_error_m),
        # so a planned duration that runs out before the TCP reaches the target must
        # not silently end the move: keep closing the remaining error.  Without this
        # the arm halts short, the gripper closes on empty air, and grasps fail even
        # though every waypoint was "executed".
        if not self.terminated:
            for _ in range(60):
                err = target_tcp - self.tcp_pos()
                dang = quat_error(self.tcp_quat(), q_t)
                if np.linalg.norm(err) < tol and np.linalg.norm(dang) < 0.03:
                    break
                dpos = np.clip(err, -step_cap, step_cap) / OUT_MAX_POS
                drot = np.clip(dang, -0.3, 0.3) / 0.5
                g = self.last_grip if grip is None else float(grip)
                act = np.concatenate([np.clip(dpos, -1, 1), np.clip(drot, -1, 1), [g]])
                self._step(act)
                if self.terminated:
                    break
        return self.tcp_pos()

    def grip(self, value, seconds=0.5):
        n = max(1, int(round(seconds * CTRL_FREQ)))
        for _ in range(n):
            act = np.concatenate([np.zeros(3), np.zeros(3), [float(value)]])
            self._step(act)
            if self.terminated:
                break
        self.last_grip = float(value)
        return self.aperture()

    # ---------------- task ----------------
    def check_success(self):
        try:
            return bool(self.env.check_success())
        except Exception:
            return False

    def render_pair(self):
        return {
            "camera": self.obs["agentview_image"],
            "camera_wrist": self.obs["robot0_eye_in_hand_image"],
        }

    def world_xyz_of(self, body):
        return np.array(self.env.env.sim.data.get_body_xpos(body), dtype=float)
