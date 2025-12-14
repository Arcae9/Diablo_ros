import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from sensor_msgs.msg import LaserScan
from sensor_msgs.msg import Imu
from std_srvs.srv import Empty
from std_msgs.msg import Float64
import subprocess
import shutil

import time


class GazeboBalanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        # ----------- ROS INIT -----------
        try:
            rclpy.init()
        except Exception:
            pass

        self.node = Node("sb3_gazebo_env_lidar")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        # ----------- SUBSCRIBERS ----------
        self.lidar_sub = self.node.create_subscription(
            LaserScan, "/lidar", self.lidar_callback, 10
        )
        self.imu_sub = self.node.create_subscription(
            Imu, "/imu", self.imu_callback, 10
        )

        # ----------- PUBLISHERS ----------
        self.effort_pub = self.node.create_publisher(
            Float64, "/effort_cmd", 10
        )

        # ----------- SERVICES -----------
        self.reset_sim = self.node.create_client(Empty, "/reset_simulation")

        # Wait for service
        while not self.reset_sim.wait_for_service(timeout_sec=1.0):
            print("[ENV] Waiting for /reset_simulation service...")

        # ----------- INTERNAL STATE ----------
        self.lidar_height = 0.0
        self.pitch = 0.0
        self.max_motor_effort = 1.0

        self.last_action = 0.0

        # ----------- ACTION SPACE ----------
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )

        # ---------- OBSERVATION SPACE ----------
        # obs = [height, pitch, last_action]
        self.observation_space = spaces.Box(
            low=np.array([-2.0, -2.0, -1.0], dtype=np.float32),
            high=np.array([2.0, 2.0, 1.0], dtype=np.float32)
        )

    # =======================================================================
    # -------------------------  ROS CALLBACKS  ------------------------------
    # =======================================================================

    def lidar_callback(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)

        # Replace inf with max_range
        cleaned = np.where(np.isinf(ranges), msg.range_max, ranges)

        # Height = min ray (downward facing lidar)
        self.lidar_height = float(np.min(cleaned))

    def imu_callback(self, msg: Imu):
        # Orientation → pitch extraction (simple approximation)
        # Convert quaternion to pitch
        q = msg.orientation
        # pitch formula
        sinp = 2 * (q.w * q.y - q.z * q.x)
        if abs(sinp) >= 1:
            self.pitch = np.sign(sinp) * (np.pi / 2)
        else:
            self.pitch = np.arcsin(sinp)

    # =======================================================================
    # ----------------------  GYM API: RESET()  ------------------------------
    # =======================================================================
    # ---- helper to try calling ignition CLI reset ----
        # ---- helper to try calling ROS reset services ----
    def _try_ros_reset(self):
        # Try Empty reset
        try:
            if self.reset_client_empty is not None:
                if self.reset_client_empty.wait_for_service(timeout_sec=0.5):
                    req = None
                    # std_srvs/Empty has empty request object
                    future = self.reset_client_empty.call_async(req)
                    rclpy.spin_until_future_complete(self.node, future, timeout_sec=1.0)
                    return True
        except Exception:
            pass

        # Try world control service (if bridged)
        try:
            if self.reset_client_world_control is not None:
                if self.reset_client_world_control.wait_for_service(timeout_sec=0.5):
                    # Build request according to available srv type fields
                    req_type = type(self.reset_client_world_control.request_type) if hasattr(self.reset_client_world_control, 'request_type') else None
                    try:
                        req = self.reset_client_world_control.request_type()  # build an instance
                    except Exception:
                        # fallback: most WorldControl srv has a 'reset' field with .all = True
                        req = None
                    if req is not None:
                        # try to set reset.all if that exists
                        try:
                            req.reset.all = True
                        except Exception:
                            # some variants might use req.reset = True
                            try:
                                req.reset = True
                            except Exception:
                                pass
                        future = self.reset_client_world_control.call_async(req)
                        rclpy.spin_until_future_complete(self.node, future, timeout_sec=1.0)
                        return True
        except Exception:
            pass

        return False
    
    def _try_ignition_cli_reset(self):
        # Prefer ign over gz if available; different Ignition versions may use 'ign' or 'gz'
        if not self._ign_executable:
            return False

        # Build CLI for world default control. Example (works on many installations):
        # ign service -s /world/default/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --req 'reset: {all: true}'
        # If `ign`/`gz` exists, run the command and return success if exit code 0
        exe = self._ign_executable
        cmd = [
            exe, "service", "-s", "/world/default/control",
            "--reqtype", "gz.msgs.WorldControl",
            "--reptype", "gz.msgs.Boolean",
            "--req", "reset: {all: true}"
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0)
            if res.returncode == 0:
                return True
        except Exception:
            pass

        return False

    def reset(self, seed=None, options=None):
        # gymnasium compatibility
        super().reset(seed=seed)

        # Try ROS reset(s)
        ok = self._try_ros_reset()
        if ok:
            # allow sim to settle
            time.sleep(0.3)
            # ensure we get fresh sensor values
            self.executor.spin_once(timeout_sec=0.2)
            obs = self._get_obs()
            return obs, {}

        # Try Ignition CLI
        ok = self._try_ignition_cli_reset()
        if ok:
            time.sleep(0.3)
            self.executor.spin_once(timeout_sec=0.2)
            obs = self._get_obs()
            return obs, {}

        # FALLBACK: Soft reset (no world reset). Clear internal state, publish zero actions,
        # and wait for sensors to produce fresh frames. This allows training to proceed
        # though the actual simulated state will not be reset.
        self.last_action = 0.0
        self.lidar_height = 0.0
        self.pitch = 0.0

        # publish zeros to motors (helpful if controllers persist)
        try:
            msg = Float64()
            msg.data = 0.0
            # publish multiple times to ensure controllers receive it
            for _ in range(3):
                self.effort_pub.publish(msg)
                self.executor.spin_once(timeout_sec=0.02)
                time.sleep(0.02)
        except Exception:
            pass

        # Wait for some sensor messages to arrive
        for _ in range(40):  # ~40 * 0.02 = 0.8s
            self.executor.spin_once(timeout_sec=0.02)
            time.sleep(0.02)

        obs = self._get_obs()
        if obs is None:
            # last resort: return a zero observation
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)

        # Inform user that this is a soft reset fallback
        self.node.get_logger().warn("Performed soft reset: no reset service found (sim state not reinitialized). "
                                    "Consider bridging /world/default/control or enabling a reset service in your sim.")
        return obs, {}

    # =======================================================================
    # ------------------------  GYM API: STEP()  -----------------------------
    # =======================================================================

    def step(self, action):
        # Clip and publish motor command
        effort = float(np.clip(action[0], -1.0, 1.0))
        msg = Float64()
        msg.data = effort
        self.effort_pub.publish(msg)
        self.last_action = effort

        # Let Gazebo run a bit
        time.sleep(0.05)
        self.executor.spin_once(timeout_sec=0.01)

        # ------------------ Compute reward ------------------
        target_height = 0.25  # Adjust for your robot

        height_error = abs(self.lidar_height - target_height)
        pitch_penalty = abs(self.pitch)

        reward = -height_error * 2.0 - pitch_penalty * 1.0

        # Bonus for being stable
        if height_error < 0.02 and abs(self.pitch) < 0.05:
            reward += 1.0

        # Termination conditions
        terminated = False
        truncated = False

        if self.lidar_height > 2.0 or self.lidar_height < 0.02:
            terminated = True
            reward -= 5.0

        if abs(self.pitch) > 0.7:
            terminated = True
            reward -= 5.0

        obs = self._get_obs()
        info = {}
        return obs, reward, terminated, truncated, info

    # =======================================================================
    # --------------------------- UTILITIES ---------------------------------
    # =======================================================================

    def _get_obs(self):
        return np.array([
            float(self.lidar_height),
            float(self.pitch),
            float(self.last_action)
        ], dtype=np.float32)

    def render(self):
        pass

    def close(self):
        pass
