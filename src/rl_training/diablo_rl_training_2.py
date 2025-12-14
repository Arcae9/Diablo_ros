#!/usr/bin/env python3
"""
Diablo torque-control RL environment (stable, PD-assisted)

- Publishes Float64 torque commands to topics like:
    /joint_left_leg_1_effort
    /joint_right_leg_1_effort
    ...
  (matches your existing gz-sim-joint-controller-system setup)

- Action: continuous vector in [-1,1]^8 mapped to [-max_torque, +max_torque] (Nm)
- Adds small PD assist: torque += kp*(init_pos - current_pos) - kd*joint_vel
- Observations normalized and bounded
- Small, clipped reward to avoid exploding value/gradients
- Gymnasium API: reset() -> (obs, info), step() -> (obs, reward, terminated, truncated, info)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Float64
from std_srvs.srv import Empty
import numpy as np
import time
import threading
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback


class DiabloTorqueEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, target_height: float = 0.3, max_steps: int = 1000):
        super().__init__()

        # env params
        self.target_height = float(target_height)
        self.max_steps = int(max_steps)
        self.current_step = 0

        # ROS init (safe to call multiple times)
        try:
            rclpy.init()
        except Exception:
            pass
        self.node = Node("diablo_torque_env")

        # joints (order must match robot xacro)
        self.joint_names = [
            "joint_left_leg_1",
            "joint_right_leg_1",
            "joint_left_leg_2",
            "joint_right_leg_2",
            "joint_left_leg_3",
            "joint_right_leg_3",
            # "joint_left_leg_4",
            # "joint_right_leg_4",
        ]
        self.n_joints = len(self.joint_names)

        self.wheel_names = ["joint_left_leg_4", "joint_right_leg_4"]  # adapt names
        self.n_wheels = len(self.wheel_names)


        # PD gains for wheels
        self.wheel_kp = 5.0
        self.wheel_kd = 0.5

        # desired wheel speed for stabilization (0 = try to hold still). Could set to small values.
        self.wheel_target_vel = np.zeros(self.n_wheels, dtype=np.float32)

        # torque topics
        self.torque_topics = [f"/{name}_effort" for name in self.joint_names]
        self.wheel_topics = [f"/{name}_effort" for name in self.wheel_names]
        
        # publishers
        self.torque_pubs = []
        for topic in self.torque_topics:
            pub = self.node.create_publisher(Float64, topic, 10)
            self.torque_pubs.append(pub)
        # publisher for wheels
        self.wheel_torque_pubs = []
        for topic in self.wheel_topics:
            pub = self.node.create_publisher(Float64, topic, 10)
            self.wheel_torque_pubs.append(pub)

        # subscribers
        self.imu_sub = self.node.create_subscription(Imu, "/imu", self.imu_callback, 10)
        self.joint_sub = self.node.create_subscription(JointState, "/joint_states", self.joint_callback, 10)
        self.lidar_sub = self.node.create_subscription(LaserScan, "/lidar", self.lidar_callback, 10)

        # reset service (optional)
        self.reset_client = self.node.create_client(Empty, "/reset_robot")
        if not self.reset_client.wait_for_service(timeout_sec=2.0):
            print("[DiabloTorqueEnv] Warning: /reset_robot not available")

        # state storage
        self.imu_data = None
        self.joint_data = None
        self.lidar_data = None
        self.robot_height = 0.1  # default

        # record initial joint positions (set at first reset)
        self.init_positions = np.zeros(self.n_joints, dtype=np.float32)
        self._pd_ramp_steps = 10  # ramp over 10 steps
        self._pd_ramp_factor = 0.0

        

        # Action space: normalized [-1,1]^8 -> scaled to torque range
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.n_joints,), dtype=np.float32)

        # Observation space: quat(4), ang_vel(3), joint_pos(8), joint_vel(8), height(1) = 24
        obs_low = np.array([-1.0] * 4 + [-1.0] * 3 + [-1.0] * self.n_joints + [-1.0] * self.n_joints + [0.0], dtype=np.float32)
        obs_high = np.array([1.0] * 4 + [1.0] * 3 + [1.0] * self.n_joints + [1.0] * self.n_joints + [1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # torque limits (safe)
        self.max_torque = 40.0  # Nm, scale action -> [-8,8]
        # PD assist gains (keeps robot near initial pose, helps early learning)
        self.kp = 3.0
        self.kd = 1.2

        # safety clamps
        self.min_height = 0.05
        self.max_height = 0.6

        # spin thread
        self._spin_thread = threading.Thread(target=self._ros_spin, daemon=True)
        self._spin_thread.start()

        # wait for sensors
        self._wait_for_data(timeout=5.0)

        # small controller dt
        self._dt = 0.02  # 50 Hz effective

    def _ros_spin(self):
        while rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def _wait_for_data(self, timeout: float = 3.0):
        start = time.time()
        while (self.imu_data is None or self.joint_data is None) and (time.time() - start) < timeout:
            time.sleep(0.05)
        if self.imu_data is None or self.joint_data is None:
            print("[DiabloTorqueEnv] Warning: timed out waiting for sensors - proceeding with defaults")

    # ---------- Callbacks ----------
    def imu_callback(self, msg: Imu):
        quat = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w], dtype=np.float32)
        ang_vel = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float32)
        self.imu_data = {"orientation": quat, "angular_velocity": ang_vel}

    def joint_callback(self, msg: JointState):
        # Map names to pos/vel
        names = list(msg.name)
        pos = np.array(msg.position, dtype=np.float32) if msg.position else np.zeros(len(names), dtype=np.float32)
        vel = np.array(msg.velocity, dtype=np.float32) if msg.velocity else np.zeros(len(names), dtype=np.float32)
        jmap = {n: (p, v) for n, p, v in zip(names, pos, vel)}

        pos_arr = np.zeros(self.n_joints, dtype=np.float32)
        vel_arr = np.zeros(self.n_joints, dtype=np.float32)
        for i, jn in enumerate(self.joint_names):
            if jn in jmap:
                p, v = jmap[jn]
                pos_arr[i] = float(p)
                vel_arr[i] = float(v)
            else:
                # if missing, hold last desired / init
                pos_arr[i] = float(self.init_positions[i])
                vel_arr[i] = 0.0

        self.joint_data = {"position": pos_arr, "velocity": vel_arr}

    def lidar_callback(self, msg: LaserScan):
        if msg.ranges:
            valid = [r for r in msg.ranges if not np.isinf(r) and msg.range_min < r < msg.range_max]
            if valid:
                h = float(np.mean(valid))
                self.robot_height = float(np.clip(h, self.min_height, self.max_height))

    # ---------- Observations ----------
    def get_observation(self) -> np.ndarray:
        if self.imu_data is None or self.joint_data is None:
            # safe default obs
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            obs[3] = 1.0  # upright quaternion w
            obs[-1] = float(np.clip(self.robot_height / 1.0, 0.0, 1.0))
            return obs

        quat = np.nan_to_num(self.imu_data["orientation"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        ang_vel = np.nan_to_num(self.imu_data["angular_velocity"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        jpos = np.nan_to_num(self.joint_data["position"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        jvel = np.nan_to_num(self.joint_data["velocity"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # normalize
        ang_vel_n = ang_vel / 10.0           # assume +-10 rad/s typical
        jpos_n = jpos / np.pi               # scale by pi
        jvel_n = jvel / 10.0
        height_n = np.array([np.clip(self.robot_height / 1.0, 0.0, 1.0)], dtype=np.float32)

        obs = np.concatenate([quat, ang_vel_n, jpos_n, jvel_n, height_n]).astype(np.float32)
        obs = np.clip(obs, self.observation_space.low, self.observation_space.high)
        return obs

    # ---------- Step (torque control) ----------
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        self.current_step += 1

        # sanitize action
        action = np.array(action, dtype=np.float32).flatten()
        if action.shape[0] != self.n_joints:
            raise ValueError(f"Action shape mismatch: expected {self.n_joints}, got {action.shape}")

        # scale action to torque range
        desired_torque = np.clip(action, -1.0, 1.0) * self.max_torque  # shape (8,)

        # get current positions/velocities
        if self.joint_data is None:
            curr_pos = np.zeros(self.n_joints, dtype=np.float32)
            curr_vel = np.zeros(self.n_joints, dtype=np.float32)
        else:
            curr_pos = self.joint_data["position"].astype(np.float32)
            curr_vel = self.joint_data["velocity"].astype(np.float32)

        # ramp PD term over first N steps
        # if hasattr(self, "_pd_ramp_steps") and self._pd_ramp_factor < 1.0:
        #     self._pd_ramp_factor += 1.0 / self._pd_ramp_steps

        if self._pd_ramp_factor < 1.0:
            self._pd_ramp_factor += 1.0 / self._pd_ramp_steps
        # pd assist: small spring to initial pose + damping
        pd_term = self.kp * (self.init_positions - curr_pos) - self.kd * curr_vel
        pd_term *= self._pd_ramp_factor  # scale PD torques gradually

        pd_term = np.clip(pd_term, -self.max_torque, self.max_torque)
        
        if self.current_step > 300:
            pd_term *= 0.5

        # final torques (torque from policy + pd assist)
        torques = desired_torque + pd_term

        # protect from NaN/inf
        torques = np.nan_to_num(torques, nan=0.0, posinf=self.max_torque, neginf=-self.max_torque)

        # clip to safe torque limits
        torques = np.clip(torques, -self.max_torque, self.max_torque)

        # Prepare wheel torques
        curr_wheel_vel = np.zeros(self.n_wheels, dtype=np.float32)

        for i, wname in enumerate(self.wheel_names):
            if wname in self.joint_names:
                idx = self.joint_names.index(wname)
                curr_wheel_vel[i] = self.joint_data["velocity"][idx]
            else:
                curr_wheel_vel[i] = 0.0

        # Compute PD torques
        wheel_torques = self.wheel_kp * (self.wheel_target_vel - curr_wheel_vel) - self.wheel_kd * curr_wheel_vel


        # publish torques for wheels
        for pub, t in zip(self.wheel_torque_pubs, wheel_torques):
            m = Float64()
            m.data = float(t)
            pub.publish(m)

        # publish torques
        for pub, t in zip(self.torque_pubs, torques):
            m = Float64()
            m.data = float(t)
            pub.publish(m)

        # small wait for controller to apply (dt)
        time.sleep(self._dt)

        # next observation
        obs = self.get_observation()

        # reward
        reward = float(self._compute_reward(obs, torques))

        # termination check
        terminated = self._is_done(obs)
        truncated = False


        info = {"height": self.robot_height, "step": self.current_step}

        # debug print occasionally
        if self.current_step % 200 == 0:
            print(f"[DiabloTorqueEnv] step={self.current_step}, height={self.robot_height:.3f}, reward={reward:.3f}")

        return obs, reward, terminated, truncated, info

    # ---------- Reward ----------
    def _compute_reward(self, obs: np.ndarray, torques: np.ndarray) -> float:
        # obs: quat(0:4), ang_vel_n(4:7), jpos_n(7:15), jvel_n(15:23), height_n(23)
        quat = obs[0:4]
        ang_vel_n = obs[4:7]
        jpos_n = obs[7:15]
        jvel_n = obs[15:23]
        height_n = float(obs[-1])

        # ---- safe tilt computation ----
        tilt = 0.0  # default upright


        # quaternion scalar
        qw = float(quat[3])

        if self.imu_data is not None:
            quat_raw = self.imu_data["orientation"]
            norm = np.linalg.norm(quat_raw)
            if norm > 1e-6:
                quat_raw = quat_raw / norm
                qw, qx, qy, qz = quat_raw[3], quat_raw[0], quat_raw[1], quat_raw[2]

                R = np.array([
                    [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                    [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
                    [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
                ])

                z_world = R @ np.array([0.0, 0.0, 1.0])
                tilt = np.arccos(np.clip(z_world[2], -1.0, 1.0))


        # undo normalization for some terms
        height = height_n * 1.0
        ang_vel = ang_vel_n * 10.0
        jvel = jvel_n * 10.0

        # height tracking (small)
        h_err = abs(height - self.target_height)
        r_height = -(h_err/self.target_height) ** 2.0 * 10.0  # small weight

        # energy / torque penalty
        tilt_scale = np.clip(tilt / np.deg2rad(30.0), 0.0, 1.0)
        r_torque = -np.sum((torques / self.max_torque) ** 2) * (0.05 + 0.15*(1- tilt_scale))

        # joint velocity penalty (smoothness)
        r_jointvel = -np.sum(jvel ** 2) * 0.01

        # symmetry bonus (small)
        left = jpos_n[0:4]
        right = jpos_n[4:8]
        r_sym = -np.sum((left - right) ** 2) * 0.5

        # ---- tilt penalty (main stabilizer) ----
        r_tilt = - (tilt / np.deg2rad(45.0)) ** 2 * 2.0

        # uprightness via quaternion w
        # qw = float(quat[3])
        r_upright = (abs(qw) - 0.9) * 5.0  # small positive reward if qw>0.9

        # angular velocity penalty
        wx, wy, wz = ang_vel
        r_angvel = - (wx**2 +wy**2) * 0.05 - wz**2*0.005


        total = r_height + r_upright + r_angvel + r_torque + r_jointvel + r_sym + r_tilt
        # clip reward to avoid spikes
        total = float(np.clip(total, -20.0, 20.0))
        if self.robot_height < 0.20:
            return -15.0
        else:
            return total

    # ---------- Done conditions ----------
    def _is_done(self, obs: np.ndarray) -> bool:

        # If IMU not ready, NEVER terminate
        if self.imu_data is None:
            return False
    
        quat = self.imu_data["orientation"]
        quat = quat / (np.linalg.norm(quat) + 1e-8)
        qw, qx, qy, qz = quat[3], quat[0], quat[1], quat[2]

        # rotation matrix
        R = np.array([
            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
        ])

        z_body = np.array([0,0,1])
        z_world = R @ z_body
        tilt_angle = np.arccos(np.clip(z_world[2], -1.0, 1.0))

        max_tilt = np.deg2rad(
            45.0 + 25.0 * min(self.current_step/50_000, 1.0)
        )

        if tilt_angle > max_tilt:
            print(f"[DiabloTorqueEnv] Terminated: tilt {np.degrees(tilt_angle):.1f} deg")
            return True
        if self.robot_height < self.min_height:
            print("[DiabloTorqueEnv] Terminated: collapsed")
            return True
        if self.robot_height > self.max_height:
            print("[DiabloTorqueEnv] Terminated: height too high")
            return True
        if self.current_step >= self.max_steps:
            return True
        return False


    # ---------- Reset (Gymnasium style) ----------
    def reset(self, *, seed: int = None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0

        # call reset service if available
        if self.reset_client is not None:
            try:
                req = Empty.Request()
                fut = self.reset_client.call_async(req)
                rclpy.spin_until_future_complete(self.node, fut, timeout_sec=3.0)
            except Exception as e:
                print("[DiabloTorqueEnv] reset call failed:", e)

        # wait a bit to settle
        time.sleep(0.2)

        # set initial positions from current joint state if available
        if self.joint_data is not None:
            self.init_positions = self.joint_data["position"].astype(np.float32).copy()
        else:
            self.init_positions = np.zeros(self.n_joints, dtype=np.float32)

        # publish zero torques to make sure controller receives command (safety)
        zero = np.zeros(self.n_joints, dtype=np.float32)
        for pub, t in zip(self.torque_pubs, zero):
            m = Float64()
            m.data = float(t)
            pub.publish(m)

        for pub, t in zip(self.wheel_torque_pubs, np.zeros(self.n_wheels, dtype=np.float32)):
            m = Float64()
            m.data = float(t)
            pub.publish(m)

        time.sleep(0.1)

        obs = self.get_observation()
        info = {"reset": True}
        return obs, info

    def close(self):
        try:
            self.node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass

    def render(self, mode="human"):
        pass


# --------- helper factory and training/test functions ----------
def make_env(target_height=0.3):
    def _init():
        return DiabloTorqueEnv(target_height=target_height)
    return _init


def train_diablo(target_height=0.5, total_timesteps=200_000, save_path="./diablo_ppo_torque"):
    env = DummyVecEnv([make_env(target_height)])
    cb = CheckpointCallback(save_freq=20000, save_path="./checkpoints", name_prefix="diablo_torque")
    model = PPO("MlpPolicy", env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=128,
                n_epochs=8,
                gamma=0.995,
                ent_coef=0.005,
                verbose=1,
                tensorboard_log="./tensorboard_logs",
                policy_kwargs=dict(net_arch=[dict(pi=[256,256], vf=[256,256])]))
    try:
        model.learn(total_timesteps=total_timesteps, callback=cb)
        model.save(save_path)
        print("Saved model to", save_path)
    except KeyboardInterrupt:
        print("Interrupted. Saving model.")
        model.save(save_path + "_interrupted")
    finally:
        env.close()
    return model

def resume_training(
    model_path="./diablo_ppo_torque",
    target_height=0.5,
    extra_timesteps=200_000
):
    env = DummyVecEnv([make_env(target_height)])
    cb = CheckpointCallback(
        save_freq=20000,
        save_path="./checkpoints",
        name_prefix="diablo_torque"
    )

    print("Loading existing PPO model:", model_path)
    model = PPO.load(
        model_path,
        env=env,
        device="auto"
    )

    model.learn(
        total_timesteps=extra_timesteps,
        reset_num_timesteps=False,
        callback=cb
    )

    model.save(model_path)
    env.close()


def test_policy(model_path="./diablo_ppo_torque", episodes=5, target_height=0.3):
    model = PPO.load(model_path)
    env = DiabloTorqueEnv(target_height=target_height)
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_r = 0.0
        step = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            step += 1
            done = terminated or truncated
            if step % 50 == 0:
                print(f"test ep {ep+1} step {step} h={info['height']:.3f} r={r:.3f}")
        print(f"Episode {ep+1} finished steps={step} total_reward={total_r:.3f}")
    env.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "resume", "test"], default="train")
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--model", type=str, default="./diablo_ppo_torque")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--height", type=float, default=0.5)
    args = parser.parse_args()

    if args.mode == "train":
        train_diablo(target_height=args.height, total_timesteps=args.timesteps, save_path=args.model)
    elif args.mode == "resume":
        resume_training(model_path=args.model, target_height=args.height, extra_timesteps=args.timesteps)
    else:
        test_policy(model_path=args.model, episodes=args.episodes, target_height=args.height)
