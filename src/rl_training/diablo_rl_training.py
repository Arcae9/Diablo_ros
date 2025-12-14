#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Float64
from std_srvs.srv import Empty
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
from gymnasium import spaces
import time
import threading
from collections import deque


class DiabloRLEnv(gym.Env):
    """Custom RL Environment for Diablo wheeled-legged robot balance control"""
    
    metadata = {'render.modes': ['human']}
    
    def __init__(self, target_height=0.3, max_steps=1000):
        """
        Initialize Diablo wheeled-legged robot environment
        
        The robot has:
        - 2 wheels for mobility
        - 4 leg joints per side that can extend/retract to change body height
        - Goal: Balance while maintaining target body height
        
        Args:
            target_height: Target body height above ground (adjustable via leg extension)
            max_steps: Maximum steps per episode
        """
        super(DiabloRLEnv, self).__init__()
        super(DiabloRLEnv, self).__init__()
        
        self.target_height = target_height
        self.max_steps = max_steps
        self.current_step = 0
        
        # ROS2 setup
        rclpy.init()
        self.node = Node('diablo_rl_env')
        
        # Subscribers
        self.imu_sub = self.node.create_subscription(
            Imu, '/imu', self.imu_callback, 10)
        self.joint_sub = self.node.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        self.lidar_sub = self.node.create_subscription(
            LaserScan, '/lidar', self.lidar_callback, 10)
        
        # Publishers for individual joint effort commands
        # Each joint has its own topic
        self.joint_names = [
            'joint_left_leg_1',   # index 0
            'joint_right_leg_1',  # index 1
            'joint_left_leg_2',   # index 2
            'joint_right_leg_2',  # index 3
            'joint_left_leg_3',   # index 4
            'joint_right_leg_3',  # index 5
            'joint_left_leg_4',   # index 6
            'joint_right_leg_4'   # index 7
        ]
        
        # Create individual publishers for each joint
        self.effort_pubs = []
        for joint_name in self.joint_names:
            topic_name = f'/{joint_name}_effort'
            pub = self.node.create_publisher(Float64, topic_name, 10)
            self.effort_pubs.append(pub)
            print(f"  Created publisher: {topic_name}")
        
        print("Joint control order:")
        for i, name in enumerate(self.joint_names):
            print(f"  [{i}] {name}")
        
        # State variables
        self.imu_data = None
        self.joint_data = None
        self.lidar_data = None
        self.robot_height = 0.0
        
        # Service client for resetting robot
        self.reset_client = self.node.create_client(Empty, '/reset_robot')
        
        # Wait for reset service
        print("Waiting for reset_robot service...")
        service_timeout = 5.0
        if not self.reset_client.wait_for_service(timeout_sec=service_timeout):
            print("Warning: Reset service not available. Make sure reset_robot_node is running!")
            print("Run: python3 reset_world_node.py")
            self.reset_client = None
        else:
            print("Reset service connected!")
        
        # Define action and observation spaces
        self.n_actions = 8  # 8 DOF
        
        # Action space: normalized [-1, 1] which we'll scale to actual torques
        # This helps the RL algorithm learn better
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_actions,),
            dtype=np.float32
        )
        
        # Actual torque limits (will scale actions to this range)
        self.min_torque = -50
        self.max_torque = 50
        
        # Observation: [orientation(4 quat), ang_vel(3), joint_pos(8), joint_vel(8), height(1)]
        self.observation_dim = 4 + 3 + 8 + 8 + 1  # 24 dimensions
        
        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_dim,),
            dtype=np.float32
        )
        
        # ROS spin thread
        self.ros_thread = threading.Thread(target=self._ros_spin, daemon=True)
        self.ros_thread.start()
        
        # Wait for initial data
        self._wait_for_data()
        
    def _ros_spin(self):
        """Spin ROS in separate thread"""
        while rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.01)
    
    def _wait_for_data(self):
        """Wait for initial sensor data"""
        print("Waiting for sensor data...")
        timeout = 10.0
        start = time.time()
        while (self.imu_data is None or self.joint_data is None) and \
              (time.time() - start) < timeout:
            time.sleep(0.1)
        if self.imu_data is None or self.joint_data is None:
            print("Warning: Timeout waiting for sensor data")
    
    def imu_callback(self, msg):
        """Process IMU data"""
        self.imu_data = {
            'orientation': np.array([
                msg.orientation.x, msg.orientation.y,
                msg.orientation.z, msg.orientation.w
            ]),
            'angular_velocity': np.array([
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z
            ])
        }
    
    def joint_callback(self, msg):
        """Process joint state data"""
        # Reorder joints to match XACRO plugin order
        joint_dict = {name: (pos, vel) for name, pos, vel in 
                     zip(msg.name, msg.position, msg.velocity)}
        
        positions = []
        velocities = []
        for joint_name in self.joint_names:
            if joint_name in joint_dict:
                pos, vel = joint_dict[joint_name]
                positions.append(pos)
                velocities.append(vel)
            else:
                positions.append(0.0)
                velocities.append(0.0)
        
        self.joint_data = {
            'position': np.array(positions),
            'velocity': np.array(velocities)
        }
    
    def lidar_callback(self, msg):
        """Process LIDAR data for height estimation"""
        self.lidar_data = msg
        # LIDAR has 3 beams for height estimation
        # Filter out inf values and invalid ranges
        if len(msg.ranges) > 0:
            valid_ranges = [r for r in msg.ranges 
                          if not np.isinf(r) and msg.range_min < r < msg.range_max]
            if valid_ranges:
                # Use average of valid beams for robust height estimation
                self.robot_height = np.mean(valid_ranges)
            else:
                # If all beams invalid, keep previous height or use default
                if self.robot_height == 0.0:
                    self.robot_height = 0.1  # Default safe height
    
    def get_observation(self):
        """Get current observation state"""
        if self.imu_data is None or self.joint_data is None:
            return np.zeros(self.observation_dim, dtype=np.float32)
        
        obs = np.concatenate([
            self.imu_data['orientation'],
            self.imu_data['angular_velocity'],
            self.joint_data['position'],
            self.joint_data['velocity'],
            np.array([self.robot_height])
        ]).astype(np.float32)
        
        return obs
    
    def step(self, action):
        """Execute action and return next state, reward, done, info"""
        # Ensure action is correct dtype
        action = np.array(action, dtype=np.float32)
        
        # Actions come in range [-1, 1], scale to actual torque range
        # This ensures the agent always uses meaningful torques
        scaled_action = action * self.max_torque  # Scale to [-100, 100]
        
        # Clip to ensure within bounds
        scaled_action = np.clip(scaled_action, self.min_torque, self.max_torque)
        
        # Send effort commands to each joint individually
        for i, (pub, effort_value) in enumerate(zip(self.effort_pubs, scaled_action)):
            effort_msg = Float64()
            effort_msg.data = float(effort_value)
            pub.publish(effort_msg)
        
        # Wait for simulation step (reduced for faster training)
        time.sleep(0.01)  # 100Hz control rate
        
        # Get new observation
        obs = self.get_observation()
        
        # Calculate reward (pass normalized actions, not scaled)
        reward = self._compute_reward(obs, action)
        
        # Check termination conditions
        self.current_step += 1
        terminated = self._is_done(obs)
        truncated = False
        
        info = {
            'height': self.robot_height,
            'step': self.current_step,
            'terminated': terminated
        }
        
        # Debug output every 50 steps (show scaled actions)
        if self.current_step % 50 == 0:
            action_summary = f"[{scaled_action[0]:.1f}, {scaled_action[1]:.1f}, {scaled_action[2]:.1f}, {scaled_action[3]:.1f}]"
            print(f"Step {self.current_step}: h={self.robot_height:.3f}m, "
                  f"r={reward:.2f}, qw={obs[3]:.3f}, term={terminated}, actions={action_summary}")
        
        return obs, reward, terminated, truncated, info
    
    def _compute_reward(self, obs, action):
        """Compute reward based on current state"""
        # NOTE: action is normalized [-1, 1], not scaled torque
        # Extract components
        orientation = obs[0:4]  # quaternion
        ang_vel = obs[4:7]
        joint_pos = obs[7:15]
        joint_vel = obs[15:23]
        height = obs[-1]
        
        # 1. HEIGHT CONTROL: Strong reward for reaching target height
        height_error = abs(height - self.target_height)
        height_reward = -height_error * 50.0
        
        # Progressive height reward - encourage ANY upward movement
        if height > 0.12:  # Any lift from ground
            height_reward += 30.0
        if height > 0.15:
            height_reward += 40.0
        if height > 0.2:
            height_reward += 50.0
        if height > 0.25:
            height_reward += 60.0
        
        # Bonus for being close to target
        if height_error < 0.05:  # Within 5cm
            height_reward += 100.0
        
        # 2. BALANCE: Keep body upright
        upright_error = 1.0 - abs(orientation[3])
        upright_reward = -upright_error * 80.0
        
        # 3. STABILITY: Minimize wobbling
        ang_vel_penalty = -np.sum(np.square(ang_vel)) * 1.0
        
        # 4. ACTION PENALTY: Small penalty for large actions (normalized)
        action_penalty = -np.sum(np.square(action)) * 0.01
        
        # 5. SMOOTH CONTROL: Encourage coordinated leg movement
        left_joints = joint_pos[0:4]
        right_joints = joint_pos[4:8]
        symmetry_error = np.sum(np.square(left_joints - right_joints))
        symmetry_penalty = -symmetry_error * 2.0
        
        # 6. ENERGY EFFICIENCY
        joint_vel_penalty = -np.sum(np.square(joint_vel)) * 0.01
        
        # 7. STABILITY BONUS
        stability_bonus = 0.0
        if abs(orientation[3]) > 0.95 and height_error < 0.05:
            stability_bonus = 100.0
        
        # Prevent collapse
        collapse_penalty = 0.0
        if height < 0.1:
            collapse_penalty = -50.0
        
        total_reward = (height_reward + upright_reward + 
                       ang_vel_penalty + symmetry_penalty +
                       joint_vel_penalty + action_penalty + 
                       stability_bonus + collapse_penalty)
        
        return total_reward
    
    def _is_done(self, obs):
        """Check if episode should terminate"""
        height = obs[-1]
        orientation = obs[0:4]
        
        # For wheeled-legged robot:
        # Terminate if robot tips over or legs collapse
        
        # Robot tipped over significantly
        if abs(orientation[3]) < 0.4:  # More than ~65 degrees from upright
            print(f"Episode terminated: Robot tipped over (quat_w={orientation[3]:.3f})")
            return True
        
        # Legs collapsed (too low)
        if height < 0.08:
            print(f"Episode terminated: Legs collapsed (height={height:.3f}m)")
            return True
        
        # Legs extended too much (unrealistic or collision)
        if height > 0.8:
            print(f"Episode terminated: Height too high (height={height:.3f}m)")
            return True
        
        # Terminate if max steps reached
        if self.current_step >= self.max_steps:
            print(f"Episode terminated: Max steps reached ({self.max_steps})")
            return True
        
        return False
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        # Set seed for reproducibility if provided
        if seed is not None:
            np.random.seed(seed)
        
        print(f"\n=== Resetting environment (episode ended after {self.current_step} steps) ===")
        
        self.current_step = 0
        
        # Call reset service to reset robot
        if self.reset_client is not None:
            try:
                request = Empty.Request()
                future = self.reset_client.call_async(request)
                
                # Wait for reset to complete
                start_time = time.time()
                while not future.done() and (time.time() - start_time) < 3.0:
                    rclpy.spin_once(self.node, timeout_sec=0.01)
                
                if future.done():
                    print("✓ Robot reset service called successfully")
                else:
                    print("⚠ Warning: Reset service timeout")
                    
            except Exception as e:
                print(f"⚠ Warning: Failed to call reset service: {e}")
        else:
            print("⚠ Warning: Reset service not available - robot will not reset properly")
        
        # Wait for robot to stabilize after reset
        time.sleep(1.0)
        
        # Send zero efforts to ensure joints are relaxed
        for pub in self.effort_pubs:
            effort_msg = Float64()
            effort_msg.data = 0.0
            pub.publish(effort_msg)
        
        time.sleep(0.5)
        
        obs = self.get_observation()
        info = {'reset': True}
        
        print(f"Reset complete: height={self.robot_height:.3f}m, quat_w={obs[3]:.3f}\n")
        
        return obs, info
    
    def close(self):
        """Cleanup"""
        self.node.destroy_node()
        rclpy.shutdown()
    
    def render(self, mode='human'):
        """Render environment (not implemented for real robot)"""
        pass


def make_env(target_height=0.5):
    """Create environment instance"""
    def _init():
        return DiabloRLEnv(target_height=target_height)
    return _init


def train_diablo_policy(target_height=0.3, total_timesteps=500000, 
                        save_path='./diablo_ppo_model'):
    """
    Train PPO policy for Diablo wheeled-legged robot
    
    Args:
        target_height: Target body height (0.3m is a good starting point)
        total_timesteps: Total training timesteps
        save_path: Path to save the trained model
    """
    
    print(f"Starting training for target height: {target_height}m")
    print(f"Total timesteps: {total_timesteps}")
    
    # Create vectorized environment
    env = DummyVecEnv([make_env(target_height)])
    
    # Setup checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path='./checkpoints/',
        name_prefix='diablo_ppo'
    )
    
    # Create PPO model with increased exploration
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Increased entropy for more exploration
        verbose=1,
        tensorboard_log='./tensorboard_logs/',
        policy_kwargs=dict(
            net_arch=[dict(pi=[256, 256], vf=[256, 256])]  # Larger network
        )
    )
    
    print("Training started...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback
        )
        
        # Save final model
        model.save(save_path)
        print(f"Training completed! Model saved to {save_path}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        model.save(save_path + "_interrupted")
        print(f"Model saved to {save_path}_interrupted")
    
    finally:
        env.close()
    
    return model


def test_policy(model_path='./diablo_ppo_model', episodes=10, target_height=0.3):
    """Test trained policy"""
    print(f"Loading model from {model_path}")
    
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    env = DiabloRLEnv(target_height=target_height)
    
    print(f"Testing for {episodes} episodes...")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        terminated = False
        truncated = False
        total_reward = 0
        step = 0
        
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if step % 50 == 0:
                print(f"Episode {episode+1}, Step {step}, "
                      f"Height: {info['height']:.3f}m, Reward: {reward:.2f}")
        
        print(f"Episode {episode+1} finished: Total reward = {total_reward:.2f}, "
              f"Steps = {step}")
    
    env.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Diablo robot balance policy')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'test'], help='Train or test mode')
    parser.add_argument('--height', type=float, default=0.3,
                       help='Target body height in meters (e.g., 0.2-0.5m)')
    parser.add_argument('--timesteps', type=int, default=500000,
                       help='Total training timesteps')
    parser.add_argument('--model', type=str, default='./diablo_ppo_model',
                       help='Model path for saving/loading')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of test episodes')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_diablo_policy(
            target_height=args.height,
            total_timesteps=args.timesteps,
            save_path=args.model
        )
    else:
        test_policy(
            model_path=args.model,
            episodes=args.episodes,
            target_height=args.height
        )