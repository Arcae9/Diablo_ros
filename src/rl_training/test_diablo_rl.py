#!/usr/bin/env python3
import time
import numpy as np
from stable_baselines3 import PPO
from diablo_rl_training_2 import DiabloTorqueEnv   # <-- your environment file

def test_policy(model_path="./diablo_ppo_torque", episodes=20):
    print("Loading PPO model:", model_path)
    model = PPO.load(model_path)

    print("Creating environment...")
    env = DiabloTorqueEnv()
    
    for episode in range(episodes):
        reset_out = env.reset()

        if isinstance(reset_out, tuple):
            obs, info = reset_out
        else:
            obs= reset_out
        
        done = False
        episode_reward = 0

        print(f"\n=== EPISODE {episode+1}/{episodes} ===")

        while not done:
            # Get action from trained policy
            action, _ = model.predict(obs, deterministic=True)

            step_out = env.step(action)

            if len(step_out) == 5:
                obs, reward, terminated, truncated, info = step_out
                done = terminated or truncated
            else:
                obs, reward, done, info = step_out

            episode_reward += reward

            # Slow down for real robot timing / gazebo stability
            time.sleep(0.01)

        print(f"Episode {episode+1} reward: {episode_reward:.2f}")

    print("Testing completed.")

if __name__ == "__main__":
    test_policy()
