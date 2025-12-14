# train.py
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from ros_gazebo_env import GazeboBalanceEnv

def main():
    env = GazeboBalanceEnv()

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./tensorboard/",
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
    )

    checkpoint = CheckpointCallback(save_freq=50000, save_path="./checkpoints/", name_prefix="ppo_lidar")
    model.learn(total_timesteps=500_000, callback=checkpoint)
    model.save("ppo_lidar_final")

if __name__ == "__main__":
    main()
