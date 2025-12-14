#!/usr/bin/env python3
"""
Training Progress Monitor
Parses TensorBoard logs and displays training progress
"""

import os
import glob
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt
import numpy as np


def load_tensorboard_data(logdir):
    """Load data from TensorBoard logs"""
    # Find the most recent run
    runs = glob.glob(os.path.join(logdir, "PPO_*"))
    if not runs:
        print(f"No training runs found in {logdir}")
        return None
    
    latest_run = max(runs, key=os.path.getmtime)
    print(f"Loading data from: {latest_run}")
    
    # Load event file
    ea = event_accumulator.EventAccumulator(latest_run)
    ea.Reload()
    
    # Available scalar tags
    tags = ea.Tags()['scalars']
    print(f"\nAvailable metrics: {tags}")
    
    data = {}
    for tag in tags:
        try:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            data[tag] = {'steps': steps, 'values': values}
        except:
            pass
    
    return data


def plot_training_progress(data, save_path='training_progress.png'):
    """Create comprehensive training progress plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Diablo Robot RL Training Progress', fontsize=16)
    
    # Plot 1: Episode Reward
    if 'rollout/ep_rew_mean' in data:
        ax = axes[0, 0]
        d = data['rollout/ep_rew_mean']
        ax.plot(d['steps'], d['values'], linewidth=2, color='blue')
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Mean Episode Reward')
        ax.set_title('Reward Progress (Higher is Better)')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        if len(d['values']) > 10:
            z = np.polyfit(d['steps'], d['values'], 3)
            p = np.poly1d(z)
            ax.plot(d['steps'], p(d['steps']), 
                   linestyle='--', color='red', alpha=0.7, label='Trend')
            ax.legend()
    
    # Plot 2: Episode Length
    if 'rollout/ep_len_mean' in data:
        ax = axes[0, 1]
        d = data['rollout/ep_len_mean']
        ax.plot(d['steps'], d['values'], linewidth=2, color='green')
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Mean Episode Length (steps)')
        ax.set_title('Episode Duration (Longer = More Stable)')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=1000, color='red', linestyle='--', 
                  alpha=0.5, label='Max Steps (Goal)')
        ax.legend()
    
    # Plot 3: Learning Curves (Loss)
    ax = axes[1, 0]
    loss_plotted = False
    
    if 'train/policy_loss' in data:
        d = data['train/policy_loss']
        ax.plot(d['steps'], d['values'], 
               linewidth=2, label='Policy Loss', alpha=0.7)
        loss_plotted = True
    
    if 'train/value_loss' in data:
        d = data['train/value_loss']
        ax.plot(d['steps'], d['values'], 
               linewidth=2, label='Value Loss', alpha=0.7)
        loss_plotted = True
    
    if loss_plotted:
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss (Should Decrease)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')  # Log scale often clearer for loss
    
    # Plot 4: Exploration (Entropy)
    if 'train/entropy_loss' in data:
        ax = axes[1, 1]
        d = data['train/entropy_loss']
        ax.plot(d['steps'], d['values'], linewidth=2, color='purple')
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Entropy')
        ax.set_title('Exploration Level (Decreases as Policy Improves)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {save_path}")
    plt.show()


def print_summary(data):
    """Print training summary statistics"""
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    if 'rollout/ep_rew_mean' in data:
        rewards = data['rollout/ep_rew_mean']['values']
        print(f"\nEpisode Reward:")
        print(f"  Initial:  {rewards[0]:.2f}")
        print(f"  Current:  {rewards[-1]:.2f}")
        print(f"  Best:     {max(rewards):.2f}")
        print(f"  Improvement: {rewards[-1] - rewards[0]:.2f} "
              f"({((rewards[-1] - rewards[0])/abs(rewards[0])*100):.1f}%)")
    
    if 'rollout/ep_len_mean' in data:
        lengths = data['rollout/ep_len_mean']['values']
        print(f"\nEpisode Length:")
        print(f"  Initial:  {lengths[0]:.0f} steps")
        print(f"  Current:  {lengths[-1]:.0f} steps")
        print(f"  Best:     {max(lengths):.0f} steps")
        if lengths[-1] >= 950:
            print(f"  ✅ Robot surviving full episodes!")
    
    # Calculate learning progress
    if 'rollout/ep_rew_mean' in data:
        rewards = data['rollout/ep_rew_mean']['values']
        recent_avg = np.mean(rewards[-10:]) if len(rewards) >= 10 else rewards[-1]
        early_avg = np.mean(rewards[:10]) if len(rewards) >= 10 else rewards[0]
        
        print(f"\nLearning Progress:")
        if recent_avg > early_avg * 1.5:
            print(f"  ✅ Strong improvement! Keep training.")
        elif recent_avg > early_avg:
            print(f"  ✅ Improving. Continue training.")
        elif abs(recent_avg - early_avg) < 10:
            print(f"  ⚠️  Slow progress. Consider tuning hyperparameters.")
        else:
            print(f"  ❌ Degrading. Check reward function or reset issues.")
    
    print("="*60 + "\n")


def monitor_live(logdir, refresh_interval=30):
    """Monitor training in real-time (updates every N seconds)"""
    import time
    
    print(f"Monitoring training logs in: {logdir}")
    print(f"Refreshing every {refresh_interval} seconds...")
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            data = load_tensorboard_data(logdir)
            
            if data:
                print_summary(data)
                plot_training_progress(data)
            else:
                print("Waiting for training data...")
            
            time.sleep(refresh_interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor RL training progress')
    parser.add_argument('--logdir', type=str, default='./tensorboard_logs/',
                       help='TensorBoard log directory')
    parser.add_argument('--live', action='store_true',
                       help='Monitor live (refresh every 30s)')
    parser.add_argument('--interval', type=int, default=30,
                       help='Refresh interval for live mode (seconds)')
    
    args = parser.parse_args()
    
    if args.live:
        monitor_live(args.logdir, args.interval)
    else:
        data = load_tensorboard_data(args.logdir)
        if data:
            print_summary(data)
            plot_training_progress(data)