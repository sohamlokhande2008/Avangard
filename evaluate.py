import numpy as np
import torch
from environment.pacman_env import PacmanEnv
from agents.dqn import DQNAgent

def run_benchmark(use_trained: bool, num_seeds: int = 1100):
    env = PacmanEnv()
    agent = DQNAgent(state_dim=20, action_dim=4)
    if use_trained:
        agent.policy_net.load_state_dict(torch.load("models/pacman_dqn.pth", map_location=agent.device))
        agent.policy_net.eval()

    scores = []
    for seed in range(20000, 20000 + num_seeds):
        state, _ = env.reset(seed=seed)
        done = False
        while not done:
            valid_actions = env.get_valid_actions()
            action = agent.select_action(state, epsilon=0.03 if use_trained else 1.0, valid_actions=valid_actions)
            state, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        scores.append(info["score"])
    return float(np.mean(scores)), float(np.min(scores)), float(np.max(scores))

if __name__ == "__main__":
    rand_mean, rand_min, rand_max = run_benchmark(use_trained=False, num_seeds=1100)
    dqn_mean, dqn_min, dqn_max = run_benchmark(use_trained=True, num_seeds=1100)
    print(f"Random Baseline (1,100 seeds) -> Avg: {rand_mean:.1f} | Min: {rand_min:.0f} | Max: {rand_max:.0f}")
    print(f"Trained DQN     (1,100 seeds) -> Avg: {dqn_mean:.1f} | Min: {dqn_min:.0f} | Max: {dqn_max:.0f}")