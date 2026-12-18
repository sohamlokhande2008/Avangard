"""Reproducible DQN training with held-out checkpoint selection."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.replay_buffer import ReplayBuffer
from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate(agent: DQNAgent, episodes: int, seed: int) -> tuple[float, float]:
    """Return mean score and mean remaining pellets on fixed ghost trajectories."""
    rng_state = random.getstate()
    scores = []
    pellets_left = []
    env = PacmanEnv()
    try:
        for episode in range(episodes):
            random.seed(seed + episode)
            state = encode_state(env.reset())
            done = False
            while not done:
                valid_actions = env.get_valid_moves(env.player)
                action = agent.select_action(
                    state, epsilon=0.0, valid_actions=valid_actions
                )
                next_state, _, terminated, truncated, info = env.step(action)
                state = encode_state(next_state)
                done = terminated or truncated
            scores.append(info["score"])
            pellets_left.append(info["remaining_pellets"])
    finally:
        random.setstate(rng_state)
    return float(np.mean(scores)), float(np.mean(pellets_left))


def train(
    episodes: int = 1000,
    batch_size: int = 64,
    warmup_steps: int = 1000,
    target_update_frequency: int = 500,
    exploration_steps: int = 100_000,
    evaluation_interval: int = 100,
    evaluation_episodes: int = 20,
    seed: int = 42,
    model_path: str = "models/pacman_dqn.pth",
) -> None:
    """Train DQN and save the checkpoint with the best held-out mean score."""
    if episodes <= 0 or batch_size <= 0 or warmup_steps < batch_size:
        raise ValueError("episodes and batch_size must be positive; warmup_steps must be >= batch_size")
    if target_update_frequency <= 0 or exploration_steps <= 0:
        raise ValueError("target_update_frequency and exploration_steps must be positive")
    if evaluation_interval <= 0 or evaluation_episodes <= 0:
        raise ValueError("evaluation settings must be positive")

    _seed_everything(seed)
    env = PacmanEnv()
    agent = DQNAgent()
    replay_buffer = ReplayBuffer(capacity=50_000)

    epsilon_start = 1.0
    epsilon_end = 0.05
    total_steps = 0
    best_score = float("-inf")
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)

    for episode in range(1, episodes + 1):
        state = encode_state(env.reset())
        episode_reward = 0.0
        episode_losses = []
        done = False

        while not done:
            progress = min(total_steps / exploration_steps, 1.0)
            epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)
            valid_actions = env.get_valid_moves(env.player)
            action = agent.select_action(
                state, epsilon=epsilon, valid_actions=valid_actions
            )

            next_state_raw, reward, terminated, truncated, info = env.step(action)
            next_state = encode_state(next_state_raw)
            done = terminated or truncated
            next_valid_actions = (
                env.get_valid_moves(env.player) if not done else []
            )

            replay_buffer.push(
                state, action, reward, next_state, next_valid_actions, done
            )
            state = next_state
            episode_reward += reward
            total_steps += 1

            if len(replay_buffer) >= warmup_steps:
                loss = agent.learn(replay_buffer.sample(batch_size))
                episode_losses.append(loss)

            if total_steps % target_update_frequency == 0:
                agent.sync_target_network()

        avg_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
        print(
            f"Episode: {episode:4d}/{episodes} | "
            f"Score: {info['score']:4d} | Lives: {info['lives']} | "
            f"Pellets left: {info['remaining_pellets']:3d} | "
            f"Reward: {episode_reward:8.2f} | Epsilon: {epsilon:.3f} | "
            f"Avg Loss: {avg_loss:.4f} | Steps: {total_steps}"
        )

        if episode % evaluation_interval == 0 or episode == episodes:
            agent.policy_net.eval()
            mean_score, mean_pellets = _evaluate(
                agent, evaluation_episodes, seed + 1_000_000
            )
            agent.policy_net.train()
            print(
                f"Evaluation after episode {episode}: "
                f"mean score={mean_score:.2f}, "
                f"mean pellets left={mean_pellets:.2f}"
            )
            if mean_score > best_score:
                best_score = mean_score
                torch.save(agent.policy_net.state_dict(), model_file)
                print(f"Saved new best checkpoint to {model_file}")

    print(f"Training complete. Best evaluation score: {best_score:.2f}")


if __name__ == "__main__":
    train()
