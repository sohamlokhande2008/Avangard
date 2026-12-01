
import torch
from pathlib import Path

from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state
from agents.dqn import DQNAgent
from agents.replay_buffer import ReplayBuffer


def train(
    episodes=200,
    batch_size=64,
    warmup_steps=1000,
    target_update_frequency=500
):
    env = PacmanEnv()

    agent = DQNAgent()
    replay_buffer = ReplayBuffer(capacity=50000)

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99

    total_steps = 0

    for episode in range(1, episodes + 1):

        state = encode_state(env.reset())

        episode_reward = 0
        done = False

        while not done:

            # Get valid actions for the current state
            valid_actions = env.get_valid_moves(env.player)

            # Select an action
            action = agent.select_action(
                state,
                epsilon=epsilon,
                valid_actions=valid_actions
            )

            # Perform the action
            next_state_raw, reward, terminated, truncated, info = (
                env.step(action)
            )

            next_state = encode_state(next_state_raw)
            done = terminated or truncated

            # Get valid actions for the next state
            next_valid_actions = (
                env.get_valid_moves(env.player)
                if not done
                else []
            )

            # Store all six experience values
            replay_buffer.push(
                state,
                action,
                reward,
                next_state,
                next_valid_actions,
                done
            )

            state = next_state
            episode_reward += reward
            total_steps += 1

            # Train after collecting enough experiences
            if len(replay_buffer) >= max(batch_size, warmup_steps):
                batch = replay_buffer.sample(batch_size)
                agent.learn(batch)

            # Synchronize target network periodically
            if total_steps % target_update_frequency == 0:
                agent.sync_target_network()

        # Reduce exploration
        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

        print(
            f"Episode: {episode:3d}/{episodes} | "
            f"Score: {info['score']:4d} | "
            f"Lives: {info['lives']} | "
            f"Pellets left: {info['remaining_pellets']:3d} | "
            f"Reward: {episode_reward:8.2f} | "
            f"Epsilon: {epsilon:.3f}"
        )

    # Save trained model
    model_directory = Path("models")
    model_directory.mkdir(exist_ok=True)

    torch.save(
        agent.policy_net.state_dict(),
        model_directory / "pacman_dqn.pth"
    )

    print("\nTraining complete!")
    print("Model saved to models/pacman_dqn.pth")


if __name__ == "__main__":
    train()
