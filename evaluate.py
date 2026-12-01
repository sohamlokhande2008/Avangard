
import random
import numpy as np
import torch

from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state
from agents.dqn import DQNAgent



def run_benchmark(use_trained=True, num_episodes=20):

    env = PacmanEnv()
    agent = DQNAgent()

    if use_trained:
        checkpoint = torch.load(
            "models/pacman_dqn.pth",
            map_location=agent.device,
            weights_only=True
        )
        agent.policy_net.load_state_dict(checkpoint)
        agent.policy_net.eval()

    scores = []
    remaining_pellets = []

    for episode in range(num_episodes):

        episode_seed = 20000 + episode

        # Environment randomness: ghost movement
        random.seed(episode_seed)

        # Separate randomness for the random baseline
        policy_rng = random.Random(episode_seed + 100000)

        state = encode_state(env.reset())
        done = False

        while not done:

            valid_actions = env.get_valid_moves(env.player)

            if use_trained:
                action = agent.select_action(
                    state,
                    epsilon=0.0,
                    valid_actions=valid_actions
                )
            else:
                action = policy_rng.choice(valid_actions)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = encode_state(next_state)
            done = terminated or truncated

        scores.append(info["score"])
        remaining_pellets.append(info["remaining_pellets"])

        print(
            f"Episode {episode + 1:2d}/{num_episodes} | "
            f"Score: {info['score']:4d} | "
            f"Pellets left: {info['remaining_pellets']:3d}"
        )

    return {
        "average_score": float(np.mean(scores)),
        "minimum_score": float(np.min(scores)),
        "maximum_score": float(np.max(scores)),
        "average_pellets_left": float(np.mean(remaining_pellets))
    }



if __name__ == "__main__":

    print("\nEvaluating random baseline...")
    random_results = run_benchmark(
        use_trained=False,
        num_episodes=20
    )

    print("\nEvaluating trained DQN...")
    dqn_results = run_benchmark(
        use_trained=True,
        num_episodes=20
    )

    print("\n========== COMPARISON ==========")

    print(
        f"Random baseline average: "
        f"{random_results['average_score']:.2f}"
    )

    print(
        f"Trained DQN average:     "
        f"{dqn_results['average_score']:.2f}"
    )

    print(
        f"Random pellets left:     "
        f"{random_results['average_pellets_left']:.2f}"
    )

    print(
        f"DQN pellets left:        "
        f"{dqn_results['average_pellets_left']:.2f}"
    )

