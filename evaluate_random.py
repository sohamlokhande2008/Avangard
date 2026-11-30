
import random

from environment.pacman_env import PacmanEnv


def evaluate_random(episodes=10):
    env = PacmanEnv()

    scores = []

    for episode in range(1, episodes + 1):
        env.reset()
        done = False
        total_reward = 0

        while not done:
            valid_moves = env.get_valid_moves(env.player)

            action = random.choice(valid_moves)

            _, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

        scores.append(info["score"])

        print(
            f"Random {episode:2d}/{episodes} | "
            f"Score: {info['score']:4d} | "
            f"Lives: {info['lives']} | "
            f"Pellets left: {info['remaining_pellets']:3d} | "
            f"Reward: {total_reward:8.2f}"
        )

    print(f"\nAverage random score: {sum(scores) / len(scores):.2f}")


if __name__ == "__main__":
    evaluate_random()
