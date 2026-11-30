from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state
from agents.dqn import DQNAgent


def evaluate(episodes=10):
    env = PacmanEnv()
    agent = DQNAgent()

    agent.policy_net.load_state_dict(
        __import__("torch").load(
            "models/pacman_dqn.pth",
            map_location=agent.device
        )
    )

    for episode in range(1, episodes + 1):
        state = encode_state(env.reset())
        done = False
        total_reward = 0

        while not done:
            valid_actions = env.get_valid_moves(env.player)

            action = agent.select_action(
                state,
                epsilon=0,
                valid_actions=valid_actions
            )
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = encode_state(next_state)
            total_reward += reward
            done = terminated or truncated

        print(
            f"Evaluation {episode:2d}/{episodes} | "
            f"Score: {info['score']:4d} | "
            f"Lives: {info['lives']} | "
            f"Pellets left: {info['remaining_pellets']:3d} | "
            f"Reward: {total_reward:8.2f}"
        )


if __name__ == "__main__":
    evaluate()