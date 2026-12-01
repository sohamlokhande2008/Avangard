
import numpy as np

from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state
from agents.dqn import DQNAgent
from agents.replay_buffer import ReplayBuffer


def test_dqn_integration():
    env = PacmanEnv()
    agent = DQNAgent()
    buffer = ReplayBuffer()

    state = encode_state(env.reset())

    assert state.shape == (901,)

    valid_actions = env.get_valid_moves(env.player)
    action = agent.select_action(
        state,
        epsilon=0.5,
        valid_actions=valid_actions
    )

    next_state_raw, reward, terminated, truncated, info = env.step(action)
    next_state = encode_state(next_state_raw)
    done = terminated or truncated

    next_valid_actions = (
        env.get_valid_moves(env.player) if not done else []
    )

    buffer.push(
        state,
        action,
        reward,
        next_state,
        next_valid_actions,
        done
    )

    # Add enough experiences for a small learning batch
    while len(buffer) < 64:
        buffer.push(
            state,
            action,
            reward,
            next_state,
            next_valid_actions,
            done
        )

    loss = agent.learn(buffer.sample(64))

    assert np.isfinite(loss)
    assert loss >= 0

    print("DQN integration test passed. Loss:", loss)


if __name__ == "__main__":
    test_dqn_integration()
