
from environment.pacman_env import PacmanEnv, UP


def test_reset():
    env = PacmanEnv()
    state = env.reset()

    assert state["player"] == (1, 1)
    assert state["lives"] == 3
    assert len(state["pellets"]) > 0


def test_invalid_action():
    env = PacmanEnv()

    try:
        env.step(10)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_wall_collision():
    env = PacmanEnv()
    old_position = env.player

    env.step(UP)

    assert env.player == old_position


def test_observation_structure():
    env = PacmanEnv()
    state = env.reset()

    assert "player" in state
    assert "ghosts" in state
    assert "pellets" in state
    assert "lives" in state
    assert "score" in state


def test_step_output():
    env = PacmanEnv()

    state, reward, terminated, truncated, info = env.step(UP)

    assert isinstance(state, dict)
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "score" in info
