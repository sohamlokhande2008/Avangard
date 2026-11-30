
from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state


def test_encoded_state_shape():
    env = PacmanEnv()
    state = env.reset()

    encoded = encode_state(state)

    assert encoded.shape == (901,)


def test_encoded_state_values():
    env = PacmanEnv()
    state = env.reset()

    encoded = encode_state(state)

    assert encoded.dtype.name == "float32"
    assert encoded.min() >= 0.0
    assert encoded.max() <= 1.0


def test_player_position_encoding():
    env = PacmanEnv()
    state = env.reset()

    encoded = encode_state(state)

    player_map = encoded[450:675]

    assert player_map[1 * 15 + 1] == 1.0
    assert player_map.sum() == 1.0
