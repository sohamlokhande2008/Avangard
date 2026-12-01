
import numpy as np

from agents.replay_buffer import ReplayBuffer


def test_push_experience():
    buffer = ReplayBuffer()

    state = np.zeros(901)
    next_state = np.ones(901)

    buffer.push(state, 1, 1.0, next_state, [], False)

    assert len(buffer) == 1


def test_sample_experiences():
    buffer = ReplayBuffer()

    for i in range(20):
        buffer.push(
            np.zeros(901),
            i % 4,
            1.0,
            np.ones(901),
            [0, 1, 2, 3],
            False
        )

    batch = buffer.sample(5)

    assert len(batch) == 5


def test_buffer_capacity():
    buffer = ReplayBuffer(capacity=5)

    for i in range(10):
        buffer.push(i, 0, 1.0, i + 1, [0, 1, 2, 3], False)

    assert len(buffer) == 5


def test_insufficient_samples():
    buffer = ReplayBuffer()

    buffer.push(1, 0, 1.0, 2, [0, 1, 2, 3], False)

    try:
        buffer.sample(5)
        assert False, "Expected ValueError"
    except ValueError:
        pass
