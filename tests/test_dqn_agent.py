
import numpy as np
import torch

from agents.dqn import DQNAgent


def test_agent_selects_valid_action():
    agent = DQNAgent()
    state = np.zeros(901, dtype=np.float32)

    action = agent.select_action(state, epsilon=0)

    assert action in [0, 1, 2, 3]


def test_agent_explores():
    agent = DQNAgent()
    state = np.zeros(901, dtype=np.float32)

    action = agent.select_action(state, epsilon=1)

    assert action in [0, 1, 2, 3]


def test_target_network_initially_matches_policy():
    agent = DQNAgent()

    for policy_param, target_param in zip(
        agent.policy_net.parameters(),
        agent.target_net.parameters()
    ):
        assert torch.equal(policy_param, target_param)


def test_target_network_sync():
    agent = DQNAgent()

    with torch.no_grad():
        for param in agent.policy_net.parameters():
            param.add_(1.0)

    agent.sync_target_network()

    for policy_param, target_param in zip(
        agent.policy_net.parameters(),
        agent.target_net.parameters()
    ):
        assert torch.equal(policy_param, target_param)


def test_agent_learns_from_batch():
    agent = DQNAgent()

    batch = []

    for _ in range(8):
        state = np.random.rand(901).astype(np.float32)
        next_state = np.random.rand(901).astype(np.float32)

        batch.append((
            state,
            1,
            1.0,
            next_state,
            [0, 1, 2, 3],
            False
        ))

    loss = agent.learn(batch)

    assert isinstance(loss, float)
    assert np.isfinite(loss)
