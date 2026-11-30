
import torch

from agents.dqn import DQN


def test_network_output_shape():
    model = DQN()

    sample_input = torch.randn(1, 901)

    output = model(sample_input)

    assert output.shape == (1, 4)


def test_network_batch_input():
    model = DQN()

    sample_input = torch.randn(8, 901)

    output = model(sample_input)

    assert output.shape == (8, 4)


def test_network_has_trainable_parameters():
    model = DQN()

    parameters = list(model.parameters())

    assert len(parameters) > 0
    assert all(parameter.requires_grad for parameter in parameters)


def test_network_output_is_finite():
    model = DQN()

    sample_input = torch.randn(1, 901)

    output = model(sample_input)

    assert torch.isfinite(output).all()
