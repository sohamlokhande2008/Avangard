
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):
    def __init__(self, input_size=901, output_size=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_size)
        )

    def forward(self, state):
        return self.network(state)


class DQNAgent:
    def __init__(
        self,
        input_size=901,
        output_size=4,
        learning_rate=0.001,
        gamma=0.99
    ):
        self.device = torch.device("cpu")

        self.policy_net = DQN(input_size, output_size).to(self.device)
        self.target_net = DQN(input_size, output_size).to(self.device)

        self.sync_target_network()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()
        self.gamma = gamma
        self.output_size = output_size

    def select_action(self, state, epsilon=0.0, valid_actions=None):

        if valid_actions is not None and len(valid_actions) == 0:
            raise ValueError("No valid actions available")

        # Exploration
        if random.random() < epsilon:
            if valid_actions is not None:
                return random.choice(valid_actions)
            return random.randrange(self.output_size)

        # Exploitation
        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0)

        # Mask invalid actions
        if valid_actions is not None:
            masked_q_values = torch.full_like(
                q_values, float("-inf")
            )
            masked_q_values[valid_actions] = q_values[valid_actions]
            q_values = masked_q_values

        return int(torch.argmax(q_values).item())

    def sync_target_network(self):
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    def learn(self, batch):
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        current_q_values = self.policy_net(states).gather(
            1, actions
        ).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(
                dim=1
            )[0]

            target_q_values = rewards + (
                self.gamma * next_q_values * (1 - dones)
            )

        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        return float(loss.item())
