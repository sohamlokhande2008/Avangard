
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
        learning_rate=0.0005,
        gamma=0.99
    ):
        self.device = torch.device("cpu")

        self.input_size = input_size
        self.output_size = output_size

        self.policy_net = DQN(input_size, output_size).to(self.device)
        self.target_net = DQN(input_size, output_size).to(self.device)

        self.sync_target_network()
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()
        self.gamma = gamma

    def select_action(self, state, epsilon=0.0, valid_actions=None):

        if valid_actions is not None:
            if len(valid_actions) == 0:
                raise ValueError("No valid actions available")

            if any(a < 0 or a >= self.output_size for a in valid_actions):
                raise ValueError("Invalid action index")

        if random.random() < epsilon:
            if valid_actions is not None:
                return random.choice(valid_actions)

            return random.randrange(self.output_size)

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        if state_tensor.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} state features, "
                f"received {state_tensor.shape[1]}"
            )

        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0)

        if valid_actions is not None:
            mask = torch.zeros(
                self.output_size,
                dtype=torch.bool,
                device=self.device
            )
            mask[valid_actions] = True
            q_values[~mask] = float("-inf")

        return int(q_values.argmax().item())

    def sync_target_network(self):
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    def learn(self, batch):

        if not batch:
            raise ValueError("Cannot learn from an empty batch")

        if len(batch[0]) != 6:
            raise ValueError(
                "Expected experiences containing: "
                "state, action, reward, next_state, "
                "next_valid_actions, done"
            )

        states, actions, rewards, next_states, next_valid_actions, dones = zip(*batch)

        states = torch.as_tensor(
            np.asarray(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            np.asarray(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        if states.ndim != 2 or states.shape[1] != self.input_size:
            raise ValueError("Incorrect state dimensions")

        if next_states.shape != states.shape:
            raise ValueError("Next-state dimensions do not match")

        if torch.any(actions < 0) or torch.any(actions >= self.output_size):
            raise ValueError("Batch contains invalid action indices")

        # Current Q-values
        current_q_values = self.policy_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Double DQN target calculation
        with torch.no_grad():

            next_policy_q = self.policy_net(next_states)

            next_target_q = self.target_net(next_states)

            next_q_values = torch.zeros(
                len(batch),
                dtype=torch.float32,
                device=self.device
            )

            for i, valid_actions in enumerate(next_valid_actions):

                if dones[i].item() == 1:
                    continue

                if not valid_actions:
                    raise ValueError(
                        f"Experience {i} is non-terminal "
                        "but has no valid next actions"
                    )

                if any(
                    a < 0 or a >= self.output_size
                    for a in valid_actions
                ):
                    raise ValueError(
                        f"Experience {i} contains invalid next actions"
                    )

                valid_indices = torch.as_tensor(
                    valid_actions,
                    dtype=torch.long,
                    device=self.device
                )

                # Policy network selects the best valid action
                best_action = valid_indices[
                    next_policy_q[i, valid_indices].argmax()
                ]

                # Target network evaluates that action
                next_q_values[i] = next_target_q[i, best_action]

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
