
import random
from collections import deque


class ReplayBuffer:

    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        next_valid_actions,
        done
    ):
        experience = (
            state,
            action,
            reward,
            next_state,
            tuple(next_valid_actions)
            if next_valid_actions is not None
            else None,
            done
        )

        self.memory.append(experience)

    def sample(self, batch_size):
        if batch_size > len(self.memory):
            raise ValueError("Not enough experiences to sample")

        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
