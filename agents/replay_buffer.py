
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
            next_valid_actions,
            done
        )

        self.memory.append(experience)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
