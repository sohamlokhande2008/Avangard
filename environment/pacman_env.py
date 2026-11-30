
import random
from .maze import MAZE, ROWS, COLS

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

DIRECTIONS = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1)
}


class PacmanEnv:

    def __init__(self):
        self.initial_lives = 3
        self.max_steps = 3000
        self.reset()

    def reset(self):
        self.grid = [list(row) for row in MAZE]

        self.player_start = (1, 1)
        self.ghost_starts = [(8, 7), (13, 1)]

        self.player = self.player_start
        self.ghosts = list(self.ghost_starts)

        self.lives = self.initial_lives
        self.score = 0
        self.steps = 0

        self.pellets = {
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if self.grid[r][c] == "."
        }

        self.terminated = False
        self.truncated = False
        self.done = False

        return self.get_state()

    def get_state(self):
        return {
            "player": self.player,
            "ghosts": list(self.ghosts),
            "pellets": set(self.pellets),
            "lives": self.lives,
            "score": self.score
        }

    def is_wall(self, position):
        r, c = position

        if not (0 <= r < ROWS and 0 <= c < COLS):
            return True

        return self.grid[r][c] == "#"

    def get_valid_moves(self, position):
        valid_moves = []

        for action, (dr, dc) in DIRECTIONS.items():
            new_position = (
                position[0] + dr,
                position[1] + dc
            )

            if not self.is_wall(new_position):
                valid_moves.append(action)

        return valid_moves

    def move_ghosts(self):
        for i, ghost in enumerate(self.ghosts):
            valid_moves = self.get_valid_moves(ghost)

            if not valid_moves:
                continue

            action = random.choice(valid_moves)
            dr, dc = DIRECTIONS[action]

            self.ghosts[i] = (
                ghost[0] + dr,
                ghost[1] + dc
            )

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode ended. Call reset().")

        if action not in DIRECTIONS:
            raise ValueError("Invalid action")

        reward = -0.01

        old_player = self.player

        dr, dc = DIRECTIONS[action]

        new_position = (
            self.player[0] + dr,
            self.player[1] + dc
        )

        if not self.is_wall(new_position):
            self.player = new_position

        # Collect pellet
        if self.player in self.pellets:
            self.pellets.remove(self.player)
            self.score += 10
            reward += 1

        # Move ghosts
        old_ghosts = list(self.ghosts)
        self.move_ghosts()

        # Detect collisions, including crossing paths
        collision = self.player in self.ghosts

        for old_ghost, new_ghost in zip(old_ghosts, self.ghosts):
            if old_player == new_ghost and self.player == old_ghost:
                collision = True

        if collision:
            self.lives -= 1
            reward -= 10

            if self.lives <= 0:
                self.terminated = True
            else:
                self.player = self.player_start
                self.ghosts = list(self.ghost_starts)

        # Win condition
        if not self.pellets and not self.terminated:
            reward += 50
            self.terminated = True

        self.steps += 1

        # Time limit
        if self.steps >= self.max_steps and not self.terminated:
            self.truncated = True

        self.done = self.terminated or self.truncated

        info = {
            "score": self.score,
            "lives": self.lives,
            "remaining_pellets": len(self.pellets)
        }

        return (
            self.get_state(),
            reward,
            self.terminated,
            self.truncated,
            info
        )
