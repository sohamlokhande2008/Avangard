
import numpy as np

from .maze import MAZE, ROWS, COLS


def encode_state(state):
    """
    Convert the Pac-Man game state into a numerical vector.

    Output:
        NumPy array of shape (901,)
    """

    # 1. Wall map
    walls = np.array([
        [1.0 if MAZE[r][c] == "#" else 0.0
         for c in range(COLS)]
        for r in range(ROWS)
    ], dtype=np.float32)

    # 2. Pellet map
    pellets = np.zeros((ROWS, COLS), dtype=np.float32)

    for r, c in state["pellets"]:
        pellets[r, c] = 1.0

    # 3. Player map
    player = np.zeros((ROWS, COLS), dtype=np.float32)

    player_r, player_c = state["player"]
    player[player_r, player_c] = 1.0

    # 4. Ghost map
    ghosts = np.zeros((ROWS, COLS), dtype=np.float32)

    for r, c in state["ghosts"]:
        ghosts[r, c] = 1.0

    # 5. Normalize lives
    lives = np.array(
        [state["lives"] / 3.0],
        dtype=np.float32
    )

    # Combine all representations
    encoded = np.concatenate([
        walls.flatten(),
        pellets.flatten(),
        player.flatten(),
        ghosts.flatten(),
        lives
    ])

    return encoded
