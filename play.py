
import pygame
import torch

from environment.pacman_env import PacmanEnv
from environment.state_encoder import encode_state
from environment.maze import MAZE
from agents.dqn import DQNAgent


TILE_SIZE = 40
HUD_HEIGHT = 60
FPS = 8

WALL_COLOR = (30, 60, 200)
PELLET_COLOR = (255, 220, 180)
PLAYER_COLOR = (255, 230, 0)
GHOST_COLOR = (230, 40, 40)
BACKGROUND = (0, 0, 0)


def draw_environment(screen, state, score, lives, font):

    screen.fill(BACKGROUND)

    rows = len(MAZE)
    cols = len(MAZE[0])

    # Draw maze walls
    for r, row in enumerate(MAZE):
        for c, cell in enumerate(row):

            rect = (
                c * TILE_SIZE,
                r * TILE_SIZE,
                TILE_SIZE,
                TILE_SIZE
            )

            if cell == "#":
                pygame.draw.rect(screen, WALL_COLOR, rect)

    # Draw remaining pellets
    for r, c in state["pellets"]:

        center = (
            c * TILE_SIZE + TILE_SIZE // 2,
            r * TILE_SIZE + TILE_SIZE // 2
        )

        pygame.draw.circle(
            screen,
            PELLET_COLOR,
            center,
            4
        )

    # Draw Pac-Man
    player_r, player_c = state["player"]

    player_center = (
        player_c * TILE_SIZE + TILE_SIZE // 2,
        player_r * TILE_SIZE + TILE_SIZE // 2
    )

    pygame.draw.circle(
        screen,
        PLAYER_COLOR,
        player_center,
        15
    )

    # Draw ghosts
    for ghost_r, ghost_c in state["ghosts"]:

        ghost_center = (
            ghost_c * TILE_SIZE + TILE_SIZE // 2,
            ghost_r * TILE_SIZE + TILE_SIZE // 2
        )

        pygame.draw.circle(
            screen,
            GHOST_COLOR,
            ghost_center,
            15
        )

    # Draw HUD
    hud_text = font.render(
        f"Score: {score}     Lives: {lives}",
        True,
        (255, 255, 255)
    )

    screen.blit(
        hud_text,
        (10, rows * TILE_SIZE + 15)
    )

    pygame.display.flip()


def watch_agent():

    pygame.init()

    env = PacmanEnv()
    agent = DQNAgent()

    checkpoint = torch.load(
        "models/pacman_dqn.pth",
        map_location=agent.device,
        weights_only=True
    )

    agent.policy_net.load_state_dict(checkpoint)
    agent.policy_net.eval()

    rows = len(MAZE)
    cols = len(MAZE[0])

    screen = pygame.display.set_mode(
        (cols * TILE_SIZE, rows * TILE_SIZE + HUD_HEIGHT)
    )

    pygame.display.set_caption("Pac-Man DQN")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 28)

    state = env.reset()

    running = True
    episode = 1

    print("Watching trained DQN...")
    print("Press ESC or close the window to exit.")

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        if not running:
            break

        # Encode current state
        encoded_state = encode_state(state)

        # Get valid actions
        valid_actions = env.get_valid_moves(env.player)

        # Greedy action selection
        action = agent.select_action(
            encoded_state,
            epsilon=0.0,
            valid_actions=valid_actions
        )

        # Perform action
        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        state = next_state

        draw_environment(
            screen,
            state,
            info["score"],
            info["lives"],
            font
        )

        done = terminated or truncated

        if done:

            print(
                f"Episode {episode} finished | "
                f"Score: {info['score']} | "
                f"Pellets left: {info['remaining_pellets']}"
            )

            episode += 1
            pygame.time.wait(1000)
            state = env.reset()

        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    watch_agent()
