
import pygame

from environment.pacman_env import (
    PacmanEnv,
    UP,
    RIGHT,
    DOWN,
    LEFT
)

from environment.maze import (
    MAZE,
    ROWS,
    COLS,
    TILE_SIZE
)


# Initialize Pygame
pygame.init()

WIDTH = COLS * TILE_SIZE
HEIGHT = ROWS * TILE_SIZE + 70

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pac-Man AI Project")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 22)
small_font = pygame.font.SysFont("Arial", 16)


# Colors
BLACK = (0, 0, 0)
BLUE = (30, 50, 220)
YELLOW = (255, 220, 0)
RED = (230, 40, 40)
WHITE = (255, 255, 255)
GREY = (120, 120, 120)


env = PacmanEnv()

current_action = LEFT
running = True


def draw_game():

    screen.fill(BLACK)

    # Draw maze walls
    for r in range(ROWS):
        for c in range(COLS):

            x = c * TILE_SIZE
            y = r * TILE_SIZE

            if MAZE[r][c] == "#":
                pygame.draw.rect(
                    screen,
                    BLUE,
                    (x, y, TILE_SIZE, TILE_SIZE)
                )

    # Draw pellets
    for r, c in env.pellets:

        x = c * TILE_SIZE + TILE_SIZE // 2
        y = r * TILE_SIZE + TILE_SIZE // 2

        pygame.draw.circle(
            screen,
            WHITE,
            (x, y),
            4
        )

    # Draw Pac-Man
    player_r, player_c = env.player

    pygame.draw.circle(
        screen,
        YELLOW,
        (
            player_c * TILE_SIZE + TILE_SIZE // 2,
            player_r * TILE_SIZE + TILE_SIZE // 2
        ),
        TILE_SIZE // 2 - 3
    )

    # Draw ghosts
    for ghost_r, ghost_c in env.ghosts:

        pygame.draw.circle(
            screen,
            RED,
            (
                ghost_c * TILE_SIZE + TILE_SIZE // 2,
                ghost_r * TILE_SIZE + TILE_SIZE // 2
            ),
            TILE_SIZE // 2 - 3
        )

    # Draw status panel
    panel_y = ROWS * TILE_SIZE

    pygame.draw.rect(
        screen,
        BLACK,
        (0, panel_y, WIDTH, 70)
    )

    status = font.render(
        f"Score: {env.score}    Lives: {env.lives}",
        True,
        WHITE
    )

    screen.blit(status, (10, panel_y + 8))

    remaining = small_font.render(
        f"Pellets remaining: {len(env.pellets)}",
        True,
        GREY
    )

    screen.blit(remaining, (10, panel_y + 40))

    if env.done:

        if env.terminated and not env.pellets:
            message = "YOU WIN!"
        elif env.terminated:
            message = "GAME OVER"
        else:
            message = "TIME LIMIT REACHED"

        result = font.render(message, True, YELLOW)

        screen.blit(
            result,
            (WIDTH // 2 - result.get_width() // 2, HEIGHT // 2 - 15)
        )

        restart = small_font.render(
            "Press R to restart or ESC to exit",
            True,
            WHITE
        )

        screen.blit(
            restart,
            (WIDTH // 2 - restart.get_width() // 2, HEIGHT // 2 + 15)
        )

    pygame.display.flip()


# Main game loop
while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            elif event.key == pygame.K_UP:
                current_action = UP

            elif event.key == pygame.K_RIGHT:
                current_action = RIGHT

            elif event.key == pygame.K_DOWN:
                current_action = DOWN

            elif event.key == pygame.K_LEFT:
                current_action = LEFT

            elif event.key == pygame.K_r:
                env.reset()
                current_action = LEFT

    if not env.done:
        env.step(current_action)

    draw_game()

    clock.tick(8)


pygame.quit()
