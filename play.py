import pygame
import torch
from environment.pacman_env import PacmanEnv
from agents.dqn import DQNAgent

TILE_SIZE = 40

def watch_agent(seed: int = 20005):
    pygame.init()
    env = PacmanEnv()
    state, _ = env.reset(seed=seed)
    rows, cols = env.grid.shape
    screen = pygame.display.set_mode((cols * TILE_SIZE, rows * TILE_SIZE))
    pygame.display.set_caption("Pac-Man DQN Replica")
    clock = pygame.time.Clock()

    agent = DQNAgent(state_dim=20, action_dim=4)
    agent.policy_net.load_state_dict(torch.load("models/pacman_dqn.pth", map_location=agent.device))
    agent.policy_net.eval()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        action = agent.select_action(state, epsilon=0.03, valid_actions=env.get_valid_actions())
        state, _, terminated, truncated, info = env.step(action)

        screen.fill((0, 0, 0))
        for r in range(rows):
            for c in range(cols):
                rect = (c * TILE_SIZE, r * TILE_SIZE, TILE_SIZE, TILE_SIZE)
                if env.grid[r, c] == 1:
                    pygame.draw.rect(screen, (30, 60, 200), rect)
                elif env.grid[r, c] == 2:
                    pygame.draw.circle(screen, (255, 220, 180), (c * TILE_SIZE + 20, r * TILE_SIZE + 20), 4)
                elif env.grid[r, c] == 3:
                    pygame.draw.circle(screen, (255, 180, 100), (c * TILE_SIZE + 20, r * TILE_SIZE + 20), 9)

        pr, pc = env.pacman_pos
        pygame.draw.circle(screen, (255, 230, 0), (pc * TILE_SIZE + 20, pr * TILE_SIZE + 20), 15)

        ghost_color = (80, 150, 255) if env.frightened_timer > 0 else (230, 40, 40)
        for gr, gc in env.ghosts:
            pygame.draw.circle(screen, ghost_color, (gc * TILE_SIZE + 20, gr * TILE_SIZE + 20), 15)

        pygame.display.flip()
        clock.tick(15)

        if terminated or truncated:
            print(f"Episode finished! Final Score: {info['score']} | Lives left: {info['lives']}")
            seed += 1
            state, _ = env.reset(seed=seed)

    pygame.quit()

if __name__ == "__main__":
    watch_agent()