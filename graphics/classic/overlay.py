# "What the agent thinks": on every cell, how much the agent wants to build there.
# Blue = a tower, orange = a wall, brighter = it likes it more.
# The number is how much it likes the cell (100 = its favourite move).
# The yellow ring is the move it will make. Press T in the window to turn it off.

import math

import pygame

from graphics.classic.decor import center
from graphics.classic.sprites import CELL


def draw_overlay(board, env, scores, font):
    n = env.n_cells
    shade = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
    best = None
    for action in env.legal_actions():
        if best is None or scores[action] > scores[best]:
            best = action
    for r in range(env.height):
        for c in range(env.width):
            index = r * env.width + c
            tower = scores[n + index]
            wall = scores[index]
            if tower < 0.02 and wall < 0.02:
                continue
            shade.fill((0, 0, 0, 0))
            # the square root makes weak second choices still visible
            if tower >= wall:
                shade.fill((70, 140, 255, int(40 + 150 * math.sqrt(tower))))
            else:
                shade.fill((255, 150, 50, int(40 + 150 * math.sqrt(wall))))
            board.blit(shade, (c * CELL, r * CELL))
            text = f"{int(100 * max(tower, wall))}"
            board.blit(font.render(text, True, (34, 26, 30)), (c * CELL + 5, r * CELL + 4))
            board.blit(font.render(text, True, (255, 255, 255)), (c * CELL + 3, r * CELL + 2))
    if best is None:
        return
    start = int(100 * scores[env.start_action])
    text = f"start the wave: {start}"
    if best == env.start_action:
        text = "next: START THE WAVE"
    label = font.render(text, True, (255, 230, 90))
    y = board.get_height() - label.get_height() - 6
    pygame.draw.rect(board, (34, 26, 30), (0, y - 4, label.get_width() + 16, label.get_height() + 10))
    board.blit(label, (8, y))
    if best == env.start_action:
        return
    index = best % n
    cell = (index // env.width, index % env.width)
    pygame.draw.circle(board, (255, 230, 90), center(cell), CELL // 2 - 2, 3)
