# The ground on the small board: pixel grass with flowers (made once), a cobblestone
# road where the enemies walk, then the rocks, walls, the enemy camp and the castle.
# Also the dark edge around the board and the blue glow of a tower's range.

import random

import pygame

from td.coverage import tower_area
from graphics.classic.sprites import CELL, LOW, draw_camp, draw_castle, draw_rock, draw_wall

GRASS = [(84, 140, 64), (76, 130, 58), (92, 150, 70)]
TUFT = (112, 170, 80)
BUSH = (54, 100, 46)
FLOWERS = [(236, 210, 100), (220, 120, 150), (238, 236, 226)]
ROAD_EDGE = (96, 78, 60)
ROAD = (150, 130, 104)
COBBLES = [(124, 106, 86), (172, 154, 126)]


def center(cell):
    # the middle of a cell on the screen
    return (cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL // 2)


def low_center(cell):
    # the middle of a cell on the small board
    return (cell[1] * LOW + LOW // 2, cell[0] * LOW + LOW // 2)


def make_grass(height, width):
    surface = pygame.Surface((width * LOW, height * LOW))
    rng = random.Random(3)
    for y in range(height * LOW):
        for x in range(width * LOW):
            shade = 0
            roll = rng.random()
            if roll < 0.25:
                shade = 1
            elif roll < 0.35:
                shade = 2
            surface.set_at((x, y), GRASS[shade])
    for i in range(width * height * 3):   # little tufts of grass
        x = rng.randrange(width * LOW)
        y = rng.randrange(1, height * LOW)
        surface.set_at((x, y), TUFT)
        surface.set_at((x, y - 1), TUFT)
    for i in range(width * height // 4):   # small bushes
        x = rng.randrange(1, width * LOW - 3)
        y = rng.randrange(1, height * LOW - 2)
        pygame.draw.rect(surface, BUSH, (x, y, 3, 2))
        surface.set_at((x + 1, y - 1), BUSH)
        surface.set_at((x + 1, y), TUFT)
    for i in range(width * height // 2):   # flowers
        x = rng.randrange(width * LOW)
        y = rng.randrange(height * LOW)
        surface.set_at((x, y), FLOWERS[rng.randrange(len(FLOWERS))])
    return surface


def make_vignette(height, width):
    board_width = width * CELL
    board_height = height * CELL
    surface = pygame.Surface((board_width, board_height), pygame.SRCALPHA)
    bands = 30
    for i in range(bands):
        alpha = int(5 * (bands - i) / bands * 4)
        rect = (i * 2, i * 2, board_width - 4 * i, board_height - 4 * i)
        pygame.draw.rect(surface, (0, 0, 0, alpha), rect, 2)
    return surface


def draw_road(low, path):
    # a square for every cell of the path and a strip to the cell before it,
    # first wide in the edge color, then a bit narrower in the road color
    for color, size in [(ROAD_EDGE, 12), (ROAD, 10)]:
        for i in range(len(path)):
            x, y = low_center(path[i])
            pygame.draw.rect(low, color, (x - size // 2, y - size // 2, size, size))
            if i > 0:
                px, py = low_center(path[i - 1])
                left = min(x, px) - size // 2
                top = min(y, py) - size // 2
                pygame.draw.rect(low, color, (left, top, abs(x - px) + size,
                                              abs(y - py) + size))
    for cell in path:
        rng = random.Random(cell[0] * 100 + cell[1])   # the same cobbles every frame
        x, y = low_center(cell)
        for i in range(7):
            spot = (x + rng.randrange(-4, 5), y + rng.randrange(-4, 5))
            low.set_at(spot, COBBLES[rng.randrange(len(COBBLES))])


def draw_ground(low, env, grass, hurt):
    # everything under the towers and the enemies
    low.blit(grass, (0, 0))
    draw_road(low, env.path)
    for r in range(env.height):
        for c in range(env.width):
            if env.rocks[r, c]:
                draw_rock(low, (r, c))
            elif env.walls[r, c]:
                draw_wall(low, (r, c))
    draw_camp(low, env.spawn)
    draw_castle(low, env.base, hurt)


def draw_hover(board, env, hover):
    # where a tower on the cell under the mouse could shoot
    if hover is None:
        return
    glow = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
    glow.fill((90, 150, 255, 70))
    for cell in tower_area(hover, env.height, env.width):
        board.blit(glow, (cell[1] * CELL, cell[0] * CELL))
