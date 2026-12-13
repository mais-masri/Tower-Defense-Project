# The ground: grass with tufts and flowers, the dirt road the enemies walk on, and a
# forest edge along the top of the board. Drawn once in tiny pixels and kept.
# The road is "auto-tiled": where a road tile meets grass, a ragged lip of grass
# hangs over the edge with a dark line under it, and inside corners get a small
# tuft, so the road looks worn into the field instead of pasted on it.

import random

import numpy as np
import pygame

from graphics.art import value_noise
from graphics.medieval.palette import DIRT, GRASS, LEAF, OUTLINE, STONE, WHITE
from graphics.medieval.sprites import put

T = 16        # pixels per tile
TOP = 10      # rows of forest edge above the board

_cache = {}


def grass(height, width):
    key = ("grass", height, width)
    if key in _cache:
        return _cache[key]
    h, w = height * T + TOP, width * T
    noise = value_noise(h, w, 2.0, seed=4, octaves=3)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    shades = np.array(GRASS)
    index = np.digitize(noise, [0.36, 0.5, 0.66])           # 4 bands of green
    rgb[:] = shades[np.clip(index, 0, 3)]
    rng = np.random.default_rng(8)                          # pixel dither
    speck = rng.random((h, w))
    rgb[speck < 0.05] = GRASS[1]
    rgb[speck > 0.96] = GRASS[3]
    surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    r = random.Random(3)
    for i in range(w * h // 70):                            # tufts
        x, y = r.randrange(w), r.randrange(TOP, h)
        put(surface, x, y, GRASS[4])
        put(surface, x - 1, y + 1, GRASS[3])
        put(surface, x + 1, y + 1, GRASS[3])
        put(surface, x, y + 1, GRASS[1])
    for i in range(w * h // 420):                           # flowers
        x, y = r.randrange(w), r.randrange(TOP, h)
        color = r.choice([(236, 92, 84), (246, 214, 92), WHITE, (176, 136, 230)])
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            put(surface, x + dx, y + dy, color)
        put(surface, x, y, (250, 230, 120))
    for i in range(w * h // 900):                           # pebbles
        x, y = r.randrange(w), r.randrange(TOP, h)
        put(surface, x, y, STONE[3])
        put(surface, x + 1, y, STONE[2])
        put(surface, x, y + 1, STONE[1])
    forest_edge(surface, w, r)
    _cache[key] = surface
    return surface


def forest_edge(surface, w, r):
    # dark woods along the top, with round bushes in front
    pygame.draw.rect(surface, LEAF[0], (0, 0, w, TOP))
    for x in range(-4, w + 4, 7):
        cx = x + r.randint(-1, 1)
        cy = TOP - 2 + r.randint(-1, 1)
        rad = r.randint(4, 6)
        pygame.draw.circle(surface, LEAF[1], (cx, cy), rad)
        pygame.draw.circle(surface, LEAF[2], (cx - 1, cy - 1), rad - 2)
        put(surface, cx - 2, cy - 3, LEAF[3])
        put(surface, cx - 1, cy - 3, LEAF[4])
    for x in range(w):
        put(surface, x, TOP, OUTLINE if x % 3 else LEAF[0])


def road(env):
    key = ("road", tuple(env.path), env.height, env.width)
    if key in _cache:
        return _cache[key]
    h, w = env.height * T + TOP, env.width * T
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    on_path = set(env.path)
    r = random.Random(11)
    for (row, col) in env.path:
        x0, y0 = col * T, row * T + TOP
        for y in range(T):                                  # packed dirt with specks
            for x in range(T):
                v = r.random()
                color = DIRT[2] if v < 0.80 else DIRT[1] if v < 0.92 else DIRT[3]
                s.set_at((x0 + x, y0 + y), color)
        for i in range(2):                                  # small stones in the road
            x, y = x0 + r.randint(2, 13), y0 + r.randint(2, 13)
            put(s, x, y, DIRT[4])
            put(s, x + 1, y, DIRT[3])
            put(s, x, y + 1, DIRT[0])

        def path_at(dr, dc):
            return (row + dr, col + dc) in on_path

        for side, (dr, dc) in {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}.items():
            if path_at(dr, dc):
                continue
            for i in range(T):                              # the grass lip on this side
                depth = 1 + (r.random() < 0.45) + (r.random() < 0.15)
                for d in range(depth + 1):
                    color = GRASS[2] if d < depth - 1 else GRASS[3] if d < depth else DIRT[0]
                    if side == "up":
                        put(s, x0 + i, y0 + d, color)
                    elif side == "down":
                        put(s, x0 + i, y0 + T - 1 - d, color if d < depth else DIRT[1])
                    elif side == "left":
                        put(s, x0 + d, y0 + i, color)
                    else:
                        put(s, x0 + T - 1 - d, y0 + i, color if d < depth else DIRT[1])
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):  # inside corners
            if path_at(dr, 0) and path_at(0, dc) and not path_at(dr, dc):
                cx = x0 if dc < 0 else x0 + T - 2
                cy = y0 if dr < 0 else y0 + T - 2
                for x in range(cx, cx + 2):
                    for y in range(cy, cy + 2):
                        put(s, x, y, GRASS[3])
    _cache[key] = s
    return s
