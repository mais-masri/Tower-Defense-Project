# How the pixel art gets its depth. Light comes from the top left. For a round shape
# (a ball, a tower, a tree trunk) every pixel gets a brightness from how much it faces
# the light, and that brightness is turned into one of the material's few shades.
# Where the brightness falls between two shades, a fixed 4 x 4 pattern ("ordered
# dithering") mixes them pixel by pixel, the way hand-made pixel art does, so the
# shading looks smooth without using new colors.

import math

import pygame

from graphics.medieval.palette import OUTLINE

LIGHT = (-0.55, -0.62, 0.56)   # from the left, from above, and towards the viewer
_n = math.sqrt(sum(v * v for v in LIGHT))
LIGHT = tuple(v / _n for v in LIGHT)

BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]


def tone(value, shades, x, y):
    # a brightness from 0 to 1 as one of the shades, dithered between neighbours
    value = max(0.0, min(1.0, value))
    scaled = value * (len(shades) - 1)
    base = int(scaled)
    if base >= len(shades) - 1:
        return shades[-1]
    if scaled - base > (BAYER[y % 4][x % 4] + 0.5) / 16:
        base += 1
    return shades[base]


def put(s, x, y, color):
    x, y = int(x), int(y)
    if 0 <= x < s.get_width() and 0 <= y < s.get_height():
        s.set_at((x, y), color)


def lit(nx, ny, nz, ambient=0.18, strength=1.0):
    d = nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]
    return ambient + (1 - ambient) * max(0.0, d) * strength


def grain(x, y):
    # a fixed "random" number from -0.5 to 0.5 for every pixel (for leaves, rock, fur)
    n = (x * 73856093) ^ (y * 19349663) ^ 0x5bd1e995
    return ((n * 2654435761) % 1000) / 1000 - 0.5


def ball(s, cx, cy, rx, ry, shades, ambient=0.18, bright=1.0, keep=None, rough=0.0):
    # a shaded ball (or egg); keep(x, y) can skip pixels; rough adds grain
    for y in range(int(cy - ry) - 1, int(cy + ry) + 2):
        for x in range(int(cx - rx) - 1, int(cx + rx) + 2):
            nx = (x + 0.5 - cx) / rx
            ny = (y + 0.5 - cy) / ry
            d = nx * nx + ny * ny
            if d > 1 or (keep is not None and not keep(x, y)):
                continue
            nz = math.sqrt(1 - d)
            put(s, x, y, tone(lit(nx, ny, nz, ambient) * bright + rough * grain(x, y), shades, x, y))


def column(s, x0, x1, y0, y1, shades, ambient=0.2, bright=1.0):
    # a shaded upright cylinder from x0 to x1 (a tower, a trunk, a stake)
    cx = (x0 + x1 + 1) / 2
    r = (x1 - x0 + 1) / 2
    for x in range(x0, x1 + 1):
        nx = (x + 0.5 - cx) / r
        nz = math.sqrt(max(0.0, 1 - nx * nx))
        value = lit(nx, -0.25, nz, ambient) * bright
        for y in range(y0, y1 + 1):
            put(s, x, y, tone(value, shades, x, y))


def column_value(x, x0, x1, ambient=0.2):
    cx = (x0 + x1 + 1) / 2
    r = (x1 - x0 + 1) / 2
    nx = (x + 0.5 - cx) / r
    nz = math.sqrt(max(0.0, 1 - nx * nx))
    return lit(nx, -0.25, nz, ambient)


def bricks(s, x0, x1, y0, y1, shades, brick_w=6, brick_h=4, seed=0, ambient=0.22, flat=False, span=None,
           bright=0.0):
    # a wall of stone blocks, shaded as a cylinder (or flat): every block gets a lit
    # top edge, a dark bottom edge and dark mortar around it. span = the left and right
    # edge of the whole round wall, when this piece is only part of it (a merlon)
    import random
    a, b = span if span else (x0, x1)
    rng = random.Random(seed)
    jitter = {}
    for y in range(y0, y1 + 1):
        row = (y - y0) // brick_h
        in_row = (y - y0) % brick_h
        shift = (brick_w // 2) * (row % 2)
        for x in range(x0, x1 + 1):
            col = (x - x0 + shift) // brick_w
            in_col = (x - x0 + shift) % brick_w
            if (row, col) not in jitter:
                jitter[(row, col)] = rng.uniform(-0.07, 0.07)
            value = (0.62 - 0.12 * (x - a) / max(1, b - a) if flat else column_value(x, a, b, ambient))
            value += jitter[(row, col)] + bright
            if in_row == brick_h - 1 or in_col == 0:
                value -= 0.30                                # mortar
            elif in_row == 0:
                value += 0.14                                # lit top edge of the block
            elif in_row == brick_h - 2:
                value -= 0.08
            put(s, x, y, tone(value, shades, x, y))


def outline(s, color=OUTLINE):
    # a 1 pixel dark line around everything that is not see-through
    w, h = s.get_size()
    out = s.copy()
    for y in range(h):
        for x in range(w):
            if s.get_at((x, y)).a == 0:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and s.get_at((nx, ny)).a > 0:
                        out.set_at((x, y), color)
                        break
    return out


def new(w, h):
    return pygame.Surface((w, h), pygame.SRCALPHA)
