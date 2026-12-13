# The pixel-art pictures. Every sprite is drawn pixel by pixel on a tiny surface
# (a tile is 16 x 16 pixels) with the colors of palette.py, shaded as if the light
# comes from the top left, and then gets a dark outline. They are made once and kept.
#
# Tall things (towers, trees, the castle, palisades) are taller than a tile: their
# feet stand on the tile and their top reaches into the row above, which gives the
# game a slightly 3D, top-down-at-an-angle look.

import math
import random

import pygame

from graphics.medieval.palette import (BLUE, CLOTH, FIRE, GOBLIN, GOLD, LEAF, METAL, NIGHT, OUTLINE,
                                       RED, SKIN, STONE, TROLL, WHITE, WOOD)

_cache = {}


# ---------- small tools ----------

def new(w, h):
    return pygame.Surface((w, h), pygame.SRCALPHA)


def put(s, x, y, color):
    if 0 <= x < s.get_width() and 0 <= y < s.get_height():
        s.set_at((int(x), int(y)), color)


def box(s, x, y, w, h, color):
    pygame.draw.rect(s, color, (x, y, w, h))


def cylinder(shades, t):
    # the shade of a round surface at t (0 = left edge, 1 = right edge), lit from the left
    order = [3, 4, 3, 3, 2, 2, 2, 2, 1, 1, 0]
    order = [min(i, len(shades) - 1) for i in order]
    return shades[order[min(len(order) - 1, int(t * len(order)))]]


def darker(color, shades):
    # one step darker inside the same set of shades
    if color in shades:
        return shades[max(0, shades.index(color) - 1)]
    return color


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


def white(sprite):
    # the same shape, all white (an enemy flashes when it is hit)
    copy = sprite.copy()
    copy.fill((255, 255, 255), special_flags=pygame.BLEND_RGB_MAX)
    return copy


def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


# ---------- buildings ----------

def stone_wall(s, x0, x1, y0, y1, shades=STONE, offset=0):
    # a round stone wall from x0 to x1 (inclusive) with rows of bricks
    for x in range(x0, x1 + 1):
        t = (x - x0) / max(1, x1 - x0)
        for y in range(y0, y1 + 1):
            color = cylinder(shades, t)
            row = (y - y0 + offset) % 3
            group = (y - y0 + offset) // 3
            if row == 2:
                color = darker(color, shades)
            elif (x - x0 + (2 if group % 2 else 0)) % 4 == 0 and x not in (x0, x1):
                color = darker(color, shades)
            put(s, x, y, color)


def tower():
    def make():
        s = new(16, 31)
        stone_wall(s, 2, 13, 25, 29)                       # wide base
        stone_wall(s, 3, 12, 11, 25, offset=1)             # the tower
        for x in range(3, 13):
            put(s, x, 11, STONE[0])                         # shadow under the crown
        for x in range(2, 14):                              # back of the crown
            put(s, x, 3, STONE[2])
        for x in (3, 4, 7, 8, 11, 12):
            put(s, x, 2, STONE[3])
            put(s, x, 1, STONE[2])
        box(s, 2, 4, 12, 3, STONE[1])                       # the floor of the top
        for x in range(1, 15):                              # front of the crown
            t = (x - 1) / 13
            for y in range(7, 11):
                put(s, x, y, cylinder(STONE, t))
            put(s, x, 10, darker(cylinder(STONE, t), STONE))
        for x0 in (1, 6, 12):                               # front merlons
            for x in range(x0, x0 + (3 if x0 != 6 else 4)):
                t = (x - 1) / 13
                for y in range(4, 7):
                    put(s, x, y, cylinder(STONE, t))
                put(s, x, 4, STONE[4] if t < 0.5 else STONE[3])
        for y in range(14, 18):                             # arrow slit
            put(s, 7, y, OUTLINE)
            put(s, 8, y, NIGHT)
        for y in range(23, 30):                             # wooden door with an arch
            for x in range(6, 10):
                if y == 23 and x in (6, 9):
                    continue
                put(s, x, y, WOOD[2] if x == 6 else WOOD[1])
        put(s, 8, 26, GOLD[2])
        put(s, 13, 18, WOOD[1])                             # torch holder
        put(s, 13, 19, WOOD[0])
        return outline(s)
    return cached("tower", make)


def castle():
    def make():
        s = new(34, 40)
        stone_wall(s, 7, 26, 15, 38)                       # the hall
        for x in range(7, 27):                              # the hall's battlements
            put(s, x, 14, STONE[1])
        for x0 in range(8, 26, 4):
            for x in (x0, x0 + 1):
                for y in (11, 12, 13):
                    put(s, x, y, STONE[3] if y == 11 else cylinder(STONE, (x - 7) / 19))
        for x0, x1 in ((1, 9), (24, 32)):                   # two round towers
            stone_wall(s, x0, x1, 10, 38, offset=2)
            cx = (x0 + x1) / 2
            for y in range(1, 10):                          # pointed red roofs
                half = (y + 1) * (x1 - x0 + 3) / 20
                for x in range(int(cx - half), int(cx + half) + 1):
                    t = (x - (cx - half)) / max(1, 2 * half)
                    color = RED[3] if t < 0.25 else RED[2] if t < 0.55 else RED[1]
                    if y == 9:
                        color = RED[0]
                    put(s, x, y, color)
            put(s, int(cx), 0, GOLD[2])
            for y in range(17, 20):                         # window
                put(s, int(cx), y, OUTLINE)
        for y in range(28, 39):                             # the gate
            for x in range(13, 21):
                if y == 28 and x in (13, 20):
                    continue
                inside = NIGHT if (x + y) % 2 else OUTLINE
                put(s, x, y, METAL[1] if (x - 13) % 3 == 0 or (y - 28) % 3 == 0 else inside)
        for x in (10, 23):                                  # lit windows
            for y in (20, 21):
                put(s, x, y, GOLD[2])
            put(s, x, 19, OUTLINE)
        return outline(s)
    return cached("castle", make)


def cave():
    def make():
        s = new(24, 20)
        rocks = [(7, 11, 6), (13, 8, 7), (18, 12, 5), (4, 15, 4), (20, 16, 3), (12, 15, 5)]
        for cx, cy, r in rocks:
            pygame.draw.circle(s, STONE[1], (cx, cy), r)
            pygame.draw.circle(s, STONE[2], (cx - 1, cy - 1), r - 1)
            pygame.draw.circle(s, STONE[3], (cx - 2, cy - 2), max(1, r - 3))
            put(s, cx - r // 2, cy - r // 2, STONE[4])
        pygame.draw.ellipse(s, OUTLINE, (6, 10, 12, 10))    # the dark mouth
        pygame.draw.ellipse(s, NIGHT, (8, 12, 8, 8))
        for x, y in ((5, 9), (17, 7), (14, 4), (21, 13)):  # moss
            put(s, x, y, LEAF[3])
            put(s, x + 1, y, LEAF[2])
        return outline(s)
    return cached("cave", make)


# ---------- nature ----------

def boulder(variant):
    def make():
        rng = random.Random(variant)
        s = new(16, 16)
        for k in range(2 if variant % 2 else 1):
            w = rng.randint(9, 12) if k == 0 else rng.randint(5, 6)
            h = w - rng.randint(2, 3)
            x0 = 2 if k == 0 else 11 - rng.randint(0, 2)
            y0 = 15 - h - (0 if k == 0 else 0)
            pygame.draw.ellipse(s, STONE[1], (x0, y0, w, h))
            pygame.draw.ellipse(s, STONE[2], (x0, y0, w - 2, h - 2))
            pygame.draw.ellipse(s, STONE[3], (x0 + 1, y0 + 1, w // 2, h // 2))
            put(s, x0 + 2, y0 + 1, STONE[4])
            put(s, x0 + 3, y0 + 1, STONE[4])
            if rng.random() < 0.7:                          # a crack
                cx = x0 + w // 2
                put(s, cx, y0 + h // 2, STONE[0])
                put(s, cx + 1, y0 + h // 2 + 1, STONE[0])
            for i in range(rng.randint(1, 3)):              # moss on top
                put(s, x0 + rng.randint(2, w - 3), y0 + rng.randint(0, 2), LEAF[3])
        return outline(s)
    return cached(("boulder", variant), make)


def pine(variant):
    def make():
        rng = random.Random(variant * 7 + 1)
        s = new(16, 28)
        for y in range(22, 27):                             # trunk
            put(s, 7, y, WOOD[2])
            put(s, 8, y, WOOD[1])
        tiers = [(1, 8, 3), (6, 9, 5), (11, 12, 7)]
        for y0, h, half in tiers:
            for y in range(y0, y0 + h):
                w = int(round((y - y0 + 1) / h * half))
                for x in range(7 - w, 9 + w):
                    t = (x - (7 - w)) / max(1, 2 * w + 1)
                    color = LEAF[3] if t < 0.3 else LEAF[2] if t < 0.65 else LEAF[1]
                    if y == y0 + h - 1:
                        color = LEAF[1] if t < 0.6 else LEAF[0]
                    put(s, x, y, color)
            for i in range(3):                              # needles catching the light
                put(s, 7 - rng.randint(0, half - 1), y0 + rng.randint(2, h - 2), LEAF[4])
        return outline(s, (16, 34, 32))
    return cached(("pine", variant), make)


def palisade(left, right):
    # wooden stakes; the beams reach to the sides where the next palisade stands
    def make():
        s = new(16, 22)
        for x0, w in ((1, 3), (4, 3), (7, 3), (10, 3), (13, 2)):
            for x in range(x0, x0 + w):
                color = [WOOD[3], WOOD[2], WOOD[1]][min(2, x - x0)]
                for y in range(3, 21):
                    put(s, x, y, color)
            put(s, x0 + 1, 1, WOOD[3])                      # sharpened tip
            for x in range(x0, x0 + w):
                put(s, x, 2, WOOD[3] if x == x0 else WOOD[2])
            put(s, x0, 20, WOOD[0])
        for y in (9, 16):                                   # cross beams
            for x in range(0 if left else 1, 16 if right else 15):
                put(s, x, y, WOOD[2])
                put(s, x, y + 1, WOOD[0])
        for x in (2, 8, 14):                                # rope
            put(s, x, 9, GOLD[1])
            put(s, x, 16, GOLD[1])
        return outline(s)
    return cached(("palisade", left, right), make)


# ---------- creatures ----------

def goblin(frame):
    s = new(16, 17)
    bob = frame % 2
    step = [1, 0, -1, 0][frame % 4]
    for y in range(13, 16):                                 # legs
        put(s, 6 + step, y, GOBLIN[1])
        put(s, 9 - step, y, GOBLIN[0])
    put(s, 6 + step, 16, OUTLINE)
    put(s, 9 - step, 16, OUTLINE)
    for y in range(9 - bob, 14 - bob):                     # body
        for x in range(5, 11):
            put(s, x, y, cylinder(GOBLIN, (x - 5) / 5))
    for x in range(5, 11):                                  # loin cloth
        put(s, x, 12 - bob, WOOD[2] if x < 8 else WOOD[1])
        put(s, x, 13 - bob, WOOD[1])
    for y in range(10 - bob, 12 - bob):                     # arms and a knife
        put(s, 4, y, GOBLIN[2])
        put(s, 11, y, GOBLIN[1])
    for y in range(7 - bob, 11 - bob):
        put(s, 12, y, METAL[3] if y < 9 - bob else WOOD[1])
    top = 3 - bob                                           # the head
    rows = [(6, 9), (5, 10), (5, 10), (5, 10), (5, 10), (6, 9)]
    for i, (a, b) in enumerate(rows):
        for x in range(a, b + 1):
            put(s, x, top + i, cylinder(GOBLIN, (x - 5) / 5))
    for (x, y) in ((4, 1), (3, 1), (2, 0), (4, 2), (3, 2)):  # big ears
        put(s, x, top + y, GOBLIN[2])
    for (x, y) in ((11, 1), (12, 1), (13, 0), (11, 2), (12, 2)):
        put(s, x, top + y, GOBLIN[1])
    put(s, 7, top + 2, GOLD[2])                             # eyes
    put(s, 9, top + 2, GOLD[2])
    put(s, 7, top + 4, OUTLINE)
    put(s, 8, top + 4, WHITE)
    return outline(s)


def raider(frame):
    s = new(16, 18)
    bob = frame % 2
    step = [1, 0, -1, 0][frame % 4]
    for y in range(13, 17):                                 # legs and boots
        put(s, 6 + step, y, CLOTH[1] if y < 16 else WOOD[0])
        put(s, 9 - step, y, CLOTH[0] if y < 16 else WOOD[0])
    for y in range(7 - bob, 14 - bob):                      # chain mail and a red tabard
        for x in range(4, 12):
            color = cylinder(METAL, (x - 4) / 7)
            if (x + y) % 2 == 0:
                color = darker(color, METAL)
            if 6 <= x <= 9 and y > 7 - bob:
                color = RED[2] if x < 8 else RED[1]
            put(s, x, y, color)
    for x in range(4, 12):                                  # belt
        put(s, x, 12 - bob, WOOD[0])
    put(s, 8, 12 - bob, GOLD[2])
    for y in range(8 - bob, 12 - bob):                      # sword
        put(s, 3, y, METAL[3])
    put(s, 3, 12 - bob, WOOD[1])
    top = 2 - bob                                           # face and helmet
    for y in range(top, top + 6):
        for x in range(5, 11):
            if y < top + 3:
                put(s, x, y, cylinder(METAL, (x - 5) / 5))
            else:
                put(s, x, y, cylinder(SKIN, (x - 5) / 5))
    put(s, 8, top + 3, METAL[2])                            # nose guard
    put(s, 8, top + 4, METAL[1])
    put(s, 7, top + 4, OUTLINE)
    put(s, 9, top + 4, OUTLINE)
    for x in range(6, 10):
        put(s, x, top - 1, METAL[3] if x < 8 else METAL[2])
    for y in range(7 - bob, 14 - bob):                      # round shield
        for x in range(11, 15):
            if (y - (7 - bob)) in (0, 6) and x in (11, 14):
                continue
            put(s, x, y, WOOD[2] if x < 13 else WOOD[1])
    put(s, 12, 10 - bob, GOLD[2])
    return outline(s)


def troll(frame):
    s = new(20, 21)
    bob = frame % 2
    step = [1, 0, -1, 0][frame % 4]
    for y in range(16, 20):                                 # thick legs
        for x in (5, 6, 7):
            put(s, x + step, y, TROLL[1])
        for x in (11, 12, 13):
            put(s, x - step, y, TROLL[0])
    for y in range(7 - bob, 17 - bob):                      # big round body
        half = 6 if 9 - bob <= y <= 14 - bob else 5
        for x in range(9 - half, 10 + half):
            put(s, x, y, cylinder(TROLL, (x - (9 - half)) / (2 * half)))
    for x in range(6, 13):                                  # belly and loin cloth
        put(s, x, 13 - bob, TROLL[3] if x < 9 else TROLL[2])
        put(s, x, 15 - bob, CLOTH[2] if x < 9 else CLOTH[1])
        put(s, x, 16 - bob, CLOTH[1])
    top = 3 - bob                                           # small head, horns, tusks
    for y in range(top, top + 5):
        for x in range(7, 12):
            put(s, x, y, cylinder(TROLL, (x - 7) / 4))
    for (x, y) in ((6, -1), (6, 0), (5, -2), (12, -1), (12, 0), (13, -2)):
        put(s, x, top + y, (232, 222, 190))
    put(s, 8, top + 2, RED[3])
    put(s, 10, top + 2, RED[3])
    put(s, 8, top + 4, WHITE)
    put(s, 10, top + 4, WHITE)
    for i in range(8):                                      # the club
        put(s, 16 - i // 3, 2 + i - bob, WOOD[2] if i % 2 else WOOD[1])
    for y in range(0, 4):
        for x in range(15, 19):
            put(s, x, y - bob, WOOD[3] if x < 17 else WOOD[2])
    put(s, 16, 1 - bob, METAL[3])
    put(s, 18, 2 - bob, METAL[3])
    for y in (9 - bob, 10 - bob):                           # arm holding it
        put(s, 15, y, TROLL[2])
    return outline(s)


MAKERS = {"runner": goblin, "soldier": raider, "tank": troll}


def creature(kind, frame, facing_left, flash=False):
    key = ("creature", kind, frame % 4, facing_left, flash)
    if key not in _cache:
        s = MAKERS[kind](frame % 4)
        if facing_left:
            s = pygame.transform.flip(s, True, False)
        if flash:
            s = white(s)
        _cache[key] = s
    return _cache[key]


# ---------- small things ----------

def archer(facing_left):
    def make():
        s = new(5, 6)
        for y in range(0, 2):
            for x in range(1, 4):
                put(s, x, y, BLUE[2] if x == 1 else BLUE[1])     # hood
        put(s, 2, 2, SKIN[2])
        for y in range(2, 5):
            for x in range(1, 4):
                if (x, y) != (2, 2):
                    put(s, x, y, BLUE[1])
        put(s, 4, 1, WOOD[3])                                   # the bow
        put(s, 4, 2, WOOD[3])
        put(s, 4, 3, WOOD[3])
        put(s, 3, 2, WOOD[2])
        return pygame.transform.flip(s, True, False) if facing_left else s
    return cached(("archer", facing_left), make)


def flag(frame, colors=BLUE):
    key = ("flag", frame % 4, colors[1])
    if key not in _cache:
        s = new(8, 6)
        for x in range(1, 8):
            wave = round(math.sin(frame * 0.8 + x * 0.9) * (x / 7))
            for y in range(0, 4):
                put(s, x, y + 1 + wave, colors[2] if y == 0 else colors[1] if y < 3 else colors[0])
        for y in range(0, 6):
            put(s, 0, y, WOOD[1])
        _cache[key] = s
    return _cache[key]


def flame(frame):
    key = ("flame", frame % 3)
    if key not in _cache:
        s = new(3, 4)
        tip = [0, 1, 0][frame % 3]
        put(s, 1, tip, FIRE[2])
        put(s, 1, 1 + tip, FIRE[3])
        put(s, 0, 2, FIRE[1])
        put(s, 1, 2, FIRE[2])
        put(s, 2, 2, FIRE[0])
        put(s, 1, 3, FIRE[1])
        _cache[key] = s
    return _cache[key]


def heart(full=True):
    def make():
        s = new(7, 6)
        rows = [".##.##.", "#######", "#######", ".#####.", "..###..", "...#..."]
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c == "#":
                    color = (RED[2] if full else (70, 52, 56))
                    if full and (x, y) in ((1, 1), (2, 1), (1, 2)):
                        color = RED[3]
                    put(s, x, y, color)
        return s
    return cached(("heart", full), make)


def coin():
    def make():
        s = new(6, 6)
        pygame.draw.circle(s, GOLD[0], (3, 3), 3)
        pygame.draw.circle(s, GOLD[2], (2, 2), 2)
        put(s, 1, 1, GOLD[3])
        return s
    return cached("coin", make)


def skull():
    def make():
        s = new(7, 7)
        rows = [".#####.", "#######", "#.###.#", "#######", ".##.##.", "..###..", "..#.#.."]
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c == "#":
                    put(s, x, y, (226, 220, 204))
        return s
    return cached("skull", make)


def sword():
    def make():
        s = new(7, 7)
        for i in range(5):
            put(s, 6 - i, i, METAL[3] if i < 4 else METAL[2])
        put(s, 1, 4, GOLD[2])
        put(s, 3, 6, GOLD[2])
        put(s, 1, 6, WOOD[1])
        put(s, 0, 6, WOOD[1])
        return s
    return cached("sword", make)
