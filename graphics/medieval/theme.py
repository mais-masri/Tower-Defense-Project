# The medieval pixel-art theme: puts a whole frame together.
#   1. the ground (terrain.py) and the road
#   2. everything that stands up (trees, rocks, palisades, towers, the castle, the
#      enemies), sorted from the back row to the front row so nearer things cover
#      farther ones, each with a soft shadow
#   3. arrows, hit flashes, puffs of smoke and coins
#   4. the tiny picture is made PIXEL times bigger without smoothing (crisp pixels)
#   5. the AI's plan and the side panel on top
# The window uses CELL, PANEL and TOP from here.

import math
import random

import pygame

from graphics import art
from graphics.medieval import font, sprites, terrain
from graphics.medieval.palette import (BLUE, DIRT, GOLD, GRASS, INK, METAL, OUTLINE, PAPER, RED, STONE,
                                       WHITE, WOOD)
from td.coverage import tower_area
from td.enemies import wave_mix

T = terrain.T
PIXEL = 4                    # one art pixel = 4 x 4 screen pixels
CELL = T * PIXEL             # 64 screen pixels per tile
TOP = terrain.TOP * PIXEL    # the forest edge above the board
PANEL = 320                  # the side panel, drawn with 2 x 2 pixels
PANEL_PIXEL = 2

NAMES = {"runner": "GOBLINS", "soldier": "RAIDERS", "tank": "TROLLS"}

_frame = [0]
_aim = {}
_fx = art.Effects(life=14)


def tile_xy(cell):
    # the top left art pixel of a tile
    return cell[1] * T, cell[0] * T + terrain.TOP


def feet(cell):
    # the middle of a tile's bottom edge, where things stand
    x, y = tile_xy(cell)
    return x + T // 2, y + T - 1


def shadow(canvas, x, y, w, h=4, alpha=90):
    layer = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.ellipse(layer, (10, 20, 10, alpha), (0, 0, w, h))
    canvas.blit(layer, (x - w // 2, y - h // 2))


def enemy_place(env, enemy, progress):
    here = feet(env.path[enemy.step])
    there = feet(env.path[min(enemy.step + 1, len(env.path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    x = here[0] + (there[0] - here[0]) * share
    y = here[1] + (there[1] - here[1]) * share - 3
    return int(round(x)), int(round(y)), there[0] < here[0]


# ---------- the things that stand on the board ----------

def draw_rock(canvas, cell):
    x, y = feet(cell)
    variant = cell[0] * 13 + cell[1] * 7
    if variant % 5 < 2:                                     # some rocks are trees
        tree = sprites.pine(variant % 3)
        shadow(canvas, x + 2, y - 1, 12)
        canvas.blit(tree, (x - 8, y - tree.get_height() + 2))
    else:
        rock = sprites.boulder(variant % 4)
        shadow(canvas, x + 1, y - 2, 13)
        canvas.blit(rock, (x - 8, y - 15))


def draw_palisade(canvas, env, cell):
    r, c = cell
    left = c > 0 and env.walls[r, c - 1]
    right = c < env.width - 1 and env.walls[r, c + 1]
    x, y = feet(cell)
    shadow(canvas, x + 2, y - 1, 16, 4, 110)
    canvas.blit(sprites.palisade(left, right), (x - 8, y - 21))


def draw_tower(canvas, cell):
    x, y = feet(cell)
    shadow(canvas, x + 3, y - 1, 16, 5, 120)
    body = sprites.tower()
    left = x - 8
    top = y - body.get_height() + 1
    canvas.blit(body, (left, top))
    canvas.blit(sprites.flame(_frame[0] // 4 + cell[1]), (left + 12, top + 15))
    angle = _aim.get(cell, 0.0)
    canvas.blit(sprites.archer(math.cos(angle) < 0), (left + 5, top + 1))
    canvas.blit(sprites.flag(_frame[0] // 5 + cell[0]), (left + 8, top - 6))


def draw_castle(canvas, env, flash):
    x, y = feet(env.base)
    body = sprites.castle()
    if flash:
        body = sprites.white(body)
    shadow(canvas, x + 2, y - 1, 30, 6, 120)
    left = x - body.get_width() // 2
    left = max(0, min(left, env.width * T - body.get_width()))  # keep it on the board
    top = y - body.get_height() + 2
    canvas.blit(body, (left, top))
    for fx in (left + 4, left + 27):                        # banners on the towers
        canvas.blit(sprites.flag(_frame[0] // 5, RED), (fx + 1, top - 6))


def draw_cave(canvas, env):
    x, y = feet(env.spawn)
    body = sprites.cave()
    left = x - body.get_width() // 2
    top = y - body.get_height() + 3
    canvas.blit(body, (left, top))
    if (_frame[0] // 6) % 9 != 0:                            # eyes in the dark that blink
        for ex in (left + 10, left + 13):
            sprites.put(canvas, ex, top + 15, (255, 220, 80))


def draw_enemy(canvas, enemy, x, y, facing_left, flash):
    frame = (_frame[0] // 3 + enemy.step) % 4
    body = sprites.creature(enemy.kind, frame, facing_left, flash)
    w, h = body.get_size()
    shadow(canvas, x, y + 1, w - 4, 4, 100)
    canvas.blit(body, (x - w // 2, y - h + 2))
    if enemy.hp < enemy.max_hp:                             # a health bar once it is hurt
        share = max(0.0, enemy.hp / enemy.max_hp)
        top = y - h - 1
        pygame.draw.rect(canvas, OUTLINE, (x - 6, top, 12, 3))
        pygame.draw.rect(canvas, RED[0], (x - 5, top + 1, 10, 1))
        fill = int(round(10 * share))
        if fill > 0:
            pygame.draw.rect(canvas, (110, 200, 80) if share > 0.5 else GOLD[2] if share > 0.25 else RED[3],
                             (x - 5, top + 1, fill, 1))


def draw_arrow(canvas, start, end, progress):
    t = min(1.0, 0.25 + progress * 1.5)
    x = start[0] + (end[0] - start[0]) * t
    y = start[1] + (end[1] - start[1]) * t - math.sin(t * math.pi) * 3     # a small arc
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    dx, dy = math.cos(angle), math.sin(angle)
    for i in range(6):
        color = METAL[3] if i == 0 else WHITE if i >= 4 else WOOD[3]
        sprites.put(canvas, round(x - dx * i), round(y - dy * i), color)
    if t >= 0.95:                                           # the hit: a few sparks
        for ox, oy in ((-1, -1), (1, -1), (0, -2)):
            sprites.put(canvas, end[0] + ox, end[1] + oy, GOLD[3])


def draw_effects(canvas):
    for kind, x, y, age, enemy_kind in _fx.items:
        t = age / _fx.life
        x, y = int(x), int(y)
        if kind == "killed":
            r = 2 + int(t * 6)                              # a puff of dust
            shade = WHITE if t < 0.3 else STONE[3] if t < 0.6 else STONE[2]
            for k in range(6):
                a = k * math.pi / 3 + t
                px, py = x + int(math.cos(a) * r), y - 5 + int(math.sin(a) * r * 0.6)
                pygame.draw.circle(canvas, shade, (px, py), max(1, 3 - int(t * 3)))
            font.draw(canvas, "+1", x - 5, y - 18 - int(t * 10), GOLD[2], shadow=OUTLINE)
        else:
            font.draw(canvas, "-" + str(2 if enemy_kind == "tank" else 1), x - 5, y - 22 - int(t * 8), RED[3],
                      shadow=OUTLINE)


# ---------- one frame ----------

def draw_frame(screen, env, enemies, shots, hover, progress, thoughts, message, fps, paused):
    _frame[0] += 1
    canvas = terrain.grass(env.height, env.width).copy()
    canvas.blit(terrain.road(env), (0, 0))
    if hover is not None:                                   # where a tower here could shoot
        for cell in tower_area(hover, env.height, env.width):
            x0, y0 = tile_xy(cell)
            for y in range(T):
                for x in range(T):
                    if (x + y) % 2 == 0:
                        sprites.put(canvas, x0 + x, y0 + y, GOLD[3])

    hit = set()
    if shots:
        for t_cell, e_cell in shots:
            a, b = feet(t_cell), feet(e_cell)
            _aim[t_cell] = math.atan2(b[1] - a[1], b[0] - a[0])
            hit.add(e_cell)

    places = [] if enemies is None else [enemy_place(env, e, progress) for e in enemies]
    _fx.update(enemies, [(p[0], p[1]) for p in places])
    escaped = any(item[0] == "escaped" and item[3] < 6 for item in _fx.items)

    draw_cave(canvas, env)
    items = []                                              # back row first
    for r in range(env.height):
        for c in range(env.width):
            if env.rocks[r, c]:
                items.append((feet((r, c))[1], 0, ("rock", (r, c))))
            elif env.walls[r, c]:
                items.append((feet((r, c))[1], 0, ("wall", (r, c))))
    for cell in env.towers:
        items.append((feet(cell)[1], 1, ("tower", cell)))
    items.append((feet(env.base)[1], 1, ("castle", None)))
    for enemy, (x, y, left) in zip(enemies or [], places):
        items.append((y, 2, ("enemy", (enemy, x, y, left))))
    items.sort(key=lambda item: (item[0], item[1]))
    for _, _, (kind, what) in items:
        if kind == "rock":
            draw_rock(canvas, what)
        elif kind == "wall":
            draw_palisade(canvas, env, what)
        elif kind == "tower":
            draw_tower(canvas, what)
        elif kind == "castle":
            draw_castle(canvas, env, escaped and _frame[0] % 4 < 2)
        else:
            enemy, x, y, left = what
            flash = progress < 0.2 and env.path[enemy.step] in hit
            draw_enemy(canvas, enemy, x, y, left, flash)

    if enemies is not None and shots:
        for t_cell, e_cell in shots:
            x, y = feet(t_cell)
            draw_arrow(canvas, (x, y - 27), (feet(e_cell)[0], feet(e_cell)[1] - 7), progress)
    draw_effects(canvas)

    board_w, board_h = env.width * CELL, env.height * CELL + TOP
    screen.blit(pygame.transform.scale(canvas, (board_w, board_h)), (0, 0))
    if thoughts is not None and enemies is None:
        draw_plan(screen, env, thoughts)
    draw_panel(screen, env, message, fps, paused)


def draw_plan(screen, env, scores):
    # the AI's plan: a frame on every move it likes, its score, a bouncing marker on its pick
    n = env.n_cells
    layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    best = max(env.legal_actions(), key=lambda action: scores[action])
    for r in range(env.height):
        for c in range(env.width):
            tower_score, wall_score = scores[n + r * env.width + c], scores[r * env.width + c]
            value = max(tower_score, wall_score)
            if value < 0.02:
                continue
            color = BLUE[3] if tower_score >= wall_score else GOLD[2]
            x, y = c * CELL, r * CELL + TOP
            pygame.draw.rect(layer, color + (int(40 + 100 * value),), (x + 4, y + 4, CELL - 8, CELL - 8))
            for i in range(0, CELL - 8, 8):                 # a dashed pixel frame
                pygame.draw.rect(layer, color + (255,), (x + 4 + i, y + 4, 4, 4))
                pygame.draw.rect(layer, color + (255,), (x + 4 + i, y + CELL - 8, 4, 4))
                pygame.draw.rect(layer, color + (255,), (x + 4, y + 4 + i, 4, 4))
                pygame.draw.rect(layer, color + (255,), (x + CELL - 8, y + 4 + i, 4, 4))
    screen.blit(layer, (0, 0))
    for r in range(env.height):
        for c in range(env.width):
            value = max(scores[n + r * env.width + c], scores[r * env.width + c])
            if value >= 0.02:
                font.draw(screen, str(int(100 * value)), c * CELL + 10, r * CELL + TOP + 10, WHITE, 2, OUTLINE)
    if best != env.start_action:
        cell = ((best % n) // env.width, best % env.width)
        bounce = int(abs(math.sin(_frame[0] * 0.15)) * 10)
        x = cell[1] * CELL + CELL // 2
        y = cell[0] * CELL + TOP - 6 - bounce
        pygame.draw.polygon(screen, OUTLINE, [(x - 14, y - 16), (x + 14, y - 16), (x, y + 2)])
        pygame.draw.polygon(screen, GOLD[2], [(x - 10, y - 13), (x + 10, y - 13), (x, y - 2)])


# ---------- the side panel: a wooden board with parchment notes ----------

def parchment(s, x, y, w, h):
    pygame.draw.rect(s, PAPER[0], (x, y + 1, w, h))
    pygame.draw.rect(s, PAPER[2], (x, y, w, h - 1))
    pygame.draw.rect(s, PAPER[3], (x + 1, y + 1, w - 2, 2))
    for cx, cy in ((x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)):
        sprites.put(s, cx, cy, WOOD[1])                    # rounded corners
    for px, py in ((x + 2, y + 2), (x + w - 3, y + 2)):    # nails
        sprites.put(s, px, py, METAL[1])


def panel_background(width, height):
    s = pygame.Surface((width, height))
    s.fill(WOOD[1])
    r = random.Random(6)
    for x in range(0, width, 12):                           # planks
        pygame.draw.line(s, WOOD[0], (x, 0), (x, height))
        pygame.draw.line(s, WOOD[2], (x + 1, 0), (x + 1, height))
        for k in range(8):                                  # grain
            y = r.randrange(height)
            pygame.draw.line(s, WOOD[0], (x + r.randint(3, 9), y), (x + r.randint(3, 9), y + r.randint(3, 8)))
    pygame.draw.rect(s, OUTLINE, (0, 0, width, height), 1)
    pygame.draw.line(s, OUTLINE, (0, 0), (0, height), 2)
    return s


_panel_cache = {}


def draw_panel(screen, env, message, fps, paused):
    height = screen.get_height() // PANEL_PIXEL
    width = PANEL // PANEL_PIXEL
    key = (width, height)
    if key not in _panel_cache:
        _panel_cache[key] = panel_background(width, height)
    s = _panel_cache[key].copy()

    title = "THE SIEGE"
    font.draw(s, title, (width - font.width(title, 2)) // 2, 5, GOLD[2], 2, OUTLINE)

    parchment(s, 5, 24, width - 10, 68)                     # the state of the game
    wave = min(env.wave + 1, len(env.waves))
    font.draw(s, f"WAVE {wave} / {len(env.waves)}", 10, 29, INK)
    for i in range(len(env.waves)):
        color = GRASS[2] if i < env.wave else GOLD[2] if i == env.wave else PAPER[1]
        pygame.draw.rect(s, color, (10 + i * 17, 39, 15, 4))
    for i in range(10):
        s.blit(sprites.heart(i < env.lives), (10 + i * 14, 48))
    s.blit(sprites.coin(), (10, 60))
    font.draw(s, str(env.gold), 19, 60, INK)
    s.blit(sprites.skull(), (60, 59))
    font.draw(s, str(env.kills), 70, 60, INK)
    s.blit(sprites.sword(), (10, 72))
    font.draw(s, f"SCORE {env.score:.0f}", 21, 72, INK)
    font.draw(s, f"LIVES {env.lives}", 90, 72, RED[1])

    parchment(s, 5, 98, width - 10, 62)                     # the next wave
    font.draw(s, "NEXT WAVE", 10, 103, INK)
    y = 114
    mix = wave_mix(env.waves, env.wave)
    for kind in mix:
        if mix[kind] > 0 and not env.done:
            icon = sprites.creature(kind, 0, False)
            s.blit(icon, (10, y + 8 - icon.get_height() + 4))
            font.draw(s, f"{mix[kind]} {NAMES[kind]}", 34, y + 2, INK)
            y += 15

    y = 168
    for line in message.split("\n"):                       # messages from the game
        if line:
            font.draw(s, line[:25], 7, y, PAPER[3], 1, OUTLINE)
            y += 10
    if env.done:
        text = "VICTORY!" if env.won else "DEFEAT"
        font.draw(s, text, (width - font.width(text, 2)) // 2, height - 52, GOLD[2] if env.won else RED[3], 2, OUTLINE)
    font.draw(s, "UP/DOWN SPEED  P PAUSE", 7, height - 24, PAPER[2], 1, OUTLINE)
    font.draw(s, "T AI PLAN   SPEED " + str(fps) + ("  II" if paused else ""), 7, height - 13, PAPER[2], 1, OUTLINE)
    screen.blit(pygame.transform.scale(s, (PANEL, height * PANEL_PIXEL)), (env.width * CELL, 0))
