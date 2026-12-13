# Medieval fantasy look (our own design). Drawn at twice the size and scaled down,
# with painted-looking noise textures, shaded shapes, soft shadows and warm light.
#   board:   a grass field, the enemy path as a dirt road with wheel ruts
#   rocks:   mossy boulders               walls:  wooden palisades
#   towers:  round stone towers with an archer who turns to aim
#   spawn:   a cave in a rocky hill       base:   a stone keep with a waving banner
#   enemies: goblins (runner), armored raiders (soldier) and horned trolls (tank)

import math
import random

import pygame

from graphics import art
from td.coverage import tower_area
from td.enemies import wave_mix

CELL = 64
PANEL = 340
SCALE = 2
C = CELL * SCALE

INK, INK_LIGHT, RED, GOLD = (58, 36, 18), (118, 86, 52), (150, 28, 24), (230, 180, 60)
STONE = (140, 134, 122)
CREATURES = {
    "runner": {"body": (104, 150, 62), "size": 0.24},
    "soldier": {"body": (126, 92, 60), "size": 0.29},
    "tank": {"body": (112, 118, 126), "size": 0.37},
}

_cache = {}
_aim = {}
_frame = [0]


def font(name, size, bold=False, italic=False):
    key = (name, size, bold, italic)
    if key not in _cache:
        _cache[key] = pygame.font.SysFont(name, size, bold=bold, italic=italic)
    return _cache[key]


def center(cell):
    return (cell[1] * C + C // 2, cell[0] * C + C // 2)


def rect(cell):
    return pygame.Rect(cell[1] * C, cell[0] * C, C, C)


# ---------- ground ----------

def grass(env):
    key = ("grass", env.height, env.width)
    if key in _cache:
        return _cache[key]
    w, h = env.width * C, env.height * C
    surface = art.texture(h, w, (40, 66, 30), (92, 128, 56), 2.5, seed=3, contrast=1.3)
    patches = art.texture(h, w, (70, 60, 30), (120, 130, 60), 1.5, seed=11, contrast=1.8)
    patches.set_alpha(60)
    surface.blit(patches, (0, 0))
    rng = random.Random(5)
    for i in range(int(w * h / 260)):  # blades of grass
        x, y = rng.randrange(w), rng.randrange(h)
        shade = rng.choice([(56, 88, 38), (110, 150, 70), (80, 116, 50)])
        pygame.draw.line(surface, shade, (x, y), (x + rng.randint(-3, 3), y - rng.randint(5, 10)), 2)
    for i in range(int(w * h / 9000)):  # small flowers
        x, y = rng.randrange(w), rng.randrange(h)
        color = rng.choice([(235, 225, 150), (230, 240, 255), (200, 150, 220)])
        for k in range(5):
            a = k * 2 * math.pi / 5
            pygame.draw.circle(surface, color, (x + 3 * math.cos(a), y + 3 * math.sin(a)), 2)
        pygame.draw.circle(surface, (240, 200, 60), (x, y), 2)
    _cache[key] = surface
    return surface


def road(env):
    key = ("road", tuple(env.path))
    if key in _cache:
        return _cache[key]
    w, h = env.width * C, env.height * C
    dirt_key = ("dirt", h, w)
    if dirt_key not in _cache:
        _cache[dirt_key] = art.texture(h, w, (104, 78, 50), (164, 132, 92), 4, seed=21, contrast=1.5).convert_alpha()
    points = [center(cell) for cell in env.path]
    layer = pygame.Surface((w, h), pygame.SRCALPHA)
    if len(points) > 1:
        edge = pygame.Surface((w, h), pygame.SRCALPHA)
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        for surface, width, color in [(edge, 0.82, (40, 30, 18, 150)), (mask, 0.70, (255, 255, 255, 255))]:
            pygame.draw.lines(surface, color, False, points, int(C * width))
            for p in points:
                pygame.draw.circle(surface, color, p, int(C * width / 2))
        edge = art.blur(edge, 6, passes=1)
        mask = art.blur(mask, 5, passes=1)
        dirt = _cache[dirt_key].copy()
        dirt.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        layer.blit(edge, (0, 0))
        layer.blit(dirt, (0, 0))
        for side in (-1, 1):  # wheel ruts
            ruts = []
            for i, (x, y) in enumerate(points):
                nxt = points[min(i + 1, len(points) - 1)]
                prv = points[max(i - 1, 0)]
                dx, dy = nxt[0] - prv[0], nxt[1] - prv[1]
                d = math.hypot(dx, dy) or 1
                ruts.append((x - dy / d * side * C * 0.16, y + dx / d * side * C * 0.16))
            pygame.draw.lines(layer, (92, 68, 42, 140), False, ruts, 4)
        rng = random.Random(len(points))
        for cell in env.path:  # pebbles
            cx, cy = center(cell)
            for k in range(3):
                px, py = cx + rng.uniform(-30, 30), cy + rng.uniform(-30, 30)
                pygame.draw.ellipse(layer, (80, 70, 60), (px, py, 8, 6))
                pygame.draw.ellipse(layer, (170, 160, 140), (px, py - 1, 6, 4))
    _cache[key] = layer
    return layer


# ---------- objects ----------

def boulder(canvas, cell):
    rng = random.Random(cell[0] * 1000 + cell[1])
    cx, cy = center(cell)
    art.soft_shadow(canvas, pygame.Rect(cx - C * 0.36, cy - C * 0.22, C * 0.76, C * 0.56), offset=(10, 14), alpha=130)
    radii = [C * rng.uniform(0.30, 0.40) for i in range(10)]
    for step in range(14, 0, -1):  # shaded from the dark edge to the lit top left
        t = step / 14
        points = []
        for i in range(10):
            a = 2 * math.pi * i / 10
            r = radii[i] * t
            points.append((cx + r * math.cos(a) - (1 - t) * 14, cy + r * math.sin(a) * 0.82 - (1 - t) * 16))
        color = art.mix((70, 66, 62), (196, 190, 176), (1 - t) ** 0.7)
        pygame.draw.polygon(canvas, color, points)
    for k in range(rng.randrange(3, 7)):  # cracks and moss
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0, C * 0.25)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a) * 0.8
        if rng.random() < 0.5:
            pygame.draw.line(canvas, (80, 76, 70), (x, y), (x + rng.uniform(-14, 14), y + rng.uniform(-10, 10)), 2)
        else:
            pygame.draw.circle(canvas, (84, 112, 52), (x, y), rng.randrange(4, 9))


def palisade(canvas, cell):
    box = rect(cell)
    art.soft_shadow(canvas, pygame.Rect(box.x + 10, box.y + C * 0.55, C - 20, C * 0.35), offset=(6, 8), alpha=130)
    logs = 5
    width = (C - 24) / logs
    for i in range(logs):
        x = box.x + 12 + i * width
        top = box.y + 18 + (i % 2) * 6
        bottom = box.bottom - 16
        for k in range(int(width)):  # a round log: dark edges, light middle
            t = k / width
            shade = art.mix((70, 44, 22), (176, 122, 70), math.sin(t * math.pi) ** 0.8)
            pygame.draw.line(canvas, shade, (x + k, top + 8), (x + k, bottom))
        tip = [(x, top + 8), (x + width / 2, top - 10), (x + width - 1, top + 8)]
        pygame.draw.polygon(canvas, (150, 104, 60), tip)
        pygame.draw.polygon(canvas, (70, 44, 22), tip, 2)
        pygame.draw.line(canvas, (60, 38, 18), (x, top + 8), (x, bottom), 2)
    for y in (box.y + C * 0.45, box.y + C * 0.72):  # rope
        pygame.draw.line(canvas, (190, 160, 100), (box.x + 10, y), (box.right - 10, y), 5)
        pygame.draw.line(canvas, (120, 96, 56), (box.x + 10, y + 3), (box.right - 10, y + 3), 2)


def tower(canvas, cell):
    cx, cy = center(cell)
    art.soft_shadow(canvas, pygame.Rect(cx - C * 0.38, cy - C * 0.3, C * 0.8, C * 0.74), offset=(12, 16), alpha=150)
    art.shaded_circle(canvas, (cx, cy), C * 0.40, STONE, shine=0.35, dark=0.5)
    for ring in (0.40, 0.30):  # rows of stone blocks
        pygame.draw.circle(canvas, (96, 90, 82), (cx, cy), C * ring, 2)
    for k in range(16):
        a = k * 2 * math.pi / 16 + (0.2 if k % 2 else 0)
        pygame.draw.line(canvas, (96, 90, 82), (cx + C * 0.30 * math.cos(a), cy + C * 0.30 * math.sin(a)),
                         (cx + C * 0.40 * math.cos(a), cy + C * 0.40 * math.sin(a)), 2)
    for k in range(8):  # battlements
        a = k * math.pi / 4 + math.pi / 8
        mx, my = cx + C * 0.35 * math.cos(a), cy + C * 0.35 * math.sin(a)
        block = art.polygon((mx, my), 11, 4, a + math.pi / 4)
        pygame.draw.polygon(canvas, (196, 190, 176), block)
        pygame.draw.polygon(canvas, (90, 84, 76), block, 2)
    pygame.draw.circle(canvas, (112, 76, 44), (cx, cy), C * 0.24)  # wooden floor
    for k in range(-2, 3):
        pygame.draw.line(canvas, (88, 58, 32), (cx - C * 0.22, cy + k * 11), (cx + C * 0.22, cy + k * 11), 2)
    pygame.draw.circle(canvas, (70, 46, 26), (cx, cy), C * 0.24, 3)
    # the archer, turned towards the last target
    angle = _aim.get(cell, -math.pi / 2)
    ux, uy = math.cos(angle), math.sin(angle)
    art.shaded_circle(canvas, (cx - ux * 4, cy - uy * 4), C * 0.11, (60, 80, 130))
    art.shaded_circle(canvas, (cx + ux * 3, cy + uy * 3), C * 0.065, (220, 180, 140))
    bow = pygame.Rect(cx + ux * 10 - 18, cy + uy * 10 - 18, 36, 36)
    pygame.draw.arc(canvas, (100, 60, 24), bow, angle - 1.2, angle + 1.2, 5)
    pygame.draw.line(canvas, (230, 230, 210), (cx + ux * 10 + 18 * math.cos(angle - 1.2), cy + uy * 10 + 18 * math.sin(angle - 1.2)),
                     (cx + ux * 10 + 18 * math.cos(angle + 1.2), cy + uy * 10 + 18 * math.sin(angle + 1.2)), 1)


def cave(canvas, cell):
    cx, cy = center(cell)
    rng = random.Random(99)
    art.soft_shadow(canvas, pygame.Rect(cx - C * 0.46, cy - C * 0.3, C * 0.92, C * 0.7), alpha=150)
    for k in range(7):  # a hill of rocks
        a = -math.pi + k * math.pi / 6
        x, y = cx + C * 0.3 * math.cos(a), cy + C * 0.22 * math.sin(a) - 4
        art.shaded_circle(canvas, (x, y), C * rng.uniform(0.15, 0.2), (112, 100, 86))
    art.shaded_circle(canvas, (cx, cy + 4), C * 0.3, (100, 90, 78), shine=0.2)
    mouth = pygame.Rect(cx - C * 0.22, cy - C * 0.08, C * 0.44, C * 0.38)
    pygame.draw.ellipse(canvas, (12, 8, 8), mouth)
    glow = pygame.Surface((C, C), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(_frame[0] * 0.1)
    pygame.draw.ellipse(glow, (200, 40, 10, int(70 + 50 * pulse)), (C * 0.32, C * 0.45, C * 0.36, C * 0.25))
    canvas.blit(art.blur(glow, 4, 1), (cx - C // 2, cy - C // 2))
    for dx in (-12, 12):  # eyes in the dark
        pygame.draw.circle(canvas, (255, 200, 60), (cx + dx, cy + 10), 4)


def keep(canvas, cell):
    cx, cy = center(cell)
    art.soft_shadow(canvas, pygame.Rect(cx - C * 0.4, cy - C * 0.34, C * 0.84, C * 0.8), offset=(14, 18), alpha=160)
    body = pygame.Rect(cx - C * 0.38, cy - C * 0.36, C * 0.76, C * 0.72)
    pygame.draw.rect(canvas, (98, 92, 84), body.move(0, 10), border_radius=6)        # front wall
    top = art.vertical_gradient(body.size, (206, 200, 186), (150, 144, 132))
    canvas.blit(top, body)
    for k in range(4):  # stone courses
        y = body.y + 14 + k * 22
        pygame.draw.line(canvas, (120, 114, 104), (body.x + 6, y), (body.right - 6, y), 2)
    for k in range(5):  # battlements
        x = body.x + 4 + k * (body.width - 22) / 4
        pygame.draw.rect(canvas, (220, 214, 200), (x, body.y - 10, 14, 14))
        pygame.draw.rect(canvas, (110, 104, 96), (x, body.y - 10, 14, 14), 2)
    pygame.draw.rect(canvas, (90, 84, 76), body, 3, border_radius=4)
    pygame.draw.rect(canvas, (70, 44, 24), (cx - 12, body.bottom - 18, 24, 26), border_top_left_radius=12,
                     border_top_right_radius=12)  # gate
    # the banner, waving
    pole_top = (cx + 8, body.y - 56)
    pygame.draw.line(canvas, (60, 40, 20), (cx + 8, body.y + 20), pole_top, 5)
    wave = _frame[0] * 0.15
    flag = []
    for k in range(9):
        t = k / 8
        flag.append((pole_top[0] + 4 + t * 44, pole_top[1] + 4 + math.sin(wave + t * 4) * 4 * t))
    for k in range(8, -1, -1):
        t = k / 8
        flag.append((pole_top[0] + 4 + t * 44, pole_top[1] + 28 + math.sin(wave + t * 4) * 4 * t))
    pygame.draw.polygon(canvas, RED, flag)
    pygame.draw.polygon(canvas, (90, 14, 12), flag, 2)
    pygame.draw.circle(canvas, GOLD, (pole_top[0] + 24, pole_top[1] + 16 + math.sin(wave + 2) * 2), 6)


# ---------- creatures and arrows ----------

def enemy_place(path, enemy, progress):
    here = center(path[enemy.step])
    there = center(path[min(enemy.step + 1, len(path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    x = here[0] + (there[0] - here[0]) * share
    y = here[1] + (there[1] - here[1]) * share
    angle = math.atan2(there[1] - here[1], there[0] - here[0]) if there != here else 0.0
    return x, y, angle


def creature(canvas, enemy, x, y, angle):
    info = CREATURES[enemy.kind]
    s = C * info["size"]
    ux, uy = math.cos(angle), math.sin(angle)
    bob = math.sin(_frame[0] * 0.5 + x * 0.05) * 2
    art.soft_shadow(canvas, pygame.Rect(x - s, y - s * 0.4, 2 * s, 1.2 * s), offset=(4, 10), alpha=140, amount=4)
    y += bob
    if enemy.kind == "tank":  # a big club
        pygame.draw.line(canvas, (90, 60, 30), (x - uy * s * 0.9, y + ux * s * 0.9),
                         (x - uy * s * 0.9 + ux * s * 1.1, y + ux * s * 0.9 + uy * s * 1.1), 10)
        art.shaded_circle(canvas, (x - uy * s * 0.9 + ux * s * 1.2, y + ux * s * 0.9 + uy * s * 1.2), s * 0.28, (110, 80, 50))
    art.shaded_circle(canvas, (x, y), s, info["body"], shine=0.35, dark=0.55)
    if enemy.kind == "soldier":  # helmet and round shield
        art.shaded_circle(canvas, (x + ux * s * 0.25, y + uy * s * 0.25), s * 0.55, (150, 150, 158), shine=0.6)
        sx, sy = x + uy * s * 0.8 + ux * s * 0.3, y - ux * s * 0.8 + uy * s * 0.3
        art.shaded_circle(canvas, (sx, sy), s * 0.45, (150, 40, 30))
        pygame.draw.circle(canvas, (210, 180, 90), (sx, sy), s * 0.45, 3)
    if enemy.kind == "runner":  # big pointy ears and a little knife
        for side in (-1, 1):
            base = (x + ux * s * 0.3 + uy * side * s * 0.6, y + uy * s * 0.3 - ux * side * s * 0.6)
            tip = (base[0] + uy * side * s * 0.7 - ux * s * 0.2, base[1] - ux * side * s * 0.7 - uy * s * 0.2)
            pygame.draw.polygon(canvas, (84, 126, 48), [base, tip, (base[0] + ux * 8, base[1] + uy * 8)])
        pygame.draw.line(canvas, (210, 210, 220), (x - uy * s, y + ux * s), (x - uy * s + ux * s, y + ux * s + uy * s), 3)
    if enemy.kind == "tank":  # horns
        for side in (-1, 1):
            base = (x + ux * s * 0.4 + uy * side * s * 0.5, y + uy * s * 0.4 - ux * side * s * 0.5)
            tip = (base[0] + ux * s * 0.6 + uy * side * s * 0.4, base[1] + uy * s * 0.6 - ux * side * s * 0.4)
            pygame.draw.line(canvas, (230, 220, 190), base, tip, 6)
    for side in (-1, 1):  # eyes
        ex, ey = x + ux * s * 0.55 + uy * side * s * 0.25, y + uy * s * 0.55 - ux * side * s * 0.25
        pygame.draw.circle(canvas, (255, 220, 60), (ex, ey), max(3, s * 0.12))
        pygame.draw.circle(canvas, (30, 10, 0), (ex + ux * 1.5, ey + uy * 1.5), max(1, s * 0.05))
    share = max(0.0, enemy.hp / enemy.max_hp)
    bar = pygame.Rect(x - 26, y - s - 22, 52, 8)
    pygame.draw.rect(canvas, (40, 20, 10), bar.inflate(4, 4), border_radius=4)
    pygame.draw.rect(canvas, (90, 20, 14), bar, border_radius=3)
    pygame.draw.rect(canvas, (210, 50, 30), (bar.x, bar.y, int(bar.width * share), bar.height), border_radius=3)


def arrow(canvas, start, end):
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    ux, uy = math.cos(angle), math.sin(angle)
    tail = (end[0] - ux * 40, end[1] - uy * 40)
    pygame.draw.line(canvas, (40, 30, 20), (tail[0] + 4, tail[1] + 8), (end[0] + 4, end[1] + 8), 3)  # shadow
    pygame.draw.line(canvas, (190, 150, 100), tail, end, 4)
    head = [end, (end[0] - ux * 12 - uy * 6, end[1] - uy * 12 + ux * 6), (end[0] - ux * 12 + uy * 6, end[1] - uy * 12 - ux * 6)]
    pygame.draw.polygon(canvas, (180, 180, 190), head)
    for side in (-1, 1):
        pygame.draw.line(canvas, (240, 240, 235), tail, (tail[0] + ux * 10 + uy * side * 7, tail[1] + uy * 10 - ux * side * 7), 3)


def arrows(canvas, shots, progress):
    for t_cell, e_cell in shots:
        a, b = center(t_cell), center(e_cell)
        _aim[t_cell] = math.atan2(b[1] - a[1], b[0] - a[0])
        f = min(1.0, 0.35 + progress * 1.3)
        end = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        arrow(canvas, a, end)
        if f >= 0.95:  # hit
            for k in range(6):
                ang = k * math.pi / 3
                pygame.draw.line(canvas, (255, 240, 180), b, (b[0] + 12 * math.cos(ang), b[1] + 12 * math.sin(ang)), 2)


def thoughts_overlay(canvas, env, scores):
    n = env.n_cells
    layer = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
    for r in range(env.height):
        for c in range(env.width):
            t, w = scores[n + r * env.width + c], scores[r * env.width + c]
            value = max(t, w)
            if value >= 0.02:
                color = (255, 215, 90) if t >= w else (215, 140, 70)
                box = rect((r, c)).inflate(-14, -14)
                pygame.draw.rect(layer, color + (int(30 + 110 * value),), box, border_radius=16)
                pygame.draw.rect(layer, color + (230,), box, 4, border_radius=16)
    canvas.blit(layer, (0, 0))
    best = max(env.legal_actions(), key=lambda action: scores[action])
    if best != env.start_action:
        cell = ((best % n) // env.width, best % env.width)
        pulse = 0.5 + 0.5 * math.sin(_frame[0] * 0.2)
        glow = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
        pygame.draw.circle(glow, (255, 230, 120, 200), center(cell), C * (0.44 + 0.03 * pulse), 8)
        canvas.blit(art.blur(glow, 6, 1), (0, 0))
        pygame.draw.circle(canvas, (255, 240, 170), center(cell), C * (0.44 + 0.03 * pulse), 3)


def numbers(screen, env, scores):
    n = env.n_cells
    small = font("georgia", 14, bold=True)
    for r in range(env.height):
        for c in range(env.width):
            value = max(scores[n + r * env.width + c], scores[r * env.width + c])
            if value >= 0.02:
                text = str(int(100 * value))
                screen.blit(small.render(text, True, (40, 24, 8)), (c * CELL + 9, r * CELL + 7))
                screen.blit(small.render(text, True, (255, 248, 220)), (c * CELL + 8, r * CELL + 6))


# ---------- the side panel: a parchment scroll ----------

def icon(screen, kind, x, y):
    if kind == "heart":
        pygame.draw.circle(screen, RED, (x - 4, y - 2), 5)
        pygame.draw.circle(screen, RED, (x + 4, y - 2), 5)
        pygame.draw.polygon(screen, RED, [(x - 9, y), (x + 9, y), (x, y + 9)])
    elif kind == "coin":
        pygame.draw.circle(screen, (160, 110, 20), (x, y), 9)
        pygame.draw.circle(screen, GOLD, (x, y), 7)
    elif kind == "sword":
        pygame.draw.line(screen, (120, 120, 130), (x - 7, y + 7), (x + 7, y - 7), 3)
        pygame.draw.line(screen, INK, (x - 7, y - 1), (x - 1, y + 7), 3)
    elif kind == "flag":
        pygame.draw.line(screen, INK, (x - 6, y + 9), (x - 6, y - 9), 2)
        pygame.draw.polygon(screen, RED, [(x - 5, y - 9), (x + 8, y - 5), (x - 5, y - 1)])
    elif kind == "star":
        pygame.draw.polygon(screen, GOLD, art.polygon((x, y), 9, 5, -math.pi / 2))


def panel(screen, env, message, fps, paused):
    x = env.width * CELL
    height = screen.get_height()
    key = ("parchment", height)
    if key not in _cache:
        paper = art.texture(height, PANEL, (196, 168, 120), (238, 220, 180), 3, seed=8, contrast=1.3)
        paper.blit(art.vignette((PANEL, height), 120), (0, 0))
        _cache[key] = paper
    screen.blit(_cache[key], (x, 0))
    pygame.draw.rect(screen, INK_LIGHT, (x + 8, 8, PANEL - 16, height - 16), 2, border_radius=6)
    pygame.draw.rect(screen, INK_LIGHT, (x + 13, 13, PANEL - 26, height - 26), 1, border_radius=4)
    title = font("georgia", 28, bold=True)
    body = font("georgia", 18)
    italic = font("georgia", 16, italic=True)
    screen.blit(title.render("The Siege", True, INK), (x + 28, 22))
    pygame.draw.line(screen, INK_LIGHT, (x + 28, 64), (x + PANEL - 28, 64), 2)
    y = 78
    rows = [("flag", "Wave", f"{min(env.wave + 1, len(env.waves))} of {len(env.waves)}"),
            ("heart", "Lives", str(env.lives)), ("coin", "Gold", str(env.gold)),
            ("sword", "Slain", str(env.kills)), ("star", "Score", f"{env.score:.0f}")]
    for kind, label, value in rows:
        icon(screen, kind, x + 40, y + 11)
        screen.blit(body.render(label, True, INK_LIGHT), (x + 60, y))
        screen.blit(body.render(value, True, INK), (x + 170, y))
        y += 30
    y += 8
    pygame.draw.line(screen, INK_LIGHT, (x + 28, y), (x + PANEL - 28, y), 1)
    y += 12
    screen.blit(italic.render("Approaching the keep:", True, INK_LIGHT), (x + 28, y))
    y += 30
    mix = wave_mix(env.waves, env.wave)
    names = {"runner": "goblins", "soldier": "raiders", "tank": "trolls"}
    for kind in mix:
        if mix[kind] > 0 and not env.done:
            art.shaded_circle(screen, (x + 40, y + 11), 9, CREATURES[kind]["body"])
            screen.blit(body.render(f"{mix[kind]}  {names[kind]}", True, INK), (x + 60, y))
            y += 28
    y += 10
    for line in message.split("\n"):
        if line:
            screen.blit(italic.render(line, True, INK), (x + 28, y))
            y += 22
    small = font("georgia", 13)
    screen.blit(small.render("up/down speed   P pause   T counsel", True, INK_LIGHT), (x + 28, height - 44))
    screen.blit(small.render(f"speed {fps}" + ("   paused" if paused else ""), True, INK_LIGHT), (x + 28, height - 26))
    if env.done:
        label = title.render("Victory!" if env.won else "The keep has fallen", True, INK if env.won else RED)
        screen.blit(label, (x + 28, height - 86))


# ---------- one frame ----------

def draw_frame(screen, env, enemies, shots, hover, progress, thoughts, message, fps, paused):
    _frame[0] += 1
    canvas = grass(env).copy()
    canvas.blit(road(env), (0, 0))
    if hover is not None:
        layer = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
        for cell in tower_area(hover, env.height, env.width):
            pygame.draw.rect(layer, (255, 240, 180, 55), rect(cell).inflate(-8, -8), border_radius=14)
        canvas.blit(layer, (0, 0))
    for r in range(env.height):
        for c in range(env.width):
            if env.rocks[r, c]:
                boulder(canvas, (r, c))
            elif env.walls[r, c]:
                palisade(canvas, (r, c))
    if shots:
        for t_cell, e_cell in shots:
            a, b = center(t_cell), center(e_cell)
            _aim[t_cell] = math.atan2(b[1] - a[1], b[0] - a[0])
    cave(canvas, env.spawn)
    for t_cell in env.towers:
        tower(canvas, t_cell)
    keep(canvas, env.base)
    if enemies is not None:
        for enemy in sorted(enemies, key=lambda e: e.step):
            x, y, angle = enemy_place(env.path, enemy, progress)
            creature(canvas, enemy, x, y, angle)
        if shots:
            arrows(canvas, shots, progress)
    elif thoughts is not None:
        thoughts_overlay(canvas, env, thoughts)
    key = ("light", canvas.get_size())
    if key not in _cache:  # warm sunlight from the top left, darker corners
        w, h = canvas.get_size()
        light = art.vertical_gradient((w, h), (40, 30, 10), (0, 0, 0))
        _cache[key] = (light, art.vignette((w, h), 140))
    light, shade = _cache[key]
    canvas.blit(light, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    canvas.blit(shade, (0, 0))
    screen.blit(pygame.transform.smoothscale(canvas, (env.width * CELL, env.height * CELL)), (0, 0))
    if enemies is None and thoughts is not None:
        numbers(screen, env, thoughts)
    panel(screen, env, message, fps, paused)
