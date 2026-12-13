# Museum heist look: at night, thieves sneak through "The Grand Gallery" to steal the
# Mona Lisa, and the agent places guards and velvet ropes to stop them.
# The famous paintings are all centuries old (public domain) and drawn here by code.
#   board:   a parquet floor, the thieves' route as a red carpet
#   rocks:   gallery walls, each with a famous painting
#   walls:   velvet rope barriers         towers: security guards with stun batons
#   spawn:   a forced-open floor hatch    base:   the Mona Lisa behind glass
#   enemies: pickpockets (runner), burglars with a loot bag (soldier), safecrackers (tank)
# Objects stand up from the floor (a little 3D), and the room is lit by spotlights.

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

GOLD, GOLD_DARK, GOLD_LIGHT = (205, 165, 70), (120, 84, 28), (250, 220, 140)
CRIMSON = (150, 20, 32)
NAVY = (34, 44, 86)
ZAP = (120, 200, 255)
THIEVES = {
    "runner": {"size": 0.20, "name": "pickpockets"},
    "soldier": {"size": 0.24, "name": "burglars"},
    "tank": {"size": 0.30, "name": "safecrackers"},
}

_cache = {}
_aim = {}
_frame = [0]
_fx = art.Effects(life=22)


def font(name, size, bold=False, italic=False):
    key = (name, size, bold, italic)
    if key not in _cache:
        _cache[key] = pygame.font.SysFont(name, size, bold=bold, italic=italic)
    return _cache[key]


def center(cell):
    return (cell[1] * C + C // 2, cell[0] * C + C // 2)


def rect(cell):
    return pygame.Rect(cell[1] * C, cell[0] * C, C, C)


# ---------- the paintings (stylized, drawn into a w x h surface) ----------

def paint_mona_lisa(w, h):
    s = art.vertical_gradient((w, h), (118, 128, 92), (64, 54, 30))
    for k in range(4):  # the hazy landscape
        y = h * (0.12 + 0.08 * k)
        pts = [(x, y + math.sin(x / w * 6 + k) * h * 0.03) for x in range(0, w + 1, max(1, w // 12))]
        pygame.draw.lines(s, art.mix((150, 165, 130), (90, 90, 60), k / 4), False, pts, max(1, h // 40))
    pygame.draw.polygon(s, (36, 28, 18), [(w * 0.08, h), (w * 0.24, h * 0.6), (w * 0.76, h * 0.6), (w * 0.92, h)])
    pygame.draw.ellipse(s, (44, 30, 18), (w * 0.30, h * 0.12, w * 0.40, h * 0.56))      # hair
    pygame.draw.polygon(s, (196, 150, 96), [(w * 0.40, h * 0.52), (w * 0.60, h * 0.52), (w * 0.5, h * 0.7)])
    pygame.draw.ellipse(s, (214, 172, 112), (w * 0.37, h * 0.18, w * 0.26, h * 0.34))   # face
    pygame.draw.ellipse(s, (232, 196, 140), (w * 0.41, h * 0.21, w * 0.12, h * 0.14))
    for ex in (0.44, 0.56):
        pygame.draw.circle(s, (60, 40, 24), (w * ex, h * 0.31), max(1, w // 40))
    pygame.draw.arc(s, (120, 70, 50), (w * 0.44, h * 0.36, w * 0.12, h * 0.07), math.pi + 0.5, 2 * math.pi - 0.5, max(1, w // 60))
    pygame.draw.ellipse(s, (206, 160, 104), (w * 0.30, h * 0.80, w * 0.40, h * 0.12))  # folded hands
    tint = pygame.Surface((w, h), pygame.SRCALPHA)
    tint.fill((200, 170, 60, 40))  # old varnish
    s.blit(tint, (0, 0))
    return s


def paint_starry_night(w, h):
    s = art.vertical_gradient((w, h), (24, 46, 120), (16, 30, 80))
    for k in range(5):  # swirls in the sky
        cx, cy = w * (0.25 + 0.15 * k), h * (0.25 + 0.05 * (k % 2))
        r = w * 0.12
        pygame.draw.arc(s, (110, 160, 230), (cx - r, cy - r * 0.6, 2 * r, 1.2 * r), 0.3, 4.5, max(1, w // 40))
        pygame.draw.arc(s, (210, 225, 255), (cx - r * 0.6, cy - r * 0.35, 1.2 * r, 0.7 * r), 1.0, 5.0, max(1, w // 60))
    rng = random.Random(4)
    for k in range(7):  # stars with halos
        x, y = rng.uniform(0.1, 0.9) * w, rng.uniform(0.05, 0.45) * h
        pygame.draw.circle(s, (230, 210, 90), (x, y), w * 0.05, max(1, w // 50))
        pygame.draw.circle(s, (255, 240, 140), (x, y), w * 0.022)
    pygame.draw.circle(s, (250, 200, 60), (w * 0.86, h * 0.14), w * 0.07)                # moon
    pygame.draw.circle(s, (24, 46, 120), (w * 0.84, h * 0.12), w * 0.055)
    hills = [(0, h)] + [(x, h * 0.72 + math.sin(x / w * 5) * h * 0.05) for x in range(0, w + 1, max(1, w // 10))] + [(w, h)]
    pygame.draw.polygon(s, (20, 34, 70), hills)
    for k in range(5):  # the village
        x = w * (0.45 + 0.09 * k)
        pygame.draw.rect(s, (60, 70, 90), (x, h * 0.80, w * 0.06, h * 0.06))
        pygame.draw.rect(s, (240, 210, 90), (x + w * 0.02, h * 0.82, w * 0.015, h * 0.02))
    flame = [(w * 0.10, h), (w * 0.12, h * 0.6), (w * 0.17, h * 0.35), (w * 0.2, h * 0.08), (w * 0.24, h * 0.4),
             (w * 0.29, h * 0.62), (w * 0.31, h)]
    pygame.draw.polygon(s, (22, 34, 22), flame)                                           # cypress
    return s


def paint_scream(w, h):
    s = pygame.Surface((w, h))
    colors = [(232, 120, 40), (200, 60, 40), (240, 180, 70), (220, 90, 40), (180, 50, 40)]
    for k in range(10):  # the burning sky
        y = h * k * 0.06
        pts = [(x, y + math.sin(x / w * 7 + k) * h * 0.03) for x in range(0, w + 1, max(1, w // 12))]
        pygame.draw.polygon(s, colors[k % 5], pts + [(w, y + h * 0.08), (0, y + h * 0.08)])
    pygame.draw.rect(s, (40, 70, 130), (w * 0.35, h * 0.55, w * 0.65, h * 0.2))             # fjord
    pygame.draw.polygon(s, (90, 60, 40), [(0, h * 0.55), (w * 0.35, h * 0.55), (w * 0.2, h), (0, h)])
    pygame.draw.polygon(s, (130, 90, 55), [(0, h * 0.75), (w, h * 0.45), (w, h * 0.62), (w * 0.2, h)])  # bridge
    pygame.draw.line(s, (60, 40, 30), (0, h * 0.72), (w, h * 0.42), max(1, w // 40))
    pygame.draw.polygon(s, (40, 40, 60), [(w * 0.38, h), (w * 0.44, h * 0.62), (w * 0.58, h * 0.62), (w * 0.62, h)])
    pygame.draw.ellipse(s, (226, 214, 172), (w * 0.40, h * 0.40, w * 0.2, h * 0.28))      # the face
    for ex in (0.46, 0.54):
        pygame.draw.ellipse(s, (40, 30, 30), (w * ex - w * 0.02, h * 0.48, w * 0.04, h * 0.05))
    pygame.draw.ellipse(s, (40, 30, 30), (w * 0.48, h * 0.58, w * 0.04, h * 0.06))
    for side in (-1, 1):
        pygame.draw.line(s, (226, 214, 172), (w * (0.5 + side * 0.1), h * 0.5), (w * (0.5 + side * 0.16), h * 0.68), max(1, w // 30))
    return s


def paint_great_wave(w, h):
    s = pygame.Surface((w, h))
    s.fill((232, 218, 184))
    pygame.draw.polygon(s, (120, 120, 150), [(w * 0.5, h * 0.62), (w * 0.62, h * 0.48), (w * 0.74, h * 0.62)])  # mountain
    pygame.draw.polygon(s, (250, 250, 250), [(w * 0.58, h * 0.53), (w * 0.62, h * 0.48), (w * 0.66, h * 0.53)])
    wave = [(0, h), (0, h * 0.35)]
    for k in range(13):
        a = math.pi * 1.1 * k / 12
        wave.append((w * 0.35 + w * 0.3 * math.cos(math.pi - a), h * 0.45 - h * 0.35 * math.sin(a)))
    wave += [(w * 0.55, h * 0.6), (w, h * 0.7), (w, h)]
    pygame.draw.polygon(s, (30, 60, 122), wave)
    inner = [(x * 0.92 + w * 0.02, y * 0.92 + h * 0.08) for x, y in wave[2:12]]
    pygame.draw.lines(s, (90, 130, 190), False, inner, max(1, w // 30))
    for k in range(14):  # the claws of foam
        a = math.pi * 1.1 * k / 13
        x, y = w * 0.35 + w * 0.3 * math.cos(math.pi - a), h * 0.45 - h * 0.35 * math.sin(a)
        pygame.draw.circle(s, (250, 250, 245), (x, y), max(2, w * 0.03))
    for k in range(2):  # boats
        pygame.draw.ellipse(s, (220, 200, 160), (w * (0.15 + 0.4 * k), h * (0.75 + 0.06 * k), w * 0.25, h * 0.05))
    return s


def paint_pearl_earring(w, h):
    s = pygame.Surface((w, h))
    s.fill((22, 20, 16))
    pygame.draw.polygon(s, (190, 150, 70), [(w * 0.2, h), (w * 0.35, h * 0.68), (w * 0.7, h * 0.66), (w * 0.85, h)])
    pygame.draw.ellipse(s, (232, 200, 160), (w * 0.33, h * 0.3, w * 0.34, h * 0.42))      # face
    pygame.draw.ellipse(s, (250, 226, 190), (w * 0.38, h * 0.36, w * 0.14, h * 0.16))
    pygame.draw.ellipse(s, (40, 80, 170), (w * 0.30, h * 0.14, w * 0.42, h * 0.26))      # blue turban
    pygame.draw.polygon(s, (220, 180, 70), [(w * 0.62, h * 0.2), (w * 0.8, h * 0.18), (w * 0.72, h * 0.7)])
    pygame.draw.circle(s, (70, 50, 40), (w * 0.44, h * 0.46), max(1, w // 35))
    pygame.draw.circle(s, (70, 50, 40), (w * 0.57, h * 0.46), max(1, w // 35))
    pygame.draw.circle(s, (160, 70, 60), (w * 0.5, h * 0.62), max(1, w // 30))
    pygame.draw.circle(s, (235, 235, 240), (w * 0.37, h * 0.62), max(2, w * 0.04))         # the pearl
    pygame.draw.circle(s, (255, 255, 255), (w * 0.36, h * 0.61), max(1, w * 0.015))
    return s


def paint_sunflowers(w, h):
    s = art.vertical_gradient((w, h), (226, 196, 90), (200, 160, 60))
    pygame.draw.rect(s, (170, 120, 50), (0, h * 0.82, w, h * 0.18))
    pygame.draw.polygon(s, (214, 160, 70), [(w * 0.36, h * 0.86), (w * 0.32, h * 0.6), (w * 0.68, h * 0.6), (w * 0.64, h * 0.86)])
    rng = random.Random(9)
    for k in range(7):
        x, y = w * rng.uniform(0.2, 0.8), h * rng.uniform(0.15, 0.5)
        pygame.draw.line(s, (90, 110, 40), (x, y), (w * 0.5, h * 0.62), max(1, w // 50))
        for p in range(10):
            a = p * math.pi / 5
            pygame.draw.circle(s, (240, 170, 30), (x + w * 0.06 * math.cos(a), y + w * 0.06 * math.sin(a)), w * 0.035)
        pygame.draw.circle(s, (110, 70, 20), (x, y), w * 0.045)
    return s


PAINTINGS = [paint_starry_night, paint_scream, paint_great_wave, paint_pearl_earring, paint_sunflowers]


def painting(name_index, w, h):
    key = ("painting", name_index, w, h)
    if key not in _cache:
        if name_index == "mona":
            _cache[key] = paint_mona_lisa(w, h)
        else:
            _cache[key] = PAINTINGS[name_index](w, h)
    return _cache[key]


def gold_frame(canvas, box):
    t = max(5, int(box.width * 0.07))
    outer = box.inflate(2 * t, 2 * t)
    art.soft_shadow(canvas, outer, offset=(6, 8), alpha=150, amount=4)
    for i in range(t):
        shade = art.mix(GOLD_DARK, GOLD_LIGHT, math.sin(i / t * math.pi) ** 0.7)
        pygame.draw.rect(canvas, shade, outer.inflate(-2 * i, -2 * i), 1)
    pygame.draw.rect(canvas, GOLD_DARK, box.inflate(2, 2), 2)
    for corner in [outer.topleft, outer.topright, outer.bottomleft, outer.bottomright]:
        pygame.draw.circle(canvas, GOLD_LIGHT, corner, t * 0.6)
        pygame.draw.circle(canvas, GOLD_DARK, corner, t * 0.6, 2)


# ---------- the room ----------

def parquet(env):
    key = ("parquet", env.height, env.width)
    if key in _cache:
        return _cache[key]
    w, h = env.width * C, env.height * C
    surface = pygame.Surface((w, h))
    rng = random.Random(2)
    block = C // 2
    plank = block // 4
    for by in range(0, h, block):
        for bx in range(0, w, block):
            vertical = ((bx // block) + (by // block)) % 2 == 0
            for k in range(4):
                base = rng.choice([(132, 86, 46), (146, 96, 52), (122, 78, 40), (156, 104, 58)])
                if vertical:
                    r = pygame.Rect(bx + k * plank, by, plank, block)
                else:
                    r = pygame.Rect(bx, by + k * plank, block, plank)
                pygame.draw.rect(surface, base, r)
                for g in range(3):  # wood grain
                    if vertical:
                        x = r.x + rng.randrange(3, plank - 2)
                        pygame.draw.line(surface, art.mix(base, (60, 36, 16), 0.25), (x, r.y + 2), (x + rng.randint(-2, 2), r.bottom - 2), 1)
                    else:
                        y = r.y + rng.randrange(3, plank - 2)
                        pygame.draw.line(surface, art.mix(base, (60, 36, 16), 0.25), (r.x + 2, y), (r.right - 2, y + rng.randint(-2, 2)), 1)
                pygame.draw.rect(surface, (70, 42, 20), r, 1)
    sheen = art.vertical_gradient((w, h), (60, 50, 40), (0, 0, 0))
    surface.blit(sheen, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    grid = pygame.Surface((w, h), pygame.SRCALPHA)
    for r in range(env.height + 1):
        pygame.draw.line(grid, (40, 20, 10, 60), (0, r * C), (w, r * C), 2)
    for c in range(env.width + 1):
        pygame.draw.line(grid, (40, 20, 10, 60), (c * C, 0), (c * C, h), 2)
    surface.blit(grid, (0, 0))
    _cache[key] = surface
    return surface


def carpet(env):
    key = ("carpet", tuple(env.path))
    if key in _cache:
        return _cache[key]
    w, h = env.width * C, env.height * C
    layer = pygame.Surface((w, h), pygame.SRCALPHA)
    points = [center(cell) for cell in env.path]
    if len(points) > 1:
        for width, color in [(0.70, (40, 20, 10, 120)), (0.64, GOLD + (255,)), (0.58, (110, 12, 22, 255)),
                             (0.50, CRIMSON + (255,))]:
            pygame.draw.lines(layer, color, False, points, int(C * width))
            for p in points:
                pygame.draw.rect(layer, color, (p[0] - C * width / 2, p[1] - C * width / 2, C * width, C * width))
        texture = art.texture(h, w, (120, 14, 26), (176, 36, 48), 6, seed=17, contrast=1.2).convert_alpha()
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        for p in points:
            pygame.draw.rect(mask, (255, 255, 255, 255), (p[0] - C * 0.24, p[1] - C * 0.24, C * 0.48, C * 0.48))
        pygame.draw.lines(mask, (255, 255, 255, 255), False, points, int(C * 0.48))
        texture.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        layer.blit(texture, (0, 0))
        for i in range(len(points) - 1):  # a small gold pattern down the middle
            (x0, y0), (x1, y1) = points[i], points[i + 1]
            pygame.draw.circle(layer, (210, 160, 70, 170), ((x0 + x1) / 2, (y0 + y1) / 2), 5)
    _cache[key] = layer
    return layer


def gallery_wall(canvas, cell, art_index):
    box = rect(cell)
    top = pygame.Rect(box.x + 6, box.y - C * 0.18, C - 12, C * 0.22)        # stands up into the row above
    front = pygame.Rect(box.x + 6, top.bottom, C - 12, box.bottom - 10 - top.bottom)
    art.soft_shadow(canvas, pygame.Rect(box.x + 10, box.bottom - 30, C - 10, 36), offset=(14, 6), alpha=150)
    pygame.draw.rect(canvas, (230, 222, 206), top, border_radius=3)
    pygame.draw.rect(canvas, (180, 172, 156), top, 2, border_radius=3)
    damask = art.vertical_gradient(front.size, (52, 84, 72), (30, 52, 44))
    canvas.blit(damask, front)
    for k in range(4):
        pygame.draw.line(canvas, (44, 72, 62), (front.x + 12 + k * 30, front.y + 4), (front.x + 12 + k * 30, front.bottom - 4), 1)
    pygame.draw.rect(canvas, (24, 40, 34), front, 2)
    pygame.draw.rect(canvas, (200, 190, 170), (front.x - 2, front.bottom - 8, front.width + 4, 10))  # skirting
    pic = pygame.Rect(0, 0, int(front.width * 0.80), int(front.height * 0.72))
    pic.center = (front.centerx, front.y + front.height * 0.47)
    canvas.blit(painting(art_index, pic.width, pic.height), pic)
    gold_frame(canvas, pic)
    pygame.draw.rect(canvas, GOLD, (front.centerx - 14, top.bottom - 2, 28, 8), border_radius=3)    # picture lamp
    return pic


def velvet_rope(canvas, cell):
    box = rect(cell)
    posts = [(box.x + 22, box.bottom - 22), (box.right - 22, box.bottom - 22)]
    for x, y in posts:
        art.soft_shadow(canvas, pygame.Rect(x - 16, y - 8, 32, 16), offset=(8, 4), alpha=140, amount=3)
    tops = [(x, y - C * 0.55) for x, y in posts]
    sag = [(tops[0][0] + (tops[1][0] - tops[0][0]) * t, tops[0][1] + 6 + math.sin(t * math.pi) * C * 0.22)
           for t in [k / 12 for k in range(13)]]
    pygame.draw.lines(canvas, (70, 6, 16), False, [(x, y + 4) for x, y in sag], 12)
    pygame.draw.lines(canvas, (180, 24, 40), False, sag, 10)
    pygame.draw.lines(canvas, (230, 90, 100), False, [(x, y - 3) for x, y in sag], 2)
    for (x, y), (tx, ty) in zip(posts, tops):
        pygame.draw.ellipse(canvas, GOLD_DARK, (x - 18, y - 8, 36, 16))
        pygame.draw.ellipse(canvas, GOLD, (x - 16, y - 10, 32, 14))
        for k in range(9):  # a round brass post
            shade = art.mix(GOLD_DARK, GOLD_LIGHT, math.sin(k / 8 * math.pi))
            pygame.draw.line(canvas, shade, (x - 4 + k, y - 4), (x - 4 + k, ty), 1)
        art.shaded_circle(canvas, (tx, ty), 9, GOLD, shine=0.6)


def guard(canvas, glow, cell):
    cx, cy = center(cell)
    angle = _aim.get(cell, math.pi / 2)
    ux, uy = math.cos(angle), math.sin(angle)
    # a security post marker on the floor
    pygame.draw.ellipse(canvas, (30, 50, 110), (cx - C * 0.36, cy + C * 0.06, C * 0.72, C * 0.3), 4)
    art.soft_shadow(canvas, pygame.Rect(cx - 26, cy + 14, 52, 22), offset=(10, 4), alpha=160, amount=3)
    step = math.sin(_frame[0] * 0.2 + cx) * 2
    feet_y = cy + C * 0.22
    for side in (-1, 1):  # legs
        pygame.draw.rect(canvas, (24, 28, 50), (cx + side * 9 - 6, feet_y - 34 + (step if side > 0 else -step) * 0.3, 12, 34),
                         border_radius=4)
    torso = pygame.Rect(cx - 20, feet_y - 72, 40, 44)
    for k in range(torso.width):  # a shaded jacket
        shade = art.mix((16, 22, 50), (70, 84, 150), math.sin(k / torso.width * math.pi) ** 0.6)
        pygame.draw.line(canvas, shade, (torso.x + k, torso.y + 6), (torso.x + k, torso.bottom))
    pygame.draw.rect(canvas, (16, 22, 50), torso, 2, border_radius=8)
    pygame.draw.circle(canvas, GOLD, (cx - 9, torso.y + 16), 5)                      # badge
    hand = (cx + ux * 30, torso.y + 22 + uy * 16)
    pygame.draw.line(canvas, (40, 52, 100), (cx + 12 * (1 if ux >= 0 else -1), torso.y + 14), hand, 10)
    tip = (hand[0] + ux * 22, hand[1] + uy * 14)
    pygame.draw.line(canvas, (30, 30, 30), hand, tip, 7)                             # stun baton
    pygame.draw.line(canvas, (240, 200, 40), hand, ((hand[0] + tip[0]) / 2, (hand[1] + tip[1]) / 2), 3)
    pygame.draw.circle(glow, (40, 90, 140), tip, 8)
    art.shaded_circle(canvas, (cx, torso.y - 14), 16, (226, 180, 140), shine=0.5, dark=0.3)       # head
    pygame.draw.ellipse(canvas, (20, 26, 60), (cx - 18, torso.y - 34, 36, 18))         # cap
    pygame.draw.ellipse(canvas, (12, 14, 30), (cx - 20 + ux * 6, torso.y - 22, 40, 8))
    pygame.draw.circle(canvas, GOLD, (cx, torso.y - 27), 3)
    return tip


def hatch(canvas, glow, cell):
    cx, cy = center(cell)
    box = pygame.Rect(cx - C * 0.34, cy - C * 0.28, C * 0.68, C * 0.56)
    pygame.draw.rect(canvas, (70, 70, 76), box.inflate(12, 12), border_radius=6)
    pygame.draw.rect(canvas, (8, 8, 10), box, border_radius=4)
    for k in range(5):  # the pried-open grate leaning to the side
        pygame.draw.line(canvas, (120, 120, 128), (box.right + 4, box.y + k * 14), (box.right + 30, box.y - 16 + k * 14), 4)
    rng = random.Random(3)
    for k in range(8):  # broken glass
        x, y = cx + rng.uniform(-50, 50), cy + rng.uniform(-50, 50)
        pygame.draw.polygon(canvas, (200, 220, 230), [(x, y), (x + rng.uniform(4, 10), y + 3), (x + 3, y + rng.uniform(5, 10))])
    pulse = 0.5 + 0.5 * math.sin(_frame[0] * 0.25)
    pygame.draw.circle(glow, (int(150 * pulse), 10, 10), (cx, cy - C * 0.36), 14)
    pygame.draw.circle(canvas, (200, 30, 30), (cx, cy - C * 0.36), 7)


def mona_lisa(canvas, glow, cell):
    box = rect(cell)
    top = pygame.Rect(box.x - 6, box.y - C * 0.55, C + 12, C * 0.2)
    front = pygame.Rect(box.x - 6, top.bottom, C + 12, box.bottom - 6 - top.bottom)
    art.soft_shadow(canvas, pygame.Rect(box.x - 4, box.bottom - 36, C + 16, 44), offset=(16, 6), alpha=170)
    pygame.draw.rect(canvas, (236, 228, 212), top, border_radius=4)
    canvas.blit(art.vertical_gradient(front.size, (128, 30, 36), (80, 16, 22)), front)
    pygame.draw.rect(canvas, (50, 10, 14), front, 2)
    pic = pygame.Rect(0, 0, int(front.width * 0.74), int(front.height * 0.76))
    pic.center = (front.centerx, front.y + front.height * 0.45)
    canvas.blit(painting("mona", pic.width, pic.height), pic)
    gold_frame(canvas, pic)
    glass = pygame.Surface(pic.inflate(30, 30).size, pygame.SRCALPHA)
    glass.fill((180, 220, 255, 18))
    pygame.draw.line(glass, (255, 255, 255, 60), (10, glass.get_height() - 10), (glass.get_width() * 0.6, 10), 6)
    canvas.blit(glass, pic.inflate(30, 30))
    pygame.draw.rect(canvas, (200, 230, 255), pic.inflate(30, 30), 2)
    plaque = pygame.Rect(0, 0, 50, 14)
    plaque.center = (front.centerx, front.bottom - 12)
    pygame.draw.rect(canvas, GOLD, plaque, border_radius=2)
    pygame.draw.rect(canvas, GOLD_DARK, plaque, 1, border_radius=2)


# ---------- thieves ----------

def enemy_place(path, enemy, progress):
    here = center(path[enemy.step])
    there = center(path[min(enemy.step + 1, len(path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    x = here[0] + (there[0] - here[0]) * share
    y = here[1] + (there[1] - here[1]) * share
    return x, y, there[0] - here[0]


def thief(canvas, glow, enemy, x, y, dx):
    s = C * THIEVES[enemy.kind]["size"]
    facing = 1 if dx >= 0 else -1
    walk = math.sin(_frame[0] * 0.6 + x * 0.1)
    feet = y + s * 0.9
    art.soft_shadow(canvas, pygame.Rect(x - s * 0.8, feet - 8, s * 1.6, 16), offset=(8, 2), alpha=160, amount=3)
    if enemy.kind == "soldier":  # the loot bag on the back
        art.shaded_circle(canvas, (x - facing * s * 0.7, feet - s * 1.7), s * 0.55, (150, 110, 60))
        pygame.draw.line(canvas, (90, 60, 30), (x - facing * s * 0.6, feet - s * 2.2), (x + facing * s * 0.2, feet - s * 2.0), 3)
    for side, phase in ((-1, walk), (1, -walk)):  # legs
        pygame.draw.line(canvas, (20, 20, 24), (x + side * s * 0.22, feet - s * 0.9), (x + side * s * 0.22 + phase * s * 0.3, feet), 9)
    torso = pygame.Rect(x - s * 0.5, feet - s * 2.0, s, s * 1.15)
    if enemy.kind == "runner":  # a striped shirt
        for k in range(6):
            color = (235, 235, 235) if k % 2 == 0 else (25, 25, 30)
            pygame.draw.rect(canvas, color, (torso.x, torso.y + k * torso.height / 6, torso.width, torso.height / 6 + 1))
    else:
        color = (30, 30, 36) if enemy.kind == "soldier" else (70, 76, 84)
        for k in range(int(torso.width)):
            shade = art.mix(art.mix(color, (0, 0, 0), 0.4), art.mix(color, (255, 255, 255), 0.3), math.sin(k / torso.width * math.pi))
            pygame.draw.line(canvas, shade, (torso.x + k, torso.y), (torso.x + k, torso.bottom))
    pygame.draw.rect(canvas, (10, 10, 14), torso, 2, border_radius=6)
    head = (x + facing * 2, torso.y - s * 0.42)
    art.shaded_circle(canvas, head, s * 0.42, (224, 178, 136), shine=0.4, dark=0.3)
    pygame.draw.rect(canvas, (14, 14, 18), (head[0] - s * 0.44, head[1] - s * 0.12, s * 0.88, s * 0.24), border_radius=4)  # mask
    for side in (-1, 1):
        pygame.draw.circle(canvas, (255, 255, 255), (head[0] + side * s * 0.16 + facing * 3, head[1]), max(2, s * 0.07))
    if enemy.kind == "tank":  # helmet with a head lamp, and a drill
        pygame.draw.ellipse(canvas, (230, 180, 40), (head[0] - s * 0.48, head[1] - s * 0.55, s * 0.96, s * 0.5))
        lamp = (head[0] + facing * s * 0.35, head[1] - s * 0.3)
        pygame.draw.circle(canvas, (255, 255, 210), lamp, 5)
        pygame.draw.circle(glow, (120, 120, 80), lamp, 14)
        drill = (x + facing * s * 0.9, feet - s * 1.4)
        pygame.draw.rect(canvas, (200, 70, 30), (drill[0] - 10, drill[1] - 8, 20, 16), border_radius=4)
        pygame.draw.line(canvas, (190, 190, 200), drill, (drill[0] + facing * 24, drill[1]), 4)
    else:  # a beanie
        pygame.draw.ellipse(canvas, (20, 20, 26), (head[0] - s * 0.44, head[1] - s * 0.55, s * 0.88, s * 0.5))
    share = max(0.0, enemy.hp / enemy.max_hp)
    bar = pygame.Rect(x - 26, torso.y - s - 26, 52, 8)
    pygame.draw.rect(canvas, (20, 10, 10), bar.inflate(4, 4), border_radius=4)
    pygame.draw.rect(canvas, (230, 200, 60), (bar.x, bar.y, int(bar.width * share), bar.height), border_radius=3)


def zap(canvas, glow, start, end):
    rng = random.Random(_frame[0] * 31 + int(start[0]))
    points = [start]
    for k in range(1, 7):
        t = k / 7
        points.append((start[0] + (end[0] - start[0]) * t + rng.uniform(-10, 10),
                       start[1] + (end[1] - start[1]) * t + rng.uniform(-10, 10)))
    points.append(end)
    pygame.draw.lines(glow, (30, 70, 110), False, points, 7)
    pygame.draw.lines(canvas, (200, 235, 255), False, points, 2)
    pygame.draw.circle(glow, (60, 100, 140), end, 10)


def effects(canvas, glow, env, labels):
    for kind, x, y, age, enemy_kind in _fx.items:
        t = age / _fx.life
        if kind == "killed":  # caught: a puff of smoke, stars and a label
            for k in range(7):
                a = k * 2 * math.pi / 7
                d = C * 0.25 * t
                puff = pygame.Surface((80, 80), pygame.SRCALPHA)
                pygame.draw.circle(puff, (230, 230, 230, int(170 * (1 - t))), (40, 40), 14 + 18 * t)
                canvas.blit(puff, (x + d * math.cos(a) - 40, y - C * 0.2 + d * math.sin(a) - 40))
            for k in range(3):
                a = _frame[0] * 0.3 + k * 2 * math.pi / 3
                sx, sy = x + C * 0.22 * math.cos(a), y - C * 0.45 + C * 0.08 * math.sin(a)
                pygame.draw.polygon(canvas, (255, 230, 90), art.polygon((sx, sy), 8, 5, -math.pi / 2))
            labels.append(("CAUGHT!", x, y - C * 0.6 - C * 0.3 * t, 1 - t))
        else:  # it got through: the alarm
            bx, by = center(env.base)
            pygame.draw.circle(glow, art.mix((255, 30, 30), (0, 0, 0), t), (bx, by - C * 0.3), C * (0.5 + 0.6 * t), 10)
            labels.append(("ALARM!", bx, by - C * 0.9 - C * 0.2 * t, 1 - t))


# ---------- lighting ----------

def lightmap(env, size, paintings, guards):
    key = ("light", size, tuple(paintings), tuple(guards), env.base)
    if key in _cache:
        return _cache[key]
    for k in [k for k in _cache if k[0] == "light"]:
        del _cache[k]
    w, h = size
    small = pygame.Surface((w // 4, h // 4))
    small.fill((138, 132, 158))  # the dark room
    def pool(x, y, radius, color):
        for i in range(12, 0, -1):
            t = i / 12
            pygame.draw.circle(small, art.mix(color, (138, 132, 158), t ** 1.5), (x / 4, y / 4), radius * t / 4)
    for x, y in paintings:
        pool(x, y, C * 0.85, (255, 236, 200))
    for x, y in guards:
        pool(x, y, C * 0.6, (210, 220, 255))
    bx, by = center(env.base)
    pool(bx, by - C * 0.2, C * 1.5, (255, 246, 220))
    light = art.blur(pygame.transform.smoothscale(small, size), 6, passes=1)
    _cache[key] = light
    return light


# ---------- the side panel ----------

def panel(screen, env, message, fps, paused):
    x = env.width * CELL
    height = screen.get_height()
    key = ("panel", height)
    if key not in _cache:
        wall = art.texture(height, PANEL, (34, 56, 48), (56, 86, 74), 3, seed=12, contrast=1.2)
        for k in range(0, PANEL, 22):
            pygame.draw.line(wall, (44, 72, 62), (k, 0), (k, height), 1)
        plaque = pygame.Rect(18, 92, PANEL - 36, height - 150)
        pygame.draw.rect(wall, (236, 226, 200), plaque)
        for i in range(8):
            shade = art.mix(GOLD_DARK, GOLD_LIGHT, math.sin(i / 8 * math.pi))
            pygame.draw.rect(wall, shade, plaque.inflate(16 - 2 * i, 16 - 2 * i), 1)
        _cache[key] = wall
    screen.blit(_cache[key], (x, 0))
    title = font("georgia", 27, bold=True)
    sub = font("georgia", 15, italic=True)
    body = font("georgia", 18)
    small = font("georgia", 13)
    screen.blit(title.render("The Grand Gallery", True, GOLD_LIGHT), (x + 22, 18))
    screen.blit(sub.render("Protect the masterpiece tonight", True, (200, 210, 190)), (x + 24, 56))
    ink, soft = (50, 34, 20), (120, 92, 60)
    y = 108
    rows = [("Night", f"{min(env.wave + 1, len(env.waves))} of {len(env.waves)}"),
            ("Alarms left", str(env.lives)), ("Budget", f"€ {env.gold}"),
            ("Thieves caught", str(env.kills)), ("Score", f"{env.score:.0f}")]
    for label, value in rows:
        screen.blit(body.render(label, True, soft), (x + 36, y))
        screen.blit(body.render(value, True, ink), (x + 210, y))
        y += 28
    for i in range(10):  # the alarm lights
        color = (60, 170, 80) if i < env.lives else (190, 60, 50)
        pygame.draw.circle(screen, color, (x + 44 + i * 26, y + 10), 8)
        pygame.draw.circle(screen, (60, 40, 20), (x + 44 + i * 26, y + 10), 8, 1)
    y += 34
    pygame.draw.line(screen, soft, (x + 36, y), (x + PANEL - 36, y), 1)
    y += 10
    screen.blit(sub.render("Tonight's visitors:", True, soft), (x + 36, y))
    y += 26
    mix = wave_mix(env.waves, env.wave)
    for kind in mix:
        if mix[kind] > 0 and not env.done:
            art.shaded_circle(screen, (x + 46, y + 11), 8, (224, 178, 136))
            pygame.draw.rect(screen, (14, 14, 18), (x + 38, y + 8, 16, 5))
            screen.blit(body.render(f"{mix[kind]}  {THIEVES[kind]['name']}", True, ink), (x + 64, y))
            y += 26
    y += 8
    for line in message.split("\n"):
        if line:
            screen.blit(sub.render(line, True, ink), (x + 36, y))
            y += 22
    screen.blit(small.render("up/down speed   P pause   T the AI's plan", True, (200, 210, 190)), (x + 22, height - 44))
    screen.blit(small.render(f"speed {fps}" + ("   paused" if paused else ""), True, (200, 210, 190)), (x + 22, height - 26))
    if env.done:
        label = title.render("The painting is safe!" if env.won else "The Mona Lisa is gone!", True,
                             (60, 140, 70) if env.won else (180, 30, 30))
        screen.blit(label, (x + 30, height - 100))


# ---------- one frame ----------

def draw_frame(screen, env, enemies, shots, hover, progress, thoughts, message, fps, paused):
    _frame[0] += 1
    canvas = parquet(env).copy()
    glow = pygame.Surface(canvas.get_size())
    canvas.blit(carpet(env), (0, 0))
    if hover is not None:
        layer = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
        for cell in tower_area(hover, env.height, env.width):
            pygame.draw.rect(layer, (120, 180, 255, 50), rect(cell).inflate(-8, -8), border_radius=14)
        canvas.blit(layer, (0, 0))
    hatch(canvas, glow, env.spawn)
    if shots:
        for t_cell, e_cell in shots:
            a, b = center(t_cell), center(e_cell)
            _aim[t_cell] = math.atan2(b[1] - a[1], b[0] - a[0])

    # everything that stands up, drawn from the back row to the front row
    places = [] if enemies is None else [enemy_place(env.path, e, progress) for e in enemies]
    _fx.update(enemies, [(p[0], p[1]) for p in places])
    items = []
    for r in range(env.height):
        for c in range(env.width):
            if env.rocks[r, c]:
                items.append((center((r, c))[1], "wall", (r, c)))
            elif env.walls[r, c]:
                items.append((center((r, c))[1], "rope", (r, c)))
    for t_cell in env.towers:
        items.append((center(t_cell)[1] + 1, "guard", t_cell))
    items.append((center(env.base)[1] + 2, "base", env.base))
    if enemies is not None:
        for enemy, place in zip(enemies, places):
            items.append((place[1] + 3, "thief", (enemy, place)))
    items.sort(key=lambda item: item[0])
    paintings = []
    tips = {}
    for y, kind, what in items:
        if kind == "wall":
            pic = gallery_wall(canvas, what, (what[0] * 7 + what[1] * 3) % len(PAINTINGS))
            paintings.append(pic.center)
        elif kind == "rope":
            velvet_rope(canvas, what)
        elif kind == "guard":
            tips[what] = guard(canvas, glow, what)
        elif kind == "base":
            mona_lisa(canvas, glow, what)
        else:
            enemy, (x, ey, dx) = what
            thief(canvas, glow, enemy, x, ey, dx)
    labels = []
    effects(canvas, glow, env, labels)
    if enemies is not None and shots and progress < 0.6:
        for t_cell, e_cell in shots:
            start = tips.get(t_cell, center(t_cell))
            end = center(e_cell)
            zap(canvas, glow, start, (end[0], end[1] - C * 0.15))

    light = lightmap(env, canvas.get_size(), paintings, [center(t) for t in env.towers])
    canvas.blit(light, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    art.add_glow(canvas, glow, amount=10, strength=1)
    if any(item[0] == "escaped" for item in _fx.items):  # red alarm light over the room
        alarm = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
        alarm.fill((255, 0, 0, int(40 + 30 * math.sin(_frame[0] * 0.6))))
        canvas.blit(alarm, (0, 0))
    key = ("vignette", canvas.get_size())
    if key not in _cache:
        _cache[key] = art.vignette(canvas.get_size(), 150)
    canvas.blit(_cache[key], (0, 0))
    screen.blit(pygame.transform.smoothscale(canvas, (env.width * CELL, env.height * CELL)), (0, 0))

    tag = font("georgia", 16, bold=True)
    for text, x, y, alpha in labels:
        label = tag.render(text, True, (255, 240, 160) if text == "CAUGHT!" else (255, 90, 80))
        label.set_alpha(int(255 * alpha))
        box = label.get_rect(center=(x / SCALE, y / SCALE))
        box.clamp_ip(pygame.Rect(0, 0, env.width * CELL, env.height * CELL))
        screen.blit(label, box)
    if thoughts is not None and enemies is None:  # the AI's plan, on top so it stays bright
        n = env.n_cells
        layer = pygame.Surface((env.width * CELL, env.height * CELL), pygame.SRCALPHA)
        for r in range(env.height):
            for c in range(env.width):
                t, w = thoughts[n + r * env.width + c], thoughts[r * env.width + c]
                value = max(t, w)
                if value >= 0.02:
                    color = (90, 170, 255) if t >= w else (255, 80, 100)
                    box = pygame.Rect(c * CELL + 5, r * CELL + 5, CELL - 10, CELL - 10)
                    pygame.draw.rect(layer, color + (int(30 + 90 * value),), box, border_radius=8)
                    pygame.draw.rect(layer, color + (240,), box, 2, border_radius=8)
        screen.blit(layer, (0, 0))
        small = font("georgia", 14, bold=True)
        for r in range(env.height):
            for c in range(env.width):
                value = max(thoughts[n + r * env.width + c], thoughts[r * env.width + c])
                if value >= 0.02:
                    screen.blit(small.render(str(int(100 * value)), True, (255, 255, 255)), (c * CELL + 8, r * CELL + 6))
    panel(screen, env, message, fps, paused)
