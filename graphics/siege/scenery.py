# The scenery of the "siege" theme, drawn with the tools in shapes.py: stone towers,
# trees, rocks, palisades, the castle, the goblin cave, banners and ground shadows.
# Things are drawn at 128 pixels per tile (twice the game size) and shrunk later.

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from graphics.siege.shapes import (E, bark, box_front, box_top, cone, cylinder, disc, ellipsoid, flat, grain,
                                   hash01, planks, rgb, shade, smooth, stone_blocks, tex, tube)

C = 128                   # one tile while drawing
SHADOW = [0.85, -0.36]    # where a shadow falls, per pixel of height (long, golden-hour shadows)
GLOWS = []                # lights that the drawings ask for: (x, y, radius, colour, strength)
LOOK = dict(oak=[(66, 108, 46), (84, 116, 44)], pine=(40, 84, 58), rock=(150, 142, 128), moss=(84, 112, 50),
            roof=(150, 62, 48))
STONE = rgb(158, 152, 140)


class Shadows:
    def __init__(self, W, H):
        self.img = Image.new("L", (W, H), 0)
        self.contact = Image.new("L", (W, H), 0)
        self.d = ImageDraw.Draw(self.img)
        self.dc = ImageDraw.Draw(self.contact)

    def column(self, cx, cy, r, h, strength=200, ry=None):
        ry = ry or r * E
        dx, dy = SHADOW[0] * h, SHADOW[1] * h
        self.d.ellipse([cx - r, cy - ry, cx + r, cy + ry], fill=strength)
        self.d.ellipse([cx + dx - r, cy + dy - ry, cx + dx + r, cy + dy + ry], fill=strength)
        ln = math.hypot(dx, dy) or 1
        px, py = -dy / ln, dx / ln
        self.d.polygon([(cx + px * r, cy + py * ry), (cx - px * r, cy - py * ry),
                        (cx + dx - px * r, cy + dy - py * ry), (cx + dx + px * r, cy + dy + py * ry)], fill=strength)
        self.dc.ellipse([cx - r * 1.1, cy - ry * 1.1, cx + r * 1.1, cy + ry * 1.1], fill=150)

    def blob(self, cx, cy, rx, ry, h, strength=190):
        dx, dy = SHADOW[0] * h, SHADOW[1] * h
        self.d.ellipse([cx + dx - rx, cy + dy - ry, cx + dx + rx, cy + dy + ry], fill=strength)

    def apply(self, L):
        sh = np.asarray(self.img.filter(ImageFilter.GaussianBlur(4)), np.float32)[..., None] / 255
        ct = np.asarray(self.contact.filter(ImageFilter.GaussianBlur(9)), np.float32)[..., None] / 255
        cool = np.array([0.42, 0.50, 0.66], np.float32)
        L.rgb = L.rgb * (1 - sh * 0.72) + L.rgb * sh * 0.72 * cool * 0.7
        L.rgb *= (1 - 0.35 * ct)


def tower(L, cx, by, seed, face_left, figure):
    # a round stone tower; figure(L, cx, ytop, face_left) draws whoever stands on top
    r, h, pr, ph = 38, 118, 44, 26
    cylinder(L, cx, by, r, h, stone_blocks(STONE, 10, 18, seed))
    # door, arrow slit
    reg = L.region(cx - 13, by - 40, cx + 13, by + r * E)
    sl, X, Y = reg
    front = by + r * E * np.sqrt(np.clip(1 - ((X - cx) / r) ** 2, 0, 1))
    hh = front - Y
    inside = (np.abs(X - cx) <= 11) & (hh >= 0) & ((hh <= 26) | ((X - cx) ** 2 + (hh - 26) ** 2 <= 121))
    alb, ao = planks(rgb(110, 72, 44), 6)(None, None, X, Y)
    alb[(np.abs(hh - 9) < 1.5) | (np.abs(hh - 22) < 1.5)] = rgb(60, 58, 62)
    frame = (np.abs(X - cx) <= 14) & (hh >= 0) & ((hh <= 27) | ((X - cx) ** 2 + (hh - 26) ** 2 <= 196)) & ~inside
    n = np.broadcast_to(np.array([0, -1, 0.0], np.float32), X.shape + (3,))
    L.paint(sl, inside, shade(n, alb, ao * 0.85))
    L.paint(sl, frame, shade(n, np.broadcast_to(rgb(186, 180, 166), X.shape + (3,)).copy(), 1.0))
    for yy in (by - 78, by - 60):
        reg = L.region(cx - 4, yy - 10, cx + 4, yy + 10)
        sl, X, Y = reg
        n = np.broadcast_to(np.array([0, -1, 0.0], np.float32), X.shape + (3,))
        slit = (np.abs(X - cx) <= 1.6) & (np.abs(Y - yy) <= 9)
        L.paint(sl, slit, np.broadcast_to(rgb(18, 14, 16), X.shape + (3,)).copy())
    # corbels and parapet
    cylinder(L, cx, by - h + 8, pr - 3, 8, flat(rgb(96, 92, 88)), ground_ao=False)
    cylinder(L, cx, by - h, pr, ph, stone_blocks(STONE * 1.05, 9, 16, seed + 1), ground_ao=False)
    ytop = by - h - ph
    ey = pr * E
    thetas = [-1.25, -0.63, 0.0, 0.63, 1.25]
    # back merlons (their inner side faces us)
    reg = L.region(cx - pr, ytop - ey - 14, cx + pr, ytop)
    sl, X, Y = reg
    u = (X - cx) / pr
    su = np.sqrt(np.clip(1 - u * u, 0, 1))
    th = np.arcsin(np.clip(u, -1, 1))
    on = np.zeros_like(u, bool)
    for t in thetas:
        on |= np.abs(th - t) < 0.2
    back = on & (np.abs(u) <= 1) & (Y >= ytop - ey * su - 13) & (Y <= ytop - ey * su)
    n = np.stack([-u, -su, np.zeros_like(u)], -1)
    alb, ao = stone_blocks(STONE, 9, 14, seed + 2)(th * pr, ytop - ey * su - Y, u, X, Y)
    L.paint(sl, back, shade(n, alb, ao * 0.8))
    # the top: stone rim, the inside wall, the wooden floor
    disc(L, cx, ytop, pr, ey, lambda X, Y, u, v: (np.broadcast_to(STONE * 1.1, X.shape + (3,)) *
                                                (1 + 0.1 * grain(X, Y))[..., None], np.ones_like(X)))
    disc(L, cx, ytop, pr - 6, (pr - 6) * E, lambda X, Y, u, v: (np.broadcast_to(STONE * 0.55, X.shape + (3,)).copy(),
                                                             np.ones_like(X)), normal=(0, -1, 0.3))
    inner = lambda X, Y: ((X - cx) / (pr - 6)) ** 2 + ((Y - ytop) / ((pr - 6) * E)) ** 2 <= 1
    disc(L, cx, ytop + 6, pr - 6, (pr - 6) * E, lambda X, Y, u, v: planks(rgb(120, 84, 52), 6, False)(None, None, X, Y),
         keep=inner)
    figure(L, cx, ytop, face_left)
    # front merlons
    reg = L.region(cx - pr, ytop - 14, cx + pr, ytop + ey)
    sl, X, Y = reg
    u = (X - cx) / pr
    su = np.sqrt(np.clip(1 - u * u, 0, 1))
    th = np.arcsin(np.clip(u, -1, 1))
    on = np.zeros_like(u, bool)
    for t in thetas:
        on |= np.abs(th - t) < 0.2
    edge = ytop + ey * su
    rim = (np.abs(u) <= 1) & (Y <= edge) & (Y >= edge - 5)
    front_m = on & (np.abs(u) <= 1) & (Y <= edge) & (Y >= edge - 14)
    n = np.stack([u, -su, np.zeros_like(u)], -1)
    alb, ao = stone_blocks(STONE * 1.05, 9, 14, seed + 3)(th * pr, edge - Y + 30, u, X, Y)
    L.paint(sl, front_m | rim, shade(n, alb, ao))
    top_m = on & (np.abs(Y - (edge - 14)) < 1.5) & (np.abs(u) <= 1)
    L.paint(sl, top_m, shade(np.broadcast_to(np.array([0, 0, 1.0], np.float32), X.shape + (3,)),
                             np.broadcast_to(STONE * 1.2, X.shape + (3,)).copy(), 1.0))
    # torch beside the door
    tx, ty = cx + 17, by - 34
    reg = L.region(tx - 2, ty - 4, tx + 2, ty + 8)
    sl, X, Y = reg
    L.paint(sl, (np.abs(X - tx) < 1.5) & (Y > ty), np.broadcast_to(rgb(70, 46, 30), X.shape + (3,)).copy())
    ellipsoid(L, tx, ty - 2, 2.6, 4, rgb(255, 200, 90) * 1.6, rough=0.0, ao_bottom=0)
    GLOWS.append((tx, ty - 2, 18, (255, 150, 60), 0.4))


def tree(L, sh, cx, by, seed):
    rng = random.Random(seed)
    cylinder(L, cx, by, 7, 46, bark(rgb(92, 66, 46)))
    crown_y = by - 64
    blobs = []
    for i in range(11):
        a = rng.uniform(0, math.tau)
        dist = rng.uniform(0, 24)
        blobs.append((cx + math.cos(a) * dist, crown_y + math.sin(a) * dist * 0.75 + rng.uniform(-6, 6),
                      rng.uniform(16, 24)))
    blobs.sort(key=lambda b: b[1])
    sh.blob(cx, by, 40, 26, 62)
    green = rgb(*LOOK['oak'][seed % len(LOOK['oak'])])

    def leaves(X, Y, u, v, alb):
        clump = tex(X, Y, 0.8) + 0.5 * tex(X, Y, 0.3)
        return alb * (0.75 + 0.7 * clump)[..., None]

    for bx, byy, r0 in blobs:
        ellipsoid(L, bx, byy, r0, r0 * 0.9, green, rough=0.35, texfn=leaves, ao_bottom=0.5,
                  keep=lambda X, Y, u, v: u * u + v * v < 1 - 0.35 * (tex(X, Y, 0.7) + 0.5))


def pine(L, sh, cx, by, seed):
    cylinder(L, cx, by, 5, 20, bark(rgb(86, 60, 44)))
    sh.blob(cx, by, 24, 16, 80)
    for i, (r0, y0) in enumerate([(30, by - 22), (25, by - 44), (19, by - 64), (13, by - 82), (7, by - 96)]):
        def needles(X, Y, u, v, alb):
            return alb * (0.8 + 0.6 * tex(X, Y, 0.4))[..., None] * (0.75 + 0.35 * np.clip(-v, 0, 1))[..., None]
        ellipsoid(L, cx, y0, r0, r0 * 0.62, rgb(*LOOK['pine']), rough=0.35, texfn=needles, ao_bottom=0.6,
                  keep=lambda X, Y, u, v: (u * u + v * v < 1 - 0.3 * (tex(X, Y, 0.4) + 0.5)))


def boulders(L, sh, cx, by, seed):
    rng = random.Random(seed)
    parts = [(cx + rng.uniform(-8, 8), by - 6, rng.uniform(26, 34))]
    if rng.random() < 0.7:
        parts.append((cx + rng.choice([-1, 1]) * rng.uniform(20, 28), by + 10, rng.uniform(12, 17)))
    for x, y, r0 in sorted(parts, key=lambda p: p[1]):
        sh.blob(x, y + r0 * 0.4, r0 * 1.05, r0 * 0.6, r0 * 0.8, 170)
    for x, y, r0 in sorted(parts, key=lambda p: p[1]):
        def rock(X, Y, u, v, alb, x=x):
            moss = smooth(0.05, 0.25, tex(X, Y, 1.5)) * smooth(-0.1, -0.6, v)
            alb = alb * (1 + 0.35 * tex(X, Y, 0.5))[..., None]
            return alb * (1 - moss[..., None]) + rgb(*LOOK['moss']) * moss[..., None]
        ellipsoid(L, x, y - r0 * 0.25, r0, r0 * 0.78, rgb(*LOOK['rock']), rough=0.25, texfn=rock, ao_bottom=0.55,
                  keep=lambda X, Y, u, v: u * u + v * v < 1 - 0.18 * (tex(X, Y, 3) + 0.5))


def palisade(L, sh, cx, by, left, right):
    x0 = cx - C / 2 + (0 if left else 10)
    x1 = cx + C / 2 - (0 if right else 10)
    sh.column((x0 + x1) / 2, by, (x1 - x0) / 2, 50, 190, ry=8)
    xs = np.arange(x0 + 6, x1 - 4, 11.5)
    for i, x in enumerate(xs):
        hgt = 52 + (i * 7 % 5)
        cylinder(L, x, by, 6, hgt, bark(rgb(118, 82, 52)), e=0.4)
        cone(L, x, by - hgt, 6, 11, lambda a, t, X, Y: (np.broadcast_to(rgb(196, 160, 110), X.shape + (3,)) *
                                                         (1 + 0.1 * grain(X, Y))[..., None], np.ones_like(X)), e=0.4)
    for yy in (by - 16, by - 38):
        box_front(L, x0, x1, yy, 5, lambda a, b, X, Y: planks(rgb(96, 64, 40), 50, False)(None, None, X, Y))


def castle(L, sh, bx, by, on_walls=None):
    blocks = stone_blocks(STONE, 11, 20, 5)
    sh.column(bx, by - 30, 120, 150, 200, ry=40)
    # the keep, behind
    box_front(L, bx - 52, bx + 52, by - 40, 150, blocks)
    box_top(L, bx - 52, bx + 52, by - 190 - 20, by - 190 + 2, flat(STONE * 0.9))
    for x in range(int(bx - 52), int(bx + 52), 18):
        box_front(L, x, x + 10, by - 188, 14, blocks)
    for wx in (bx - 26, bx + 26):
        reg = L.region(wx - 7, by - 160, wx + 7, by - 130)
        sl, X, Y = reg
        win = (np.abs(X - wx) <= 6) & ((Y >= by - 150) | ((X - wx) ** 2 + (Y - (by - 150)) ** 2 <= 36))
        L.paint(sl, win, np.broadcast_to(rgb(255, 196, 100) * 1.2, X.shape + (3,)).copy())
        GLOWS.append((wx, by - 145, 22, (255, 170, 80), 0.5))
    # red banner on the keep
    reg = L.region(bx - 14, by - 182, bx + 14, by - 100)
    sl, X, Y = reg
    t = (Y - (by - 182)) / 80
    ban = (np.abs(X - bx) <= 13) & (t >= 0) & (t <= 1 - 0.25 * (1 - np.abs(X - bx) / 13))
    alb = np.broadcast_to(rgb(150, 30, 36), X.shape + (3,)) * (0.8 + 0.3 * np.cos((X - bx) / 5))[..., None]
    emb = ((X - bx) ** 2 + (Y - (by - 150)) ** 2 < 49)
    alb = np.where(emb[..., None], rgb(230, 186, 70), alb)
    L.paint(sl, ban, shade(np.broadcast_to(np.array([0, -1, 0.2], np.float32) / 1.02, X.shape + (3,)), alb, 1.0))
    # curtain wall with the gate
    box_top(L, bx - 100, bx + 100, by - 100 - 18, by - 100, flat(STONE * 0.85))
    box_front(L, bx - 100, bx + 100, by + 10, 110, blocks)
    if on_walls:
        on_walls(L)
    for x in range(int(bx - 100), int(bx + 100), 18):
        box_front(L, x, x + 10, by - 100, 14, blocks)
    reg = L.region(bx - 24, by - 46, bx + 24, by + 10)
    sl, X, Y = reg
    hh = by + 10 - Y
    arch = (np.abs(X - bx) <= 22) & ((hh <= 34) | ((X - bx) ** 2 + (hh - 34) ** 2 <= 22 * 22))
    inside = (np.abs(X - bx) <= 18) & ((hh <= 34) | ((X - bx) ** 2 + (hh - 34) ** 2 <= 18 * 18))
    col = np.broadcast_to(rgb(24, 18, 20), X.shape + (3,)).copy()
    bars = inside & (((X - bx) % 6 < 1.6) | ((hh % 8) < 1.4)) & (hh > 12)
    col[bars] = rgb(86, 84, 92)
    L.paint(sl, arch & ~inside, shade(np.broadcast_to(np.array([0, -1, 0.0], np.float32), X.shape + (3,)),
                                     np.broadcast_to(STONE * 1.15, X.shape + (3,)).copy(), 1.0))
    L.paint(sl, inside, col)
    GLOWS.append((bx - 30, by - 30, 24, (255, 150, 60), 0.5))
    GLOWS.append((bx + 30, by - 30, 24, (255, 150, 60), 0.5))
    for tx in (bx - 30, bx + 30):
        ellipsoid(L, tx, by - 32, 2.6, 4, rgb(255, 200, 90) * 1.6, rough=0, ao_bottom=0)
    # two round towers with tiled roofs
    for tx in (bx - 100, bx + 100):
        cylinder(L, tx, by + 14, 34, 150, stone_blocks(STONE, 11, 18, int(tx)))
        cylinder(L, tx, by + 14 - 150 + 6, 40, 8, flat(rgb(90, 86, 82)), ground_ao=False)

        def tiles(a, t, X, Y):
            row = np.floor(t * 14)
            off = (row % 2) * 0.5
            col = np.floor(a * 7 + off)
            alb = np.broadcast_to(rgb(*LOOK['roof']), X.shape + (3,)) * (0.82 + 0.3 * hash01(row, col))[..., None]
            ft = t * 14 - row
            ao = 0.75 + 0.35 * ft
            return alb * (1 + 0.08 * grain(X, Y))[..., None], ao
        cone(L, tx, by + 14 - 150, 42, 78, tiles)
        ty = by + 14 - 150 - 78
        reg = L.region(tx - 1, ty - 30, tx + 26, ty + 2)
        sl, X, Y = reg
        L.paint(sl, (np.abs(X - tx) < 1.4) & (Y >= ty - 30), np.broadcast_to(rgb(70, 50, 34), X.shape + (3,)).copy())
        s = (X - tx) / 24
        wave = np.sin(s * 5 + tx) * 2 * s
        cloth = (s > 0) & (s <= 1) & (Y >= ty - 29 + wave) & (Y <= ty - 18 + wave)
        L.paint(sl, cloth, np.broadcast_to(rgb(176, 36, 40), X.shape + (3,)) *
                (0.8 + 0.3 * np.cos(s * 5 + tx))[..., None])


def cave(L, sh, cx, by):
    rng = random.Random(2)
    sh.blob(cx, by, 70, 30, 40, 170)
    parts = [(cx + rng.uniform(-50, 50), by - rng.uniform(8, 40), rng.uniform(22, 36)) for i in range(9)]
    parts.sort(key=lambda p: p[1])
    for x, y, r0 in parts:
        ellipsoid(L, x, y, r0, r0 * 0.8, rgb(*LOOK['rock']) * 0.8, rough=0.3, ao_bottom=0.5,
                  texfn=lambda X, Y, u, v, alb: alb * (1 + 0.4 * tex(X, Y, 0.6))[..., None],
                  keep=lambda X, Y, u, v: u * u + v * v < 1 - 0.2 * (tex(X, Y, 3) + 0.5))
    reg = L.region(cx - 30, by - 48, cx + 30, by + 4)
    sl, X, Y = reg
    u, v = (X - cx) / 26, (Y - (by - 8)) / 36
    mouth = (u * u + v * v <= 1) & (Y <= by + 2)
    depth = np.clip(1 - (u * u + v * v), 0, 1)
    col = rgb(40, 30, 30)[None, None] * (1 - depth[..., None] * 0.9)
    L.paint(sl, mouth, col)
    for ex in (cx - 6, cx + 6):
        ellipsoid(L, ex, by - 14, 2.4, 1.6, rgb(255, 210, 60) * 1.5, rough=0, ao_bottom=0)
    GLOWS.append((cx, by - 14, 16, (255, 200, 60), 0.35))
    for tx in (cx - 36, cx + 36):
        reg = L.region(tx - 2, by - 26, tx + 2, by + 4)
        sl, X, Y = reg
        L.paint(sl, np.abs(X - tx) < 1.6, np.broadcast_to(rgb(70, 46, 30), X.shape + (3,)).copy())
        ellipsoid(L, tx, by - 30, 3.2, 5, rgb(255, 196, 80) * 1.6, rough=0, ao_bottom=0)
        GLOWS.append((tx, by - 30, 16, (255, 140, 50), 0.3))


def banner(L, cx, by, kind):
    top, bot = by - 112, by - 70
    col = {"wizard": rgb(34, 50, 120), "archer": rgb(40, 86, 48), "royal": rgb(140, 24, 30)}[kind]
    tube(L, cx - 13, top, cx + 13, top, 1.3, 1.3, rgb(90, 64, 40))
    sl, X, Y = L.region(cx - 12, top, cx + 12, bot + 8)
    dx = X - cx
    tail = bot + 8 - np.abs(dx) * 0.0 - 8 * (np.abs(dx) < 4) * (1 - np.abs(dx) / 4)
    m = (np.abs(dx) <= 11) & (Y >= top + 1) & (Y <= tail)
    fold = 0.82 + 0.25 * np.cos(dx * 0.7)
    alb = np.broadcast_to(col, X.shape + (3,)) * fold[..., None] * (1 + 0.08 * tex(X, Y, 0.3))[..., None]
    ey = Y - (top + 20)
    if kind == "wizard":
        ang = np.arctan2(ey, dx)
        rr = np.sqrt(dx * dx + ey * ey)
        emblem = rr < 3 + 3.5 * np.abs(np.cos(ang * 2.5))
        ecol = rgb(220, 226, 236)
    elif kind == "royal":
        crown = (np.abs(ey) < 3) & (np.abs(dx) < 6)
        points = (ey < -3) & (ey > -8) & (np.abs(((dx + 6) % 4) - 2) < (ey + 8) * 0.25)
        emblem = crown | points
        ecol = rgb(236, 196, 80)
    else:
        shaft = (np.abs(dx) < 1.0) & (np.abs(ey) < 9)
        head = (np.abs(np.abs(dx) - (ey + 9) * 0.6) < 1.2) & (ey < -3) & (ey > -9)
        emblem = shaft | head
        ecol = rgb(230, 190, 80)
    alb = np.where(emblem[..., None], ecol * fold[..., None], alb)
    edge = (np.abs(dx) > 9.6) | (Y > tail - 1.5)
    alb = np.where(edge[..., None], rgb(214, 176, 80) * fold[..., None], alb)
    n = np.broadcast_to(np.array([0, -1, 0.15], np.float32), X.shape + (3,))
    L.paint(sl, m, shade(n, alb, 1.0))
