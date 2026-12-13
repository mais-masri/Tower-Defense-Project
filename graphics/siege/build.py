# Builds the pictures of the "siege" theme once and keeps them in graphics/siege/cache/.
# Drawing them takes about a minute (numpy, pixel by pixel), so the game only pastes the
# finished pictures (graphics/siege/theme.py).
#
# Every picture is drawn at 128 pixels per tile, then shrunk to the game's 64, so edges
# are smooth. With each picture we keep:
#   - its shadow on the ground (a picture to multiply the ground with)
#   - where it is relative to its feet (the anchor), and the lights it gives off
#   - for towers: where the spell or arrow leaves from
#
# Two lights: "day" (a clear spring noon: white light, short shadows, fresh green grass)
# and "sunset" (low orange sun, long shadows).

import json
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from graphics.siege import figures, scenery, shapes
from graphics.siege.figures import F
from graphics.siege.scenery import C, GLOWS, Shadows
from graphics.siege.shapes import Layer, blit_layer, rgb, smooth, value_noise

VERSION = 3               # change it to rebuild the pictures after editing the drawings
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TOWER_H = 228             # the height of a tower with its figure, for its shadow

LIGHTS = {
    "day": dict(sun=(1.12, 1.10, 1.04), sky=(0.56, 0.64, 0.80), shadow=(0.32, -0.20), tint=(1.0, 1.0, 1.0),
                grass=((80, 144, 52), (120, 162, 62), (52, 110, 42)), flowers=4000,
                dirt=((150, 122, 88), (178, 152, 112))),
    "sunset": dict(sun=(1.40, 0.92, 0.60), sky=(0.36, 0.40, 0.64), shadow=(1.25, -0.30), tint=(1.15, 0.90, 0.77),
                   grass=((70, 112, 44), (138, 138, 70), (40, 78, 36)), flowers=11000,
                   dirt=((128, 98, 66), (160, 128, 88))),
}


def finish(rgb_, light):
    # the colour grade: a soft film curve; at noon a little more colour, at sunset warm highlights
    lum = rgb_.mean(axis=-1, keepdims=True)
    if light == "day":
        out = lum + (rgb_ - lum) * 1.12
    else:
        out = rgb_ + (np.array([0.05, 0.02, -0.04]) * smooth(0.4, 0.9, lum)
                      + np.array([-0.02, 0.0, 0.03]) * smooth(0.4, 0.1, lum))
    if light == "sunset":
        out = out * 0.82 + lum * 0.18 + np.clip(lum - 0.55, 0, 1) * np.array([0.22, 0.11, 0.0])
    out = out / (1 + out * 0.18) * 1.14
    return np.clip(out, 0, 1)


# ---------------- one picture: draw big, shrink, keep the shadow ----------------

def render(draw, w, h, ax, ay, light):
    # draw(L, sh, ax, ay) draws something standing at (ax, ay); returns the finished picture
    L = Layer(w, h)
    sh = Shadows(w, h)
    GLOWS.clear()
    draw(L, sh, ax, ay)
    out = {"glows": [(float(x - ax) / 2, float(y - ay) / 2, float(r) / 2, [int(c) for c in col], float(st))
                      for x, y, r, col, st in GLOWS]}

    # the picture: crop to what was drawn (even numbers, so it halves cleanly), shrink, grade
    ys, xs = np.nonzero(L.a > 0.004)
    if len(ys):
        x0, y0 = xs.min() // 2 * 2, ys.min() // 2 * 2
        x1, y1 = (xs.max() + 2) // 2 * 2, (ys.max() + 2) // 2 * 2
        size = ((x1 - x0) // 2, (y1 - y0) // 2)
        premult = Image.fromarray((np.clip(L.rgb[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8))
        premult = premult.resize(size, Image.LANCZOS)
        alpha = Image.fromarray((np.clip(L.a[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
        a = np.asarray(alpha, np.float32)[..., None] / 255
        col = finish(np.asarray(premult, np.float32) / 255 / np.maximum(a, 1e-3), light)
        rgba = np.concatenate([col * 255, a * 255], -1).clip(0, 255).astype(np.uint8)
        out["image"] = Image.fromarray(rgba, "RGBA")
        out["offset"] = (int(x0 - ax) // 2, int(y0 - ay) // 2)

    # the shadow: how much darker (and bluer) the ground gets
    s = np.asarray(sh.img.filter(ImageFilter.GaussianBlur(4)), np.float32)[..., None] / 255
    ct = np.asarray(sh.contact.filter(ImageFilter.GaussianBlur(9)), np.float32)[..., None] / 255
    cool = np.array([0.42, 0.50, 0.66], np.float32)
    mult = (1 - s * 0.72 + s * 0.72 * cool * 0.7) * (1 - 0.35 * ct)
    ys, xs = np.nonzero(mult.min(axis=-1) < 0.995)
    if len(ys):
        x0, y0 = xs.min() // 2 * 2, ys.min() // 2 * 2
        x1, y1 = (xs.max() + 2) // 2 * 2, (ys.max() + 2) // 2 * 2
        size = ((x1 - x0) // 2, (y1 - y0) // 2)
        img = Image.fromarray((mult[y0:y1, x0:x1] * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
        out["shadow"] = img
        out["shadow_offset"] = (int(x0 - ax) // 2, int(y0 - ay) // 2)
    return out


# ---------------- what is drawn ----------------

def wizard_on(white):
    def figure(L, cx, ytop, face_left):
        spr, (tx, ty) = figures.wizard_sprite(face_left, white)
        x0, y0 = cx - 32 * F, ytop + 4 - 84 * F
        blit_layer(L, spr, x0, y0)
        figure.tip = (x0 + tx * F, y0 + ty * F)
    return figure


def archer_on(L, cx, ytop, face_left):
    blit_layer(L, figures.archer_sprite(face_left), cx - 32 * F, ytop + 4 - 84 * F)


def tower_drawing(kind, face_left, variant):
    info = {}

    def draw(L, sh, cx, by):
        sh.column(cx, by, 38, TOWER_H)
        fig = wizard_on(variant == 1) if kind == "wizard" else archer_on
        scenery.tower(L, cx, by, variant * 5 + 1, face_left, fig)
        scenery.banner(L, cx, by, kind)
        ytop = by - 144
        if kind == "wizard":
            info["muzzle"] = (float(fig.tip[0] - cx) / 2, float(fig.tip[1] - by) / 2)
        else:
            s = -1 if face_left else 1
            info["muzzle"] = ((s * 40) / 2, (ytop + 4 - 50 * F - by) / 2)
    return draw, info


def deco_drawing(seed):
    def draw(L, sh, cx, by):
        v = seed % 5
        (scenery.tree if v < 2 else scenery.pine if v == 2 else scenery.boulders)(L, sh, cx, by, seed)
    return draw


def wall_drawing(left, right):
    def draw(L, sh, cx, by):
        scenery.palisade(L, sh, cx, by, left, right)
    return draw


def castle_drawing(L, sh, bx, by):
    def guards(L):
        for gx in (bx - 46, bx - 16, bx + 18, bx + 48):
            blit_layer(L, figures.archer_sprite(gx < bx, 1.0), gx - 32, by - 104 - 84)
    scenery.castle(L, sh, bx, by, on_walls=guards)
    for tx in (bx - 100, bx + 100):
        scenery.banner(L, tx, by + 8, "royal")


def cave_drawing(L, sh, cx, by):
    scenery.cave(L, sh, cx, by)


def enemy_drawing(kind):
    make = {"runner": (figures.goblin2, 1.25), "soldier": (figures.raider2, 1.2), "tank": (figures.troll2, 1.5)}[kind]   # trolls tower over the rest
    spr = shapes.bigger(make[0](), make[1] / shapes.K)

    def draw(L, sh, cx, by):
        h, w = spr.a.shape
        blit_layer(L, spr, cx - w / 2, by + 16 - h)     # feet 16 pixels below the middle of the tile
    return draw


def runes():
    # a faint circle of blue runes on the ground around a wizard tower
    W, H = 120, 64
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    u, v = (X - W / 2) / 56, (Y - H / 2) / 28
    d = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)
    ring = (np.abs(d - 0.95) < 0.035) | (np.abs(d - 0.80) < 0.025)
    marks = (d > 0.82) & (d < 0.93) & (np.sin(ang * 24) > 0.55) & (np.sin(ang * 7 + d * 30) > -0.2)
    a = (ring | marks).astype(np.float32) * 0.55
    img = np.zeros((H, W, 4), np.uint8)
    img[..., :3] = (np.array([0.45, 0.62, 0.95]) * 255).astype(np.uint8)
    img[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(img, "RGBA").resize((W // 2, H // 2), Image.LANCZOS)


# ---------------- the ground: grass and dirt for the whole board ----------------

def ground(width, height, light):
    # grass and dirt everywhere (the road is cut out of the dirt while playing, as the path changes)
    W, H = width * C, height * C
    n1 = value_noise(H, W, 260, 1, 4)
    n2 = value_noise(H, W, 60, 2, 3)
    t = smooth(0.55, 0.85, n1)[..., None] * 0.75
    lush, dry, deep = (rgb(*c) for c in LIGHTS[light]["grass"])
    base = lush * (1 - t) + dry * t
    k = smooth(0.45, 0.15, n2)[..., None] * 0.55
    base = base * (1 - k) + deep * k
    hgt = n1 * 26 + n2 * 6
    gy, gx = np.gradient(hgt)
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lit = np.clip(n @ shapes.SUN, 0, None) / shapes.SUN[2]
    sun = np.array(LIGHTS[light]["tint"], np.float32)                  # sunset light tints everything
    grass = (base * (0.70 + 0.42 * lit[..., None])).clip(0, 1) * sun

    pil = Image.fromarray((grass.clip(0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    rng = random.Random(4)
    n_blades = int(W * H / 14 * 1.35)
    ys = np.random.default_rng(3).integers(0, H, n_blades)
    xs = np.random.default_rng(4).integers(0, W, n_blades)
    for x, y in zip(xs, ys):                                 # grass blades
        b = grass[y, x] * 255
        f = rng.uniform(0.72, 1.38)
        ln = rng.uniform(4, 11)
        ang = -math.pi / 2 + rng.uniform(-0.55, 0.55)
        d.line([(x, y), (x + math.cos(ang) * ln, y + math.sin(ang) * ln)],
               fill=tuple(int(min(255, c * f)) for c in b), width=1)
    flowers = [(238, 236, 220), (246, 214, 86), (196, 150, 228), (232, 96, 84)]
    for i in range(W * H // LIGHTS[light]["flowers"]):       # wild flowers
        x, y = rng.randrange(W), rng.randrange(H)
        col = rng.choice(flowers)
        for j in range(rng.randint(1, 4)):
            fx, fy = x + rng.randint(-9, 9), y + rng.randint(-6, 6)
            d.ellipse([fx - 1.5, fy - 1.5, fx + 1.5, fy + 1.5], fill=col)
            d.point((fx, fy), fill=(255, 236, 140))
    grass = np.asarray(pil, np.float32) / 255

    d1 = value_noise(H, W, 40, 9, 4)[..., None]
    d2 = value_noise(H, W, 8, 10, 2)[..., None]
    dirt0, dirt1 = (rgb(*c) for c in LIGHTS[light]["dirt"])
    dirt = (dirt0 * (1 - d1) + dirt1 * d1) * (0.85 + 0.3 * d2)
    dirt = (dirt * (0.70 + 0.42 * lit[..., None])).clip(0, 1) * sun
    L = Layer(W, H)                                          # pebbles, kept only where the road is
    L.rgb[:] = dirt
    for i in range(width * height * 6):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        r0 = rng.uniform(2, 5)
        g = rng.uniform(0.45, 0.75)
        shapes.ellipsoid(L, x, y, r0, r0 * 0.75, rgb(160, 150, 136) * g / 0.6, rough=0.2, ao_bottom=0.5)
    dirt = L.rgb

    half = (W // 2, H // 2)
    shrink = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize(half, Image.LANCZOS)
    return shrink(grass), shrink(dirt)


# ---------------- everything, saved to the cache ----------------

def folder(light):
    return os.path.join(CACHE, f"{light}_v{VERSION}")


def ground_files(light, width, height):
    f = folder(light)
    return os.path.join(f, f"grass_{width}x{height}.png"), os.path.join(f, f"dirt_{width}x{height}.png")


def build_ground(light, width, height):
    set_light(light)
    grass, dirt = ground(width, height, light)
    g, d = ground_files(light, width, height)
    os.makedirs(os.path.dirname(g), exist_ok=True)
    grass.save(g)
    dirt.save(d)


def set_light(light):
    shapes.set_light(LIGHTS[light]["sun"], LIGHTS[light]["sky"])
    scenery.SHADOW[:] = LIGHTS[light]["shadow"]


def build(light, say=print):
    set_light(light)
    out = folder(light)
    os.makedirs(out, exist_ok=True)
    meta = {}

    def keep(name, pic, extra=None):
        entry = {"glows": pic["glows"]}
        if "image" in pic:
            pic["image"].save(os.path.join(out, name + ".png"))
            entry["offset"] = pic["offset"]
        if "shadow" in pic:
            pic["shadow"].save(os.path.join(out, name + "_shadow.png"))
            entry["shadow_offset"] = pic["shadow_offset"]
        entry.update(extra or {})
        meta[name] = entry

    for kind in ("wizard", "archer"):
        for face_left in (False, True):
            for variant in (0, 1):
                say(f"drawing the {kind} towers")
                draw, info = tower_drawing(kind, face_left, variant)
                keep(f"tower_{kind}_{'left' if face_left else 'right'}_{variant}",
                     render(draw, 460, 360, 90, 320, light), info)
    say("drawing trees and rocks")
    for seed in range(10):
        keep(f"deco_{seed}", render(deco_drawing(seed), 340, 260, 110, 200, light))
    say("drawing palisades")
    for left in (False, True):
        for right in (False, True):
            keep(f"wall_{int(left)}{int(right)}", render(wall_drawing(left, right), 340, 220, 110, 160, light))
    say("drawing the castle")
    keep("castle", render(castle_drawing, 600, 360, 180, 300, light), {"smoke": (15, -107)})
    say("drawing the cave")
    keep("cave", render(cave_drawing, 320, 220, 160, 160, light))
    say("drawing the enemies")
    for kind in ("runner", "soldier", "tank"):
        keep("enemy_" + kind, render(enemy_drawing(kind), 300, 300, 150, 250, light))
    runes().save(os.path.join(out, "runes.png"))
    text = json.dumps(meta, indent=1)           # the list is written last: its presence means all is built
    with open(os.path.join(out, "pictures.json"), "w") as f:
        f.write(text)


def ready(light):
    return os.path.exists(os.path.join(folder(light), "pictures.json"))


if __name__ == "__main__":
    import sys
    import time
    for light in sys.argv[1:] or ["day", "sunset"]:
        start = time.time()
        build(light)
        build_ground(light, 12, 9)
        print(light, f"{time.time() - start:.0f} s")
