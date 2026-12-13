# Drawing tools for the realistic "siege" theme: every shape is drawn pixel by pixel with
# numpy, with a surface direction (normal) per pixel, and lit by a low sun plus the sky.
# Only used to build the pictures once (graphics/siege/build.py); the game itself just
# pastes the finished pictures.
#   Layer: a picture with colour and coverage (alpha)
#   ellipsoid, cylinder, cone, disc, box_front, box_top, tube: shaded 3D shapes, seen from the
#       front and a bit above
#   stone_blocks, planks, bark, flat: materials (colour and small shadows per pixel)

import math

import numpy as np
from PIL import Image

E = 0.5                   # how flat round tops look (an ellipse half as tall as wide)
TILT = math.radians(40)   # how far we look down at the board
SA, CA = math.sin(TILT), math.cos(TILT)
SUN = np.array([-0.55, -0.42, 0.72])
SUN /= np.linalg.norm(SUN)
SUN_COL = np.array([1.22, 1.02, 0.78], np.float32)
SKY_COL = np.array([0.44, 0.54, 0.74], np.float32)
K = 4                     # figures are drawn 4 times finer, then shrunk


def set_light(sun, sky):
    # the colour of the sunlight and of the sky light (day or sunset)
    SUN_COL[:] = sun
    SKY_COL[:] = sky


def value_noise(h, w, cell, seed, octaves=4, persist=0.5):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for _ in range(octaves):
        gh, gw = int(h / cell) + 3, int(w / cell) + 3
        g = rng.random((gh, gw)).astype(np.float32)
        img = Image.fromarray(g, "F").resize((int(gw * cell), int(gh * cell)), Image.BICUBIC)
        out += np.asarray(img)[:h, :w] * amp
        tot += amp
        amp *= persist
        cell = max(1.0, cell / 2)
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


GRAIN = np.random.default_rng(1).random((1024, 1024)).astype(np.float32) - 0.5
TEX = value_noise(1024, 1024, 5, 7, 3) - 0.5


def grain(X, Y):
    return GRAIN[Y.astype(int) % 1024, X.astype(int) % 1024]


def tex(X, Y, scale=1.0):
    return TEX[(Y / scale).astype(int) % 1024, (X / scale).astype(int) % 1024]


def hash01(a, b):
    v = np.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - np.floor(v)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def rgb(*c):
    return np.array(c, np.float32) / 255


def shade(n, alb, ao=1.0, spec=0.0, shin=24):
    d = np.clip(n @ SUN, 0, None)[..., None]
    sky = (0.55 + 0.45 * n[..., 2])[..., None]
    col = alb * (SUN_COL * d * 0.95 + SKY_COL * sky * 0.50)
    col = col * (ao[..., None] if np.ndim(ao) else ao)
    if spec:
        h = SUN + np.array([0, -CA, SA]); h /= np.linalg.norm(h)
        col = col + (np.clip(n @ h, 0, None) ** shin * spec)[..., None] * SUN_COL
    return col


class Layer:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)

    def region(self, x0, y0, x1, y1):
        x0, y0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        x1, y1 = min(self.w, int(math.ceil(x1)) + 1), min(self.h, int(math.ceil(y1)) + 1)
        x1, y1 = max(x0, x1), max(y0, y1)   # an empty region when it is off the picture
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        return (slice(y0, y1), slice(x0, x1)), X, Y

    def paint(self, sl, m, col):
        view = self.rgb[sl]
        view[m] = col[m]
        self.a[sl][m] = 1.0


def ellipsoid(L, cx, cy, rx, ry, color, rough=0.08, spec=0.0, keep=None, ao_bottom=0.3, texfn=None, bright=1.0):
    r = L.region(cx - rx, cy - ry, cx + rx, cy + ry)
    if r is None:
        return
    sl, X, Y = r
    u, v = (X - cx) / rx, (Y - cy) / ry
    m = u * u + v * v <= 1
    if keep is not None:
        m &= keep(X, Y, u, v)
    w = np.sqrt(np.clip(1 - u * u - v * v, 0, 1))
    n = np.stack([u, -v * SA - w * CA, -v * CA + w * SA], -1)
    alb = np.broadcast_to(np.asarray(color, np.float32), X.shape + (3,)).copy()
    if texfn is not None:
        alb = texfn(X, Y, u, v, alb)
    alb *= (1 + rough * grain(X, Y))[..., None] * bright
    ao = 1 - ao_bottom * np.clip(v, 0, 1) ** 2
    L.paint(sl, m, shade(n, alb, ao, spec))


def cylinder(L, cx, ybot, r, h, colfn, e=E, ground_ao=True, spec=0.0):
    ey = r * e
    reg = L.region(cx - r, ybot - h - ey, cx + r, ybot + ey)
    if reg is None:
        return
    sl, X, Y = reg
    u = (X - cx) / r
    su = np.sqrt(np.clip(1 - u * u, 0, 1))
    front = ybot + ey * su
    m = (np.abs(u) <= 1) & (Y <= front) & (Y >= ybot - h + ey * su)
    hh = front - Y
    arc = np.arcsin(np.clip(u, -1, 1)) * r
    n = np.stack([u, -su, np.zeros_like(u)], -1)
    alb, ao = colfn(arc, hh, u, X, Y)
    if ground_ao:
        ao = ao * (1 - 0.4 * np.exp(-hh / 10))
    L.paint(sl, m, shade(n, alb, ao, spec))


def disc(L, cx, cy, rx, ry, colfn, normal=(0, 0, 1), keep=None):
    reg = L.region(cx - rx, cy - ry, cx + rx, cy + ry)
    if reg is None:
        return
    sl, X, Y = reg
    u, v = (X - cx) / rx, (Y - cy) / ry
    m = u * u + v * v <= 1
    if keep is not None:
        m &= keep(X, Y)
    n = np.broadcast_to(np.array(normal, np.float32) / np.linalg.norm(normal), X.shape + (3,))
    alb, ao = colfn(X, Y, u, v)
    L.paint(sl, m, shade(n, alb, ao))


def cone(L, cx, ybase, r, h, colfn, e=E):
    ey = r * e
    reg = L.region(cx - r, ybase - h, cx + r, ybase + ey)
    if reg is None:
        return
    sl, X, Y = reg
    t = (Y - (ybase - h)) / h                       # 0 at the tip, 1 at the base
    half = r * np.clip(t, 1e-3, None)
    u = (X - cx) / half
    inside_tri = (t >= 0) & (t <= 1) & (np.abs(u) <= 1)
    ub = (X - cx) / r
    lower = (Y > ybase) & (ub * ub + ((Y - ybase) / ey) ** 2 <= 1)
    m = inside_tri | lower
    u = np.where(lower, ub, u)
    t = np.where(lower, 1 + (Y - ybase) / h, t)
    su = np.sqrt(np.clip(1 - u * u, 0, 1))
    beta = math.atan2(r, h)
    n = np.stack([u * math.cos(beta), -su * math.cos(beta), np.full_like(u, math.sin(beta))], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    alb, ao = colfn(np.arcsin(np.clip(u, -1, 1)), t, X, Y)
    L.paint(sl, m, shade(n, alb, ao))


def box_front(L, x0, x1, ybot, h, colfn):
    reg = L.region(x0, ybot - h, x1, ybot)
    if reg is None:
        return
    sl, X, Y = reg
    m = (X >= x0) & (X <= x1)
    n = np.broadcast_to(np.array([0, -1, 0.0], np.float32), X.shape + (3,))
    alb, ao = colfn(X - x0, ybot - Y, X, Y)
    ao = ao * (1 - 0.4 * np.exp(-(ybot - Y) / 10))
    L.paint(sl, m, shade(n, alb, ao))


def box_top(L, x0, x1, y0, y1, colfn):
    reg = L.region(x0, y0, x1, y1)
    if reg is None:
        return
    sl, X, Y = reg
    m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    n = np.broadcast_to(np.array([0, 0, 1.0], np.float32), X.shape + (3,))
    alb, ao = colfn(X, Y)
    L.paint(sl, m, shade(n, alb, ao))


def stone_blocks(base, row_h=11, brick_w=20, seed=0, mortar=rgb(70, 66, 62)):
    base = np.asarray(base, np.float32)

    def fn(s, hh, *rest):
        row = np.floor(hh / row_h)
        off = (row % 2) * brick_w * 0.5 + seed * 7.3
        q = (s + off + 4000) / brick_w
        col = np.floor(q)
        fx, fy = q - col, hh / row_h - row
        rnd = hash01(row + seed, col)
        alb = base * (0.80 + 0.32 * rnd)[..., None]
        warm = hash01(col, row * 3.1 + seed)
        alb = alb * (1 + 0.08 * (warm - 0.5))[..., None] * np.array([1.0, 0.98, 0.94]) ** ((warm - 0.5) * 4)[..., None]
        X, Y = rest[-2], rest[-1]
        alb *= (1 + 0.22 * tex(X, Y, 0.6) + 0.10 * grain(X, Y))[..., None]
        mor = (fy < 1.6 / row_h) | (fx < 1.6 / brick_w)
        alb[mor] = mortar
        ao = 1 + 0.14 * smooth(0.65, 1.0, fy) - 0.22 * smooth(0.35, 0.08, fy)
        ao = np.where(mor, 0.7, ao)
        streak = smooth(0.0, 0.3, tex(X * 3.0, Y * 0.12, 1)) * 0.22          # rain streaks
        alb = alb * (1 - streak[..., None])
        moss = smooth(0.05, 0.3, tex(X, Y, 1.3) + 0.3) * smooth(34, 0, hh) * 0.85   # moss near the ground
        green = rgb(74, 100, 50) * (0.8 + 0.5 * tex(X, Y, 0.3))[..., None]
        alb = alb * (1 - moss[..., None]) + green * moss[..., None]
        return alb, ao
    return fn


def planks(base, w=9, vertical=True):
    base = np.asarray(base, np.float32)

    def fn(a, b, X, Y):
        k = (X if vertical else Y) / w
        i = np.floor(k)
        f = k - i
        alb = base * (0.78 + 0.35 * hash01(i, 3.0))[..., None]
        alb *= (1 + 0.25 * tex(X * (0.3 if vertical else 3), Y * (3 if vertical else 0.3), 1)
                + 0.08 * grain(X, Y))[..., None]
        ao = np.where(f < 0.12, 0.55, 1.0)
        return alb, ao
    return fn


def bark(base):
    base = np.asarray(base, np.float32)

    def fn(s, hh, u, X, Y):
        alb = base * (1 + 0.5 * tex(X * 4, Y * 0.4, 1) + 0.15 * grain(X, Y))[..., None]
        return alb, np.ones_like(s)
    return fn


def flat(color):
    color = np.asarray(color, np.float32)

    def fn(*args):
        X = args[-2]
        Y = args[-1]
        return np.broadcast_to(color, X.shape + (3,)) * (1 + 0.08 * grain(X, Y))[..., None], np.ones_like(X)
    return fn


def emissive(L, cx, cy, rx, ry, col, keep=None):
    reg = L.region(cx - rx, cy - ry, cx + rx, cy + ry)
    sl, X, Y = reg
    u, v = (X - cx) / rx, (Y - cy) / ry
    m = u * u + v * v <= 1
    if keep is not None:
        m &= keep(X, Y, u, v)
    core = np.clip(1.4 - (u * u + v * v), 0, 1)[..., None]
    c = np.array(col, np.float32) / 255
    L.paint(sl, m, np.broadcast_to(c * (0.7 + 0.6 * core) + core * 0.35, X.shape + (3,)).copy())


def tube(L, x0, y0, x1, y1, r0, r1, color, spec=0.0, rough=0.1, texfn=None):
    ln = math.hypot(x1 - x0, y1 - y0)
    n = int(ln / max(0.12, min(r0, r1) * 0.18)) + 2     # close together, so the tube is smooth
    for i in range(n):
        t = i / (n - 1)
        r = r0 + (r1 - r0) * t
        ellipsoid(L, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, r, color, rough=rough, spec=spec, ao_bottom=0.1,
                  texfn=texfn)


class HiLayer(Layer):
    # the same drawing code, sampled K times finer
    def __init__(self, w, h, k=K):
        self.k = k
        Layer.__init__(self, int(w * k), int(h * k))

    def region(self, x0, y0, x1, y1):
        k = self.k
        px0, py0 = max(0, int(math.floor(x0 * k))), max(0, int(math.floor(y0 * k)))
        px1, py1 = min(self.w, int(math.ceil(x1 * k)) + 1), min(self.h, int(math.ceil(y1 * k)) + 1)
        px1, py1 = max(px0, px1), max(py0, py1)
        Y, X = np.mgrid[py0:py1, px0:px1].astype(np.float32)
        return (slice(py0, py1), slice(px0, px1)), (X + 0.5) / k, (Y + 0.5) / k


def bigger(layer, f=1.3):
    h, w = layer.a.shape
    size = (int(w * f), int(h * f))
    rgb_ = Image.fromarray((np.clip(layer.rgb, 0, 1) * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    a = Image.fromarray((layer.a * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    out = Layer(*size)
    out.rgb = np.asarray(rgb_, np.float32) / 255
    out.a = np.asarray(a, np.float32) / 255
    return out


def rim_light(layer, strength=0.35):
    # a thin bright edge on the side that faces the light, so figures stand out
    a = layer.a
    k = getattr(layer, "k", 1)
    lit_edge = (a > 0.5) & (np.roll(np.roll(a, k, 0), k, 1) < 0.5)
    lit_edge2 = (a > 0.5) & (np.roll(np.roll(a, 2 * k, 0), 2 * k, 1) < 0.5) & ~lit_edge
    layer.rgb[lit_edge] = layer.rgb[lit_edge] * (1 + strength) + np.array([0.10, 0.08, 0.04])
    layer.rgb[lit_edge2] = layer.rgb[lit_edge2] * (1 + strength * 0.5)
    return layer


def blit_layer(dst, src, x, y):
    # lays one picture over another at (x, y); the coverage adds up as well
    h, w = src.a.shape
    x0, y0 = int(x), int(y)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(dst.w, int(x) + w), min(dst.h, int(y) + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = src.a[sy0:sy0 + y1 - y0, sx0:sx0 + x1 - x0]
    part = src.rgb[sy0:sy0 + y1 - y0, sx0:sx0 + x1 - x0]
    dst.rgb[y0:y1, x0:x1] = dst.rgb[y0:y1, x0:x1] * (1 - a[..., None]) + part * a[..., None]
    dst.a[y0:y1, x0:x1] = dst.a[y0:y1, x0:x1] + a * (1 - dst.a[y0:y1, x0:x1])
