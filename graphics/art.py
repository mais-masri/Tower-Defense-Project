# Drawing helpers for the smooth themes (graphics/fantasy.py, graphics/museum.py):
# soft blur, gradients, shaded shapes and noise textures. Everything is drawn at a
# higher resolution and scaled down, so the edges are smooth.

import math

import numpy as np
import pygame


def blur(surface, amount=8, passes=2):
    # a soft blur: shrink the picture and grow it back, a few times
    w, h = surface.get_size()
    small = (max(1, w // amount), max(1, h // amount))
    out = surface
    for i in range(passes):
        out = pygame.transform.smoothscale(pygame.transform.smoothscale(out, small), (w, h))
    return out


def add_glow(target, light_layer, amount=10, strength=2):
    # bloom: blur the bright parts and add them on top, so they shine
    glow = blur(light_layer, amount)
    for i in range(strength):
        target.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    target.blit(light_layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def vertical_gradient(size, top, bottom):
    w, h = size
    surface = pygame.Surface(size)
    for y in range(h):
        pygame.draw.line(surface, mix(top, bottom, y / max(1, h - 1)), (0, y), (w, y))
    return surface


def shaded_circle(surface, center, radius, color, light=(-0.45, -0.55), shine=0.45, dark=0.45, steps=24):
    # a ball lit from the top left: dark edge, bright spot
    cx, cy = center
    for i in range(steps, 0, -1):
        t = i / steps
        r = radius * t
        offset = (1 - t) * radius
        shade = mix(color, (255, 255, 255), shine * (1 - t) ** 2) if t < 1 else color
        shade = mix(shade, (0, 0, 0), dark * t ** 3)
        pygame.draw.circle(surface, shade, (cx + light[0] * offset, cy + light[1] * offset), r)


def soft_shadow(surface, rect, offset=(6, 8), alpha=110, amount=6):
    # a blurred dark ellipse under an object
    pad = 24
    layer = pygame.Surface((rect.width + 2 * pad, rect.height + 2 * pad), pygame.SRCALPHA)
    pygame.draw.ellipse(layer, (0, 0, 0, alpha), (pad, pad, rect.width, rect.height))
    layer = blur(layer, amount, passes=1)
    surface.blit(layer, (rect.x - pad + offset[0], rect.y - pad + offset[1]))


def value_noise(height, width, scale, seed, octaves=4):
    # smooth random values in 0..1 (several layers of interpolated random grids)
    rng = np.random.default_rng(seed)
    total = np.zeros((height, width))
    amplitude = 1.0
    norm = 0.0
    for o in range(octaves):
        cells = max(2, int(scale * 2 ** o))
        grid = rng.random((cells + 1, cells + 1))
        ys = np.linspace(0, cells, height, endpoint=False)
        xs = np.linspace(0, cells, width, endpoint=False)
        y0 = ys.astype(int)
        x0 = xs.astype(int)
        ty = (ys - y0)[:, None]
        tx = (xs - x0)[None, :]
        ty = ty * ty * (3 - 2 * ty)
        tx = tx * tx * (3 - 2 * tx)
        a = grid[y0][:, x0]
        b = grid[y0][:, x0 + 1]
        c = grid[y0 + 1][:, x0]
        d = grid[y0 + 1][:, x0 + 1]
        total += amplitude * ((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty)
        norm += amplitude
        amplitude *= 0.5
    return total / norm


def texture(height, width, dark, light, scale, seed, octaves=4, contrast=1.0):
    # a surface coloured between two colours by noise
    n = value_noise(height, width, scale, seed, octaves)
    n = np.clip((n - 0.5) * contrast + 0.5, 0, 1)[..., None]
    rgb = np.array(dark) * (1 - n) + np.array(light) * n
    return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)).astype(np.uint8))


def polygon(center, radius, sides, turn=0.0, squash=1.0):
    points = []
    for i in range(sides):
        angle = turn + 2 * math.pi * i / sides
        points.append((center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle) * squash))
    return points


def vignette(size, strength=150):
    # darker corners, drawn once and reused
    w, h = size
    ys = np.linspace(-1, 1, h)[:, None]
    xs = np.linspace(-1, 1, w)[None, :]
    d = np.clip(np.sqrt(xs ** 2 + ys ** 2) / 1.42, 0, 1) ** 2.2
    alpha = (d * strength).astype(np.uint8)
    layer = pygame.Surface(size, pygame.SRCALPHA)
    pixels = pygame.surfarray.pixels_alpha(layer)
    pixels[:] = alpha.T
    del pixels
    return layer


class Effects:
    # Notices enemies that are gone since the last frame (killed, or reached the base)
    # and keeps short effects alive for a few frames: [kind, x, y, age, enemy kind].
    def __init__(self, life=16):
        self.life = life
        self.last = {}
        self.items = []

    def update(self, enemies, positions):
        if enemies is None:  # build phase: nothing moves
            self.last = {}
            self.items = []
            return
        now = {}
        for enemy, pos in zip(enemies, positions):
            now[id(enemy)] = (enemy, pos)
        for key, (enemy, pos) in self.last.items():
            if key not in now:
                kind = "killed" if enemy.hp <= 0 else "escaped"
                self.items.append([kind, pos[0], pos[1], 0, enemy.kind])
        self.last = now
        for item in self.items:
            item[3] += 1
        self.items = [item for item in self.items if item[3] < self.life]
