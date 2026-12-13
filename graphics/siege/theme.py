# The realistic "siege" theme: grey wizards and hooded archers on stone towers defend a
# castle against goblins, raiders and trolls.
#
# The pictures are drawn once by build.py (about half a minute the first time) and kept
# in graphics/siege/cache/. Each frame then:
#   1. the ground: grass with the road cut out where the path goes (redone when it changes)
#   2. the shadows of everything, multiplied onto the ground
#   3. everything that stands up, from the back row to the front row
#   4. the colour grade: cloud shadows, warm sunlight from the top left, darker corners
#      (and the orange-to-blue evening light for "sunset")
#   5. lights added on top: torches, glowing staffs, spell bolts; then arrows
#   6. the AI's plan and the side panel
# Two lights: day.py (a clear spring noon) and sunset.py (evening).

import json
import math
import os
import random

import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFilter

from graphics import art
from graphics.siege import build
from graphics.siege.shapes import SUN, rgb, smooth, value_noise
from td.coverage import tower_area
from td.enemies import wave_mix

CELL = 64                 # screen pixels per tile
TOP = 64                  # room above the board for the tall towers of the first row
PANEL = 340

NAMES = {"runner": "Goblins", "soldier": "Raiders", "tank": "Trolls"}
GOLD, TEXT, DIM = (224, 186, 98), (238, 224, 192), (176, 154, 120)
FRAME = [(30, 20, 16), (150, 112, 60), (90, 64, 36)]
STAFF = (170, 210, 255)
LEANS = (-4, -2, 0, 2, 4)  # degrees an enemy leans while it walks
BURNING = [(-48, -70), (48, -70), (-13, -73), (13, -73), (0, -30), (-50, -20), (50, -20)]  # fires on the castle
FIREWORKS = [(255, 214, 110), (130, 190, 255), (255, 120, 110), (170, 255, 150), (240, 160, 255)]


def font(size, bold=False, italic=False):
    return pygame.font.SysFont("georgia,timesnewroman,serif", size, bold=bold, italic=italic)


def heart(surface, x, y, size, color):
    # a little heart with a dark outline, centred on (x, y)
    size = max(2.0, size)
    for grow, col in ((1.3, (40, 10, 12)), (1.0, color)):
        r = size * 0.5 * grow
        pygame.draw.circle(surface, col, (int(x - size * 0.45), int(y - size * 0.25)), int(r))
        pygame.draw.circle(surface, col, (int(x + size * 0.45), int(y - size * 0.25)), int(r))
        tip = [(x - size * 0.95 * grow, y - size * 0.05), (x + size * 0.95 * grow, y - size * 0.05),
               (x, y + size * 0.95 * grow)]
        pygame.draw.polygon(surface, col, tip)
    pygame.draw.circle(surface, (255, 200, 200), (int(x - size * 0.5), int(y - size * 0.4)), max(1, int(size * 0.18)))


class Siege:
    def __init__(self, light):
        self.light = light
        self.reset()

    def reset(self):
        # everything tied to one game window (pictures, fonts); a new window starts again
        self.screen = None
        self.pics = None
        self.panel_bg = None
        self.frame = 0
        self.aim = {}                       # tower -> facing left?
        self.fx = art.Effects(life=18)
        self.board_key = None
        self.smoke = []
        self.sparks = []
        self.embers = []                    # sparks from the castle gate when an enemy gets in
        self.hearts = []                    # lost lives flying to the Lives counter: [x, y, age]
        self.lives_flash = 0
        self.glow_cache = {}
        self.fonts = {}

    # ---------- loading ----------

    def say(self, screen, text):
        # a message while the pictures are being drawn for the first time
        screen.fill((26, 20, 16))
        w, h = screen.get_size()
        title = self.font(40, bold=True).render("The Siege", True, GOLD)
        screen.blit(title, title.get_rect(center=(w // 2, h // 2 - 40)))
        line = self.font(22, italic=True).render(text, True, DIM)
        screen.blit(line, line.get_rect(center=(w // 2, h // 2 + 14)))
        pygame.display.flip()
        pygame.event.pump()

    def load(self, screen, env):
        folder = build.folder(self.light)
        if not build.ready(self.light):
            self.say(screen, "painting the pictures, only the first time (about half a minute)")
            build.build(self.light, say=lambda text: self.say(screen, text + " (first time only)"))
        rows = env.height + TOP // CELL
        grass_file, dirt_file = build.ground_files(self.light, env.width, rows)
        if not os.path.exists(grass_file):
            self.say(screen, "painting the grass (first time only)")
            build.build_ground(self.light, env.width, rows)
        with open(os.path.join(folder, "pictures.json")) as f:
            meta = json.load(f)
        pics = {}
        for name, entry in meta.items():
            pic = dict(entry)
            if "offset" in entry:
                pic["image"] = pygame.image.load(os.path.join(folder, name + ".png")).convert_alpha()
            if "shadow_offset" in entry:
                pic["shadow"] = pygame.image.load(os.path.join(folder, name + "_shadow.png")).convert()
            pics[name] = pic
        for kind in NAMES:                                   # enemies: facing both ways, and white when hit
            pic = pics["enemy_" + kind]
            img = pic["image"]
            flash = img.copy()
            flash.fill((70, 70, 80, 0), special_flags=pygame.BLEND_RGB_ADD)          # lit up by the hit
            pic["frames"] = {}
            for left in (False, True):
                for hurt, base in ((False, img), (True, flash)):
                    base = pygame.transform.flip(base, True, False) if left else base
                    for lean in LEANS:                        # leaning a little, step by step
                        pic["frames"][(left, hurt, lean)] = pygame.transform.rotozoom(base, lean, 1.0)
            w, h = img.get_size()
            shadow = pygame.Surface((w + 20, 16))
            shadow.fill((255, 255, 255))
            pygame.draw.ellipse(shadow, (150, 156, 170), (6, 2, w - 4, 12))
            pic["ground_shadow"] = art.blur(shadow, 3, 1)
        self.runes = pygame.image.load(os.path.join(folder, "runes.png")).convert_alpha()
        self.grass = np.asarray(Image.open(grass_file), np.float32) / 255
        self.dirt = np.asarray(Image.open(dirt_file), np.float32) / 255
        self.pics = pics
        self.make_grade(env.width * CELL, env.height * CELL + TOP)

    def font(self, size, bold=False, italic=False):
        key = (size, bold, italic)
        if key not in self.fonts:
            self.fonts[key] = font(size, bold, italic)
        return self.fonts[key]

    # ---------- the ground and the road ----------

    def make_board(self, env):
        # grass with the road cut out of it, shaded like a sunken dirt track
        W, H = env.width * CELL, env.height * CELL + TOP
        centers = [((c + 0.5) * CELL, (r + 0.5) * CELL + TOP) for r, c in env.path]
        mask = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(mask)
        width = int(0.64 * CELL)
        d.line(centers, fill=255, width=width, joint="curve")
        for x, y in centers:
            d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=255)
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(3.5)), np.float32) / 255
        if getattr(self, "edge_noise", None) is None or self.edge_noise.shape != (H, W):
            self.edge_noise = value_noise(H, W, 9, 5, 3) - 0.5
        road = Image.fromarray(((m + self.edge_noise * 0.45 > 0.5) * 255).astype(np.uint8))
        blur = lambda img, r: np.asarray(img.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
        soft, near, dip, middle = blur(road, 0.8), blur(road, 7), blur(road, 2), blur(road, 11)
        ruts = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(ruts)
        for a, b in zip(centers, centers[1:]):                # wheel ruts along the road
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy) or 1
            px, py = -dy / ln * 0.15 * CELL, dx / ln * 0.15 * CELL
            for side in (-1, 1):
                d.line([(a[0] + side * px, a[1] + side * py), (b[0] + side * px, b[1] + side * py)], fill=255, width=3)
        rut = blur(ruts, 1.5)[..., None]
        is_road = (np.asarray(road) > 0)[..., None]

        grass = self.grass[:H, :W]
        worn = (smooth(0.05, 0.5, near) * (1 - is_road[..., 0]))[..., None] * 0.45
        grass = grass * (1 - worn) + rgb(120, 112, 70) * self.grass[:H, :W].mean(-1, keepdims=True) * 1.9 * worn
        dirt = self.dirt[:H, :W] * (1 - 0.28 * rut)
        mid = np.clip(1 - rut * 3, 0, 1) * smooth(0.75, 0.95, middle)[..., None]
        dirt = dirt * (1 - 0.25 * mid) + rgb(104, 112, 58) * 0.25 * mid
        gy, gx = np.gradient(-9 * dip)                        # the road lies a little lower: lit and shaded banks
        n = np.stack([-gx / 2, gy / 2, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        lit = np.clip(n @ SUN, 0, None) / SUN[2]
        bank = ((0.70 + 0.42 * lit) / 1.12)[..., None]
        img = (grass * (1 - soft[..., None]) + dirt * soft[..., None]) * bank
        img = build.finish(img, self.light)
        surface = pygame.surfarray.make_surface((img * 255).astype(np.uint8).transpose(1, 0, 2))
        return surface.convert()

    def make_grade(self, W, H):
        # what the colour grade does at each pixel: multiply, then add
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sunset = self.light == "sunset"
        clouds = smooth(0.45, 0.75, value_noise(H, W, 210, 33, 3))[..., None] * (0.10 if sunset else 0.07)
        gain = 1 - clouds + clouds * np.array([0.8, 0.86, 1.0])
        vignette = 0.50 if sunset else 0.12
        gain = gain * (1 - vignette * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2)[..., None]
        add = np.zeros_like(gain)
        if not sunset:
            gain = gain * 1.06                                # a bright, clear day
        if sunset:
            sun = np.exp(-(((xx + W * 0.1) / W) ** 2 + ((yy + H * 0.1) / H) ** 2) * 2.5)[..., None]
            gain = gain * (1 + 0.10 * sun)
            add = sun * np.array([0.06, 0.04, 0.0])
            t = np.clip((xx / W) * 0.55 + (yy / H) * 0.45, 0, 1)[..., None]
            warm = np.array([1.30, 0.92, 0.58]) * (1 - t) + np.array([0.52, 0.56, 0.86]) * t
            gain = gain * warm * (1.12 - 0.32 * t)
            add = add + np.exp(-(((xx + W * 0.1) / (W * 0.45)) ** 2 + ((yy + H * 0.2) / (H * 0.6)) ** 2))[..., None] \
                * np.array([0.42, 0.20, 0.04])
        rng = np.random.default_rng(31)
        for k in range(70):                                   # pollen drifting in the light
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            add[int(y), int(x)] += np.array([0.35, 0.33, 0.26])
        # as pictures for pygame's blend modes; a multiply can only darken, so it holds half
        # the gain and the result is then doubled (gains go up to about 1.5 at sunset)
        as_surface = lambda a: pygame.surfarray.make_surface(
            (a.transpose(1, 0, 2) * 255).clip(0, 255).astype(np.uint8)).convert()
        self.half_gain = as_surface(gain / 2)
        self.add = as_surface(add)

    def grade(self, surface):
        surface.blit(self.half_gain, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        surface.blit(surface.copy(), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        surface.blit(self.add, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # ---------- lights ----------

    def glow_surface(self, radius, color, strength):
        key = (max(1, round(radius)), tuple(color), round(strength * 20))
        if key not in self.glow_cache:
            r, st = key[0], key[2] / 20
            size = r * 6
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2 + 0.5
            g = np.exp(-(xx * xx + yy * yy) / (r * r))[..., None] * np.array(color, np.float32) * st * 0.8
            surf = pygame.surfarray.make_surface(g.clip(0, 255).astype(np.uint8).transpose(1, 0, 2))
            self.glow_cache[key] = surf.convert()
        return self.glow_cache[key]

    def glow(self, surface, x, y, radius, color, strength):
        g = self.glow_surface(radius, color, strength)
        surface.blit(g, (int(x - g.get_width() / 2), int(y - g.get_height() / 2)), special_flags=pygame.BLEND_RGB_ADD)

    # ---------- placing things ----------

    @staticmethod
    def feet(cell):
        return (cell[1] + 0.5) * CELL, (cell[0] + 0.5) * CELL + TOP + 10

    def put(self, surface, name, x, y, image=None):
        pic = self.pics[name]
        ox, oy = pic["offset"]
        surface.blit(image or pic["image"], (int(x + ox), int(y + oy)))

    def put_shadow(self, surface, name, x, y):
        pic = self.pics[name]
        if "shadow" in pic:
            ox, oy = pic["shadow_offset"]
            surface.blit(pic["shadow"], (int(x + ox), int(y + oy)), special_flags=pygame.BLEND_RGB_MULT)

    def tower_name(self, cell):
        kind = "wizard" if (cell[0] + cell[1]) % 2 == 0 else "archer"
        side = "left" if self.aim.get(cell, False) else "right"
        return f"tower_{kind}_{side}_{(cell[0] * 7 + cell[1] * 3) % 2}", kind

    def castle_place(self, env):
        x, y = self.feet(env.base)
        pic = self.pics["castle"]
        left = pic["offset"][0]
        w = pic["image"].get_width()
        x = max(-left, min(x, env.width * CELL - left - w))   # keep the castle on the board
        return x, y + 2

    def cave_place(self, env):
        x, y = self.feet(env.spawn)
        return max(x, 40), y - 5

    @staticmethod
    def enemy_place(env, enemy, progress):
        a, b = env.path[enemy.step], env.path[min(enemy.step + 1, len(env.path) - 1)]
        share = (enemy.delay - enemy.wait + progress) / enemy.delay
        x = (a[1] + (b[1] - a[1]) * share + 0.5) * CELL
        y = (a[0] + (b[0] - a[0]) * share + 0.5) * CELL + TOP
        return x, y, b[1] < a[1], enemy.step + share

    # ---------- one frame ----------

    def draw_frame(self, screen, env, enemies, shots, hover, progress, thoughts, message, fps, paused):
        if screen is not self.screen:
            self.reset()
            self.screen = screen
            self.load(screen, env)
        self.frame += 1
        key = tuple(env.path)
        if key != self.board_key:
            self.ground = self.make_board(env)
            self.board_key = key
        board = self.ground.copy()

        if hover is not None:                                 # where a tower here could shoot
            layer = pygame.Surface((CELL - 6, CELL - 6), pygame.SRCALPHA)
            pygame.draw.rect(layer, (255, 220, 120, 70), layer.get_rect(), border_radius=8)
            pygame.draw.rect(layer, (255, 230, 150, 150), layer.get_rect(), 2, border_radius=8)
            for r, c in tower_area(hover, env.height, env.width):
                board.blit(layer, (c * CELL + 3, r * CELL + TOP + 3))

        targets = {}
        if shots:
            for t_cell, e_cell in shots:
                if e_cell[1] != t_cell[1]:
                    self.aim[t_cell] = e_cell[1] < t_cell[1]
                targets[t_cell] = e_cell
        hit = {e for _, e in shots} if shots else set()
        places = [] if enemies is None else [self.enemy_place(env, e, progress) for e in enemies]
        self.fx.update(enemies, [(p[0], p[1]) for p in places])
        escaped = [item for item in self.fx.items if item[0] == "escaped"]
        hit_age = min((item[3] for item in escaped), default=99)     # frames since an enemy got in

        # what stands on the board, back row first
        items = []
        for r in range(env.height):
            for c in range(env.width):
                x, y = self.feet((r, c))
                if env.rocks[r, c]:
                    items.append((y, 0, f"deco_{(r * 31 + c) % 10}", x, y, None))
                elif env.walls[r, c]:
                    left = c > 0 and env.walls[r, c - 1]
                    right = c < env.width - 1 and env.walls[r, c + 1]
                    items.append((y, 0, f"wall_{int(left)}{int(right)}", x, y, None))
        towers = []
        for cell in env.towers:
            name, kind = self.tower_name(cell)
            x, y = self.feet(cell)
            items.append((y, 1, name, x, y, None))
            towers.append((cell, name, kind, x, y))
            if kind == "wizard":
                board.blit(self.runes, (int(x - self.runes.get_width() / 2), int(y - self.runes.get_height() / 2)))
        cx, cy = self.castle_place(env)
        for item in escaped:
            if item[3] == 1:                                  # an enemy just reached the castle
                self.castle_hit(cx, cy, 2 if item[4] == "tank" else 1)
        shake = max(0.0, 1 - hit_age / 14)
        items.append((cy, 1, "castle", cx + math.sin(self.frame * 2.7) * 4 * shake,
                      cy + math.cos(self.frame * 3.3) * 1.5 * shake, None))
        sx, sy = self.cave_place(env)
        items.append((sy, 0, "cave", sx, sy, None))
        for enemy, (x, y, left, along) in zip(enemies or [], places):
            items.append((y + 8, 2, "enemy_" + enemy.kind, x, y, (enemy, left, along)))
        items.sort(key=lambda it: (it[0], it[1]))

        for _, _, name, x, y, extra in items:                # shadows first, all on the ground
            if extra is None:
                self.put_shadow(board, name, x, y)
            else:
                sh = self.pics[name]["ground_shadow"]
                board.blit(sh, (int(x - sh.get_width() / 2 + 6), int(y + 8)), special_flags=pygame.BLEND_RGB_MULT)
        for _, _, name, x, y, extra in items:
            if extra is None:
                image = None
                if name == "castle" and hit_age < 8 and self.frame % 4 < 2:
                    image = self.pics["castle"]["image"].copy()
                    image.fill((90, 30, 30, 0), special_flags=pygame.BLEND_RGB_ADD)
                self.put(board, name, x, y, image)
            else:
                self.draw_enemy(board, env, name, x, y, extra, progress, hit)
        self.draw_smoke(board, cx, cy, burning=env.done and not env.won)
        self.draw_dust(board)
        self.grade(board)

        self.lights(board, env, towers, cx, cy, sx, sy)
        if enemies is not None and shots:
            for cell, name, kind, x, y in towers:
                if cell in targets:
                    self.shoot(board, env, cell, name, kind, x, y, targets[cell], places, progress)
        self.draw_embers(board)
        self.draw_numbers(board)
        self.game_over(board, env, cx, cy)
        screen.blit(board, (0, 0))
        if thoughts is not None and enemies is None:
            self.draw_plan(screen, env, thoughts)
        self.draw_panel(screen, env, message, fps, paused)
        self.draw_hearts(screen, env)

    def draw_enemy(self, board, env, name, x, y, extra, progress, hit):
        enemy, left, along = extra
        pic = self.pics[name]
        flash = progress < 0.2 and env.path[enemy.step] in hit
        bob = abs(math.sin(along * math.pi * 2)) * 2                 # a step up and down while walking
        lean = min(LEANS, key=lambda d: abs(d - math.sin(along * math.pi) * 4))   # and from one foot to the other
        image = pic["frames"][(left, flash, lean)]
        w, h = pic["image"].get_size()
        ox, oy = pic["offset"]
        if left:
            ox = -ox - w
        middle = (int(x + ox + w / 2), int(y + oy + h / 2 - bob))
        board.blit(image, image.get_rect(center=middle))
        if enemy.hp < enemy.max_hp:                                  # a health bar once it is hurt
            share = max(0.0, enemy.hp / enemy.max_hp)
            top = int(y + oy - bob - 6)
            pygame.draw.rect(board, (20, 14, 14), (int(x - 10), top, 20, 4))
            color = (120, 200, 80) if share > 0.5 else (230, 180, 60) if share > 0.25 else (220, 60, 50)
            pygame.draw.rect(board, color, (int(x - 9), top + 1, int(18 * share), 2))

    def draw_smoke(self, board, cx, cy, burning=False):
        # smoke rising from the keep's chimney; thick black smoke when the castle burns
        sx, sy = self.pics["castle"]["smoke"]
        if self.frame % 5 == 0:
            self.smoke.append([cx + sx, cy + sy, 0, False])
        if burning and self.frame % 3 == 0:
            fx, fy = random.choice(BURNING)
            self.smoke.append([cx + fx, cy + fy - 22, 0, True])      # above the flames
        for puff in self.smoke:
            puff[0] += 0.35
            puff[1] -= 0.55
            puff[2] += 1
        self.smoke = [p for p in self.smoke if p[2] < 90]
        for x, y, age, black in self.smoke:
            fade = 1 - age / 90
            if black:
                r, color = 6 + age * 0.22, (36, 30, 28, int(190 * fade))
            else:
                r, color = 3 + age * 0.12, (214, 208, 200, int(70 * fade))
            layer = pygame.Surface((int(r * 2 + 2), int(r * 2 + 2)), pygame.SRCALPHA)
            pygame.draw.circle(layer, color, (r + 1, r + 1), r)
            board.blit(layer, (int(x - r), int(y - r)))

    def game_over(self, board, env, cx, cy):
        # after the last wave: fireworks over the castle, or the castle on fire
        if not env.done:
            self.sparks = []
            return
        if env.won:
            if self.frame % 16 == 0:                          # a new burst
                bx, by = cx + random.uniform(-110, 110), cy - random.uniform(170, 260)
                color = random.choice(FIREWORKS)
                for k in range(28):
                    a, speed = random.uniform(0, math.tau), random.uniform(1.2, 3.4)
                    self.sparks.append([bx, by, math.cos(a) * speed, math.sin(a) * speed, 0, color])
                self.glow(board, bx, by, 34, color, 0.9)
            for spark in self.sparks:
                spark[0] += spark[2]
                spark[1] += spark[3]
                spark[2] *= 0.96
                spark[3] = spark[3] * 0.96 + 0.06               # they slow down and fall
                spark[4] += 1
            self.sparks = [sp for sp in self.sparks if sp[4] < 48]
            for x, y, vx, vy, age, color in self.sparks:
                fade = 1 - age / 48
                self.glow(board, x, y, 6, color, 1.3 * fade)
                pygame.draw.circle(board, tuple(int(c + (255 - c) * fade * 0.6) for c in color), (int(x), int(y)), 2)
        else:
            for k, (fx, fy) in enumerate(BURNING):            # flames in the windows and on the walls
                flick = 0.7 + 0.3 * math.sin(self.frame * 0.5 + k * 1.7) * math.sin(self.frame * 0.23 + k)
                self.glow(board, cx + fx, cy + fy, 12, (255, 120, 40), 0.9 * flick)
                self.glow(board, cx + fx, cy + fy - 4, 6, (255, 220, 120), 0.8 * flick)

    def castle_hit(self, cx, cy, lives):
        # sparks fly from the gate, and the lost lives leave the castle as hearts
        for k in range(26):
            a, speed = random.uniform(math.pi * 1.05, math.pi * 1.95), random.uniform(1.0, 3.6)
            color = random.choice([(255, 90, 60), (255, 170, 70), (255, 226, 130)])
            vx, vy = math.cos(a) * speed, math.sin(a) * speed
            self.embers.append([cx + random.uniform(-14, 14), cy - 22, vx, vy, 0, color])
        for k in range(lives):
            self.hearts.append([cx - 8 + 16 * k, cy - 60, -6 * k])

    def draw_embers(self, board):
        for e in self.embers:
            e[0] += e[2]
            e[1] += e[3]
            e[3] += 0.12                                       # they fall back down
            e[4] += 1
        self.embers = [e for e in self.embers if e[4] < 26]
        for x, y, vx, vy, age, color in self.embers:
            fade = 1 - age / 26
            self.glow(board, x, y, 4, color, fade)
            pygame.draw.circle(board, color, (int(x), int(y)), 1)

    def draw_hearts(self, screen, env):
        # each lost life flies in an arc to the Lives counter in the panel and bursts there
        target = (env.width * CELL + PANEL - 40, 135)
        flight, pop = 26, 10
        for h in self.hearts:
            h[2] += 1
            if h[2] == flight:
                self.lives_flash = 16
        self.hearts = [h for h in self.hearts if h[2] < flight + pop]
        for x0, y0, age in self.hearts:
            if age < 0:
                continue
            if age < flight:
                t = age / flight
                t = t * t * (3 - 2 * t)
                x = x0 + (target[0] - x0) * t
                y = y0 + (target[1] - y0) * t - math.sin(t * math.pi) * 90
                heart(screen, x, y, 9 + 3 * math.sin(t * math.pi), (220, 40, 50))
            else:                                              # the burst
                t = (age - flight) / pop
                r = int(8 + t * 18)
                layer = pygame.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(layer, (255, 80, 70, int(220 * (1 - t))), (r + 2, r + 2), r, 3)
                screen.blit(layer, (target[0] - r - 2, target[1] - r - 2))
                if t < 0.5:
                    heart(screen, target[0], target[1], 10 * (1 - t), (255, 120, 110))

    def draw_dust(self, board):
        # a puff of dust where an enemy fell
        for kind, x, y, age, enemy_kind in self.fx.items:
            if kind != "killed":
                continue
            t = age / self.fx.life
            for k in range(6):
                a = k * math.pi / 3 + t
                r = 3 + t * 10
                px, py = x + math.cos(a) * r, y - 6 + math.sin(a) * r * 0.5
                rad = max(1, int(4 * (1 - t)))
                layer = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                pygame.draw.circle(layer, (170, 150, 120, int(90 * (1 - t))), (rad, rad), rad)
                board.blit(layer, (int(px - rad), int(py - rad)))

    def draw_numbers(self, board):
        f = self.font(18, bold=True)
        for kind, x, y, age, enemy_kind in self.fx.items:
            t = age / self.fx.life
            if kind == "killed":
                text, color, y = "+1", GOLD, y - 30 - t * 18
            else:
                text, color, y = "-" + str(2 if enemy_kind == "tank" else 1), (230, 70, 60), y - 36 - t * 14
            for dx, dy, col in ((1, 1, (20, 14, 10)), (0, 0, color)):
                img = f.render(text, True, col)
                board.blit(img, (int(x - img.get_width() / 2 + dx), int(y + dy)))

    def lights(self, board, env, towers, cx, cy, sx, sy):
        flicker = lambda seed: 0.8 + 0.2 * math.sin(self.frame * 0.37 + seed) * math.sin(self.frame * 0.11 + seed * 2)
        sunset = self.light == "sunset"
        for cell, name, kind, x, y in towers:
            pic = self.pics[name]
            for gx, gy, r, col, st in pic["glows"]:
                self.glow(board, x + gx, y + gy, r, col, st * flicker(x))
            if kind == "wizard":
                mx, my = pic["muzzle"]
                pulse = 0.75 + 0.35 * math.sin(self.frame * 0.12 + cell[1])
                self.glow(board, x + mx, y + my, 13, STAFF, 0.9 * pulse)
                self.glow(board, x + mx, y + my, 4, (255, 255, 255), 0.8)
                if sunset:                                   # the staff lights the ground and the parapet
                    self.glow(board, x, y + 2, 40, (115, 180, 255), 0.30 * pulse)
                    self.glow(board, x, y - 100, 26, (115, 180, 255), 0.22 * pulse)
        for name, x, y in (("castle", cx, cy), ("cave", sx, sy)):
            for gx, gy, r, col, st in self.pics[name]["glows"]:
                self.glow(board, x + gx, y + gy, r, col, st * flicker(gx))

    def shoot(self, board, env, cell, name, kind, x, y, e_cell, places, progress):
        mx, my = self.pics[name]["muzzle"]
        a = (x + mx, y + my)
        bx, by = (e_cell[1] + 0.5) * CELL, (e_cell[0] + 0.5) * CELL + TOP
        if places:                                            # aim at the enemy that is actually there
            px, py, *_ = min(places, key=lambda p: (p[0] - bx) ** 2 + (p[1] - by) ** 2)
            bx, by = px, py
        b = (bx, by - 12)
        if kind == "wizard":
            self.spell(board, a, b, progress)
        else:
            self.arrow(board, a, b, progress)

    def spell(self, board, a, b, progress):
        # a crackling bolt of light from the staff, and a flash where it hits
        if progress < 0.67:
            rng = random.Random(self.frame * 7 + int(a[0]))
            pts = []
            for i in range(9):
                t = i / 8
                jx, jy = (rng.uniform(-2, 2), rng.uniform(-2, 2)) if 0 < i < 8 else (0, 0)
                pts.append((a[0] + (b[0] - a[0]) * t + jx, a[1] + (b[1] - a[1]) * t + jy - math.sin(t * math.pi) * 9))
            for p in pts[1:-1:2]:
                self.glow(board, p[0], p[1], 5, (120, 170, 255), 0.5)
            pygame.draw.lines(board, (200, 230, 255), False, pts, 2)
            pygame.draw.aalines(board, (255, 255, 255), False, pts)
        st = 1.0 - progress
        self.glow(board, b[0], b[1], 7, (180, 210, 255), 0.5 * st + 0.1)
        self.glow(board, b[0], b[1], 3, (255, 255, 255), 0.5 * st)

    @staticmethod
    def arrow(board, a, b, progress):
        # an arrow flying in a low arc from the bow
        t = 0.15 + 0.8 * progress
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t - math.sin(t * math.pi) * 13
        ang = math.atan2((b[1] - a[1]) - 13 * math.pi * math.cos(t * math.pi), b[0] - a[0])
        dx, dy = math.cos(ang), math.sin(ang)
        pygame.draw.aaline(board, (236, 230, 210), (x - dx * 22, y - dy * 22), (x - dx * 9, y - dy * 9))  # trail
        pygame.draw.line(board, (110, 74, 40), (x - dx * 10, y - dy * 10), (x + dx * 3, y + dy * 3), 2)
        head = [(x + dx * 7, y + dy * 7), (x + dx * 2 - dy * 2, y + dy * 2 + dx * 2),
                (x + dx * 2 + dy * 2, y + dy * 2 - dx * 2)]
        pygame.draw.polygon(board, (214, 218, 226), head)
        for sgn in (-1, 1):
            pygame.draw.line(board, (236, 232, 220), (x - dx * 10, y - dy * 10),
                             (x - dx * 7 + sgn * dy * 3, y - dy * 7 - sgn * dx * 3), 2)

    # ---------- the AI's plan ----------

    def draw_plan(self, screen, env, scores):
        n = env.n_cells
        layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        best = max(env.legal_actions(), key=lambda action: scores[action])
        f = self.font(16, bold=True)
        labels = []
        for r in range(env.height):
            for c in range(env.width):
                tower_score, wall_score = scores[n + r * env.width + c], scores[r * env.width + c]
                value = max(tower_score, wall_score)
                if value < 0.02:
                    continue
                color = (120, 170, 255) if tower_score >= wall_score else GOLD
                rect = (c * CELL + 5, r * CELL + TOP + 5, CELL - 10, CELL - 10)
                pygame.draw.rect(layer, color + (int(40 + 110 * value),), rect, border_radius=10)
                pygame.draw.rect(layer, color + (230,), rect, 2, border_radius=10)
                labels.append((str(int(100 * value)), c * CELL + CELL // 2, r * CELL + TOP + CELL // 2))
        screen.blit(layer, (0, 0))
        for text, x, y in labels:
            for dx, dy, col in ((1, 1, (10, 10, 20)), (0, 0, (255, 255, 255))):
                img = f.render(text, True, col)
                screen.blit(img, img.get_rect(center=(x + dx, y + dy)))
        if best != env.start_action:
            cell = ((best % n) // env.width, best % env.width)
            bounce = int(abs(math.sin(self.frame * 0.15)) * 10)
            x = cell[1] * CELL + CELL // 2
            y = cell[0] * CELL + TOP - 4 - bounce
            pygame.draw.polygon(screen, (30, 20, 10), [(x - 14, y - 18), (x + 14, y - 18), (x, y + 2)])
            pygame.draw.polygon(screen, GOLD, [(x - 10, y - 15), (x + 10, y - 15), (x, y - 2)])

    # ---------- the side panel ----------

    def panel_background(self, height):
        n = value_noise(height, PANEL, 30, 21, 4)[..., None]
        bg = rgb(66, 44, 34) * (0.8 + 0.35 * n)
        s = pygame.surfarray.make_surface((np.clip(bg, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        for i, col in enumerate(FRAME):
            pygame.draw.rect(s, col, (5 + i * 2, 5 + i * 2, PANEL - 10 - i * 4, height - 10 - i * 4), 1)
        title = self.font(36, bold=True)
        for dx, dy, col in ((2, 2, (0, 0, 0)), (0, 0, GOLD)):
            img = title.render("The Siege", True, col)
            s.blit(img, img.get_rect(center=(PANEL // 2 + dx, 36 + dy)))
        pygame.draw.line(s, FRAME[1], (30, 62), (PANEL - 30, 62), 1)
        icons = {}
        for kind in NAMES:                                    # small pictures of the enemies in round frames
            img = self.pics["enemy_" + kind]["image"]
            k = 40 / max(img.get_size())
            icons[kind] = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
        self.icons = icons
        return s.convert()

    def draw_panel(self, screen, env, message, fps, paused):
        height = screen.get_height()
        if self.panel_bg is None or self.panel_bg.get_height() != height:
            self.panel_bg = self.panel_background(height)
        s = self.panel_bg.copy()
        body, small = self.font(19), self.font(16, italic=True)

        def row(y, label, value, color=TEXT):
            s.blit(body.render(label, True, DIM), (26, y))
            img = body.render(value, True, color)
            s.blit(img, (PANEL - 26 - img.get_width(), y))

        wave = min(env.wave + 1, len(env.waves))
        row(78, "Wave", f"{wave} of {len(env.waves)}")
        bar_w = (PANEL - 52) / len(env.waves)
        for i in range(len(env.waves)):
            col = (110, 170, 80) if i < env.wave else GOLD if i == env.wave else (70, 52, 36)
            pygame.draw.rect(s, col, (26 + i * bar_w, 106, bar_w - 4, 6), border_radius=3)
        if self.lives_flash > 0:                              # a life was just lost
            self.lives_flash -= 1
            pygame.draw.rect(s, (150, 30, 30), (16, 120, PANEL - 32, 28), border_radius=6)
        row(124, "Lives", str(env.lives), (230, 110, 90) if env.lives <= 3 or self.lives_flash else TEXT)
        row(150, "Gold", str(env.gold))
        row(176, "Defeated", str(env.kills))
        row(202, "Score", f"{env.score:.0f}")
        pygame.draw.line(s, FRAME[1], (30, 234), (PANEL - 30, 234), 1)
        s.blit(small.render("Approaching the keep", True, DIM), (26, 244))
        y = 272
        mix = wave_mix(env.waves, env.wave)
        for kind in mix:
            if mix[kind] > 0 and not env.done:
                pygame.draw.circle(s, (40, 26, 20), (52, y + 22), 25)
                pygame.draw.circle(s, FRAME[1], (52, y + 22), 25, 2)
                icon = self.icons[kind]
                s.blit(icon, (52 - icon.get_width() // 2, y + 40 - icon.get_height()))
                s.blit(body.render(f"{mix[kind]}  {NAMES[kind]}", True, TEXT), (90, y + 11))
                y += 56
        y = max(y + 6, 400)
        for line in message.split("\n"):                      # messages from the game
            if line:
                s.blit(small.render(line[:38], True, TEXT), (26, y))
                y += 22
        if env.done:
            big = self.font(34, bold=True)
            text = "Victory!" if env.won else "The keep has fallen"
            if not env.won:
                big = self.font(26, bold=True)
            for dx, dy, col in ((2, 2, (0, 0, 0)), (0, 0, GOLD if env.won else (230, 80, 70))):
                img = big.render(text, True, col)
                s.blit(img, img.get_rect(center=(PANEL // 2 + dx, height - 90 + dy)))
        foot = self.font(14, italic=True)
        s.blit(foot.render("up/down speed   P pause   T the AI's plan", True, DIM), (26, height - 46))
        s.blit(foot.render(f"speed {fps}" + ("   paused" if paused else ""), True, DIM), (26, height - 28))
        screen.blit(s, (env.width * CELL, 0))
