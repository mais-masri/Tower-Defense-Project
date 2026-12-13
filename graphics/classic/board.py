# Where an enemy is between two cells and which way it walks, and the effects of a
# wave: pieces flying, floating numbers, the castle being hit and the "WAVE n" title
# at the start of a wave.

import math

from graphics.classic.decor import center
from graphics.classic.enemy_sprites import ENEMY_COLORS
from graphics.classic.particles import Particles


def enemy_position(path, enemy, progress):
    # between its cell and the next one, by how far it is in its wait
    here = center(path[enemy.step])
    there = center(path[min(enemy.step + 1, len(path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    return (int(here[0] + (there[0] - here[0]) * share),
            int(here[1] + (there[1] - here[1]) * share))


def enemy_facing(path, enemy):
    here = path[enemy.step]
    there = path[min(enemy.step + 1, len(path) - 1)]
    return (there[1] - here[1], there[0] - here[0])


class WaveEffects:
    def __init__(self):
        self.numbers = []      # floating "+1" and "-2"
        self.particles = Particles()
        self.hurt = 0          # frames left of the red, shaking base after a hit
        self.title = ""
        self.title_frames = 0
        self.wave_seen = -1
        self.last_enemies = []

    def new_tick(self, env, enemies, shots):
        if env.wave != self.wave_seen:
            self.wave_seen = env.wave
            self.title = f"WAVE {env.wave + 1}"
            self.title_frames = 45
        for enemy in self.last_enemies:
            if enemy in enemies:
                continue
            if enemy.hp <= 0:
                x, y = enemy_position(env.path, enemy, 0.0)
                self.particles.burst(x, y, ENEMY_COLORS[enemy.kind])
                self.numbers.append({"x": x, "y": y, "age": 0, "text": "+1",
                                     "color": (255, 230, 120)})
            else:
                x, y = center(env.base)
                self.particles.burst(x, y, (240, 70, 70), 20)
                self.numbers.append({"x": x, "y": y, "age": 0, "text": f"-{enemy.damage}",
                                     "color": (255, 90, 90)})
                self.hurt = 12
        self.last_enemies = list(enemies)

    def shake(self):
        if self.hurt == 0:
            return (0, 0)
        return (int(4 * math.sin(self.hurt * 2.1)), int(3 * math.cos(self.hurt * 1.7)))

    def draw_pieces(self, low):
        self.particles.draw(low)

    def draw_numbers(self, screen, font):
        still_running = []
        for number in self.numbers:
            age = number["age"]
            label = font.render(number["text"], True, number["color"])
            shadow = font.render(number["text"], True, (34, 26, 30))
            screen.blit(shadow, (number["x"] - 8, number["y"] - 26 - age))
            screen.blit(label, (number["x"] - 10, number["y"] - 28 - age))
            number["age"] += 1
            if number["age"] < 24:
                still_running.append(number)
        self.numbers = still_running
        if self.hurt > 0:
            self.hurt -= 1

    def draw_title(self, screen, font):
        # the wave title fades in, stays and fades out
        if self.title_frames <= 0:
            return
        alpha = min(255, self.title_frames * 12, (45 - self.title_frames) * 25 + 40)
        label = font.render(self.title, True, (246, 222, 150))
        shadow = font.render(self.title, True, (0, 0, 0))
        label.set_alpha(alpha)
        shadow.set_alpha(alpha // 2)
        x = (screen.get_width() - label.get_width()) // 2
        y = screen.get_height() // 3
        screen.blit(shadow, (x + 4, y + 4))
        screen.blit(label, (x, y))
        self.title_frames -= 1
