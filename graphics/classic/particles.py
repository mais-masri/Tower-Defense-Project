# Small moving things on the small board: the arrows from the towers and the pieces
# that fly away when an enemy dies or reaches the castle.

import math
import random

import pygame

from graphics.classic.pixel_art import PIXEL

SHAFT = (124, 82, 44)
TIP = (198, 204, 214)


class Particles:
    # positions are in screen pixels, they are drawn on the small board
    def __init__(self):
        self.pieces = []
        self.rng = random.Random(5)

    def burst(self, x, y, color, count=14):
        for i in range(count):
            angle = self.rng.random() * 2 * math.pi
            speed = 1.5 + self.rng.random() * 3.0
            self.pieces.append({"x": x, "y": y, "dx": math.cos(angle) * speed,
                                "dy": math.sin(angle) * speed - 1.5,
                                "life": 16 + self.rng.randrange(10), "color": color})

    def draw(self, low):
        still_alive = []
        for piece in self.pieces:
            piece["x"] += piece["dx"]
            piece["y"] += piece["dy"]
            piece["dy"] += 0.25    # they fall down a little
            piece["life"] -= 1
            size = 1
            if piece["life"] > 12:
                size = 2
            x = int(piece["x"]) // PIXEL
            y = int(piece["y"]) // PIXEL
            pygame.draw.rect(low, piece["color"], (x, y, size, size))
            if piece["life"] > 0:
                still_alive.append(piece)
        self.pieces = still_alive

    def clear(self):
        self.pieces = []


def draw_arrows(low, shots, progress, low_center):
    # an arrow flies from the tower to the enemy during the tick, then a small spark
    share = progress * 1.5 + 0.3
    for tower, cell in shots:
        start = low_center(tower)
        start = (start[0], start[1] - 3)   # from the window of the tower
        end = low_center(cell)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = max(1.0, math.sqrt(dx * dx + dy * dy))
        if share < 1.0:
            x = start[0] + dx * share
            y = start[1] + dy * share
            back = (int(x - dx / length * 3), int(y - dy / length * 3))
            pygame.draw.line(low, SHAFT, back, (int(x), int(y)))
            low.set_at((int(x), int(y)), TIP)
        else:
            for corner in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                low.set_at((end[0] + corner[0], end[1] + corner[1]), (255, 240, 160))
