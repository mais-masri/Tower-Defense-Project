# Pixel art: every picture is a few lines of text, one letter per pixel, and the
# letters are colors (PALETTE). The board is drawn on a small surface, one art pixel
# per screen pixel, and then made PIXEL times bigger without smoothing, so everything
# has the sharp blocky look of an old game. Text gets the same look in PixelFont.

import pygame

PIXEL = 4   # one art pixel = 4 x 4 screen pixels

PALETTE = {
    "k": (34, 26, 30),      # outline
    "S": (168, 166, 160),   # stone, light
    "s": (124, 122, 120),   # stone
    "d": (86, 84, 88),      # stone, dark
    "W": (176, 122, 68),    # wood, light
    "w": (124, 82, 44),     # wood, dark
    "b": (92, 60, 36),      # leather, rope
    "R": (178, 58, 48),     # red
    "r": (118, 36, 34),     # dark red
    "B": (58, 96, 178),     # blue banner
    "Y": (236, 196, 72),    # gold
    "G": (118, 176, 72),    # goblin green
    "g": (72, 122, 52),     # dark green
    "O": (128, 140, 104),   # ogre skin
    "o": (88, 98, 72),      # ogre skin, dark
    "F": (232, 184, 142),   # skin
    "M": (198, 204, 214),   # metal
    "m": (128, 134, 150),   # metal, dark
    "L": (246, 240, 222),   # white
    "K": (16, 14, 18),      # black
    "n": (58, 40, 30),      # dark window, door
}


def make_sprite(rows):
    # the text picture as a pygame surface, 1 pixel per letter, "." = see-through
    height = len(rows)
    width = len(rows[0])
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    for y in range(height):
        if len(rows[y]) != width:
            raise ValueError("all rows of a sprite must have the same length")
        for x in range(width):
            letter = rows[y][x]
            if letter != ".":
                surface.set_at((x, y), PALETTE[letter])
    return surface


def tinted(sprite, color):
    # the same picture with every pixel mixed half with a color (the castle when hit)
    copy = sprite.copy()
    for y in range(copy.get_height()):
        for x in range(copy.get_width()):
            r, g, b, a = copy.get_at((x, y))
            if a > 0:
                copy.set_at((x, y), ((r + color[0]) // 2, (g + color[1]) // 2,
                                     (b + color[2]) // 2, a))
    return copy


def blit_center(surface, sprite, x, y):
    surface.blit(sprite, (x - sprite.get_width() // 2, y - sprite.get_height() // 2))


def blit_big(screen, sprite, x, y, size):
    # draw a sprite on the full size screen, each art pixel size x size
    big = pygame.transform.scale(sprite, (sprite.get_width() * size,
                                          sprite.get_height() * size))
    screen.blit(big, (x, y))


class PixelFont:
    # a small font without smoothing, made bigger: blocky letters like the pictures
    def __init__(self, size, scale=2):
        self.font = pygame.font.Font(None, size)
        self.scale = scale

    def render(self, text, antialias, color):
        small = self.font.render(text, False, color)
        return pygame.transform.scale(small, (small.get_width() * self.scale,
                                              small.get_height() * self.scale))
