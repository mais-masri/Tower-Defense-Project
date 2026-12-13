# Drawing the buildings. The board pictures are drawn on the small board (LOW pixels
# per cell), the hearts and the coin on the side panel at full size.
# The pictures themselves are in art_buildings.py.

from graphics.classic.art_buildings import ARCHER, CAMP, CASTLE, COIN, HEART, ROCK, TOWER, WALL
from graphics.classic.pixel_art import PIXEL, blit_big, make_sprite, tinted

CELL = 56              # one board cell on the screen, in screen pixels
LOW = CELL // PIXEL    # one board cell on the small board, in art pixels

PICTURES = {"tower": TOWER, "archer": ARCHER, "wall": WALL, "rock": ROCK,
            "castle": CASTLE, "camp": CAMP, "heart": HEART, "coin": COIN}
made = {}   # the surfaces, made the first time they are needed


def sprite(name):
    if name not in made:
        if name == "castle hit":
            made[name] = tinted(sprite("castle"), (255, 40, 40))
        elif name == "empty heart":
            made[name] = tinted(sprite("heart"), (60, 60, 70))
        else:
            made[name] = make_sprite(PICTURES[name])
    return made[name]


def corner(cell):
    # the top left art pixel of a cell on the small board
    return (cell[1] * LOW, cell[0] * LOW)


def draw_rock(low, cell):
    low.blit(sprite("rock"), corner(cell))


def draw_wall(low, cell):
    low.blit(sprite("wall"), corner(cell))


def draw_tower(low, cell, firing):
    x, y = corner(cell)
    low.blit(sprite("tower"), (x, y))
    if firing:
        low.blit(sprite("archer"), (x + 6, y + 8))   # an archer in the window


def draw_camp(low, cell):
    low.blit(sprite("camp"), corner(cell))


def draw_castle(low, cell, hurt):
    name = "castle"
    if hurt:
        name = "castle hit"
    low.blit(sprite(name), corner(cell))


def draw_heart(screen, x, y, filled):
    name = "heart"
    if not filled:
        name = "empty heart"
    blit_big(screen, sprite(name), x, y, 3)


def draw_coin(screen, x, y):
    blit_big(screen, sprite("coin"), x, y, 3)
