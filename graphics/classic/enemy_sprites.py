# Drawing the enemies: a goblin, a footman and an ogre (pictures in art_enemies.py).
# The legs take turns while they walk, and they look the way they walk.

import pygame

from graphics.classic.art_enemies import SPRITES
from graphics.classic.pixel_art import make_sprite

# the color of the pieces that fly away when one dies
ENEMY_COLORS = {"runner": (118, 176, 72), "soldier": (178, 58, 48), "tank": (128, 140, 104)}
STEP_FRAMES = {"runner": 2, "soldier": 4, "tank": 6}   # frames per step, fast ones step often
made = {}


def enemy_picture(kind, legs, left):
    # one picture of an enemy: body + one of its two leg pictures, turned left if needed
    key = (kind, legs, left)
    if key not in made:
        body, leg_pictures = SPRITES[kind]
        picture = make_sprite(body + leg_pictures[legs])
        if left:
            picture = pygame.transform.flip(picture, True, False)
        made[key] = picture
    return made[key]


def draw_enemy(surface, kind, center, pixel=1, frame=0, facing=(1, 0)):
    # pixel = how big one art pixel is on this surface (1 on the small board)
    legs = (frame // STEP_FRAMES[kind]) % 2
    left = facing[0] < 0
    picture = enemy_picture(kind, legs, left)
    if pixel > 1:
        picture = pygame.transform.scale(picture, (picture.get_width() * pixel,
                                                   picture.get_height() * pixel))
    x = center[0] - picture.get_width() // 2
    y = center[1] - picture.get_height() // 2
    surface.blit(picture, (x, y))


def draw_health(low, center, hp, max_hp):
    # a small bar over the enemy, only shown once it has been hit
    if hp >= max_hp:
        return
    x, y = center
    share = max(hp, 0) / max_hp
    color = (92, 204, 84)
    if share < 0.6:
        color = (236, 196, 72)
    if share < 0.3:
        color = (214, 64, 52)
    pygame.draw.rect(low, (34, 26, 30), (x - 5, y - 9, 10, 3))
    pygame.draw.rect(low, color, (x - 4, y - 8, max(1, int(8 * share)), 1))
