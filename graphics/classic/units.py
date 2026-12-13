# What moves during a wave, drawn on the small board: the archers in the towers,
# the enemies walking, and the arrows.

from graphics.classic.board import enemy_facing, enemy_position
from graphics.classic.decor import low_center
from graphics.classic.enemy_sprites import draw_enemy, draw_health
from graphics.classic.particles import draw_arrows
from graphics.classic.pixel_art import PIXEL
from graphics.classic.sprites import draw_tower


def draw_units(low, env, enemies, shots, progress, frame):
    # an archer shows in the window at the start of a tick, then the arrow flies
    shooting = set()
    if shots is not None and progress < 0.5:
        for tower, cell in shots:
            shooting.add(tower)
    for tower in env.towers:
        draw_tower(low, tower, tower in shooting)
    if enemies is not None:
        for enemy in enemies:
            x, y = enemy_position(env.path, enemy, progress)
            position = (x // PIXEL, y // PIXEL)
            facing = enemy_facing(env.path, enemy)
            draw_enemy(low, enemy.kind, position, 1, frame, facing)
            draw_health(low, position, enemy.hp, enemy.max_hp)
    if shots is not None:
        draw_arrows(low, shots, progress, low_center)
