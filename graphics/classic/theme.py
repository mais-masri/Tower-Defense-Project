# The first pixel-art look of the project (commit 0f98843), brought back as a theme.
# The other files in this folder are the original drawing code; this file only
# connects them to graphics/window.py (it is the old GameView.draw, as functions).

import pygame

from graphics.classic.board import WaveEffects
from graphics.classic.decor import draw_ground, draw_hover, make_grass, make_vignette
from graphics.classic.overlay import draw_overlay
from graphics.classic.panel import draw_end_banner, draw_panel, make_fonts
from graphics.classic.sprites import CELL, LOW
from graphics.classic.units import draw_units

PANEL = 300

_state = {}


def state(env):
    # the surfaces and effects of one game, made the first time it is drawn
    key = id(env)
    if key not in _state:
        _state.clear()
        _state[key] = {
            "fonts": make_fonts(), "frame": 0, "effects": WaveEffects(),
            "grass": make_grass(env.height, env.width), "vignette": make_vignette(env.height, env.width),
            "board": pygame.Surface((env.width * CELL, env.height * CELL)),
            "low": pygame.Surface((env.width * LOW, env.height * LOW)),
        }
    return _state[key]


def new_tick(env, enemies, shots):
    state(env)["effects"].new_tick(env, enemies, shots)


def draw_frame(screen, env, enemies, shots, hover, progress, thoughts, message, fps, paused):
    s = state(env)
    board, low, effects, fonts = s["board"], s["low"], s["effects"], s["fonts"]
    s["frame"] += 1
    draw_ground(low, env, s["grass"], effects.hurt > 0)
    draw_units(low, env, enemies, shots, progress, s["frame"])
    effects.draw_pieces(low)
    pygame.transform.scale(low, board.get_size(), board)   # no smoothing: pixel art

    draw_hover(board, env, hover)
    if thoughts is not None:
        draw_overlay(board, env, thoughts, fonts["small"])
    effects.draw_numbers(board, fonts["text"])
    board.blit(s["vignette"], (0, 0))
    effects.draw_title(board, fonts["huge"])

    screen.fill((0, 0, 0), (0, 0, board.get_width(), board.get_height()))
    screen.blit(board, effects.shake())
    draw_panel(screen, fonts, env, message, env.width * CELL, fps, paused)
    if env.done:
        draw_end_banner(screen, fonts, board.get_width(), board.get_height(), env.won)
