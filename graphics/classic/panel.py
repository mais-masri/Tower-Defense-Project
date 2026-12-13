# The side panel of the game window, wood and parchment: wave, lives, gold, score,
# the next wave, a message and the keys. Also the banner at the end of the game.

import pygame

from td.enemies import wave_mix
from graphics.classic.enemy_sprites import draw_enemy
from graphics.classic.pixel_art import PixelFont
from td.rules import START_LIVES
from graphics.classic.sprites import draw_coin, draw_heart

BACKGROUND = (52, 36, 28)     # dark wood
EDGE = (120, 84, 50)
CARD = (222, 196, 148)        # parchment
INK = (62, 40, 26)
TEXT = (240, 224, 186)
DIM = (176, 150, 112)
GOLD = (236, 196, 72)


def draw_card(screen, x, y, width, height):
    pygame.draw.rect(screen, (34, 26, 30), (x - 3, y - 3, width + 6, height + 6))
    pygame.draw.rect(screen, CARD, (x, y, width, height))
    pygame.draw.rect(screen, EDGE, (x, y, width, height), 3)


def make_fonts():
    fonts = {}
    fonts["title"] = PixelFont(22)
    fonts["big"] = PixelFont(18)
    fonts["text"] = PixelFont(14)
    fonts["small"] = PixelFont(12)
    fonts["huge"] = PixelFont(40)
    return fonts


def draw_panel(screen, fonts, env, message, x, fps, paused):
    width = screen.get_width() - x
    pygame.draw.rect(screen, BACKGROUND, (x, 0, width, screen.get_height()))
    for y in range(0, screen.get_height(), 28):   # wooden planks
        pygame.draw.line(screen, (44, 30, 24), (x, y), (screen.get_width(), y), 2)
    pygame.draw.rect(screen, EDGE, (x, 0, 6, screen.get_height()))
    left = x + 16
    inner = width - 32

    screen.blit(fonts["title"].render("TOWER DEFENSE", True, GOLD), (left, 12))

    # the wave number and one block per wave
    waves = len(env.waves)
    wave = min(env.wave + 1, waves)
    screen.blit(fonts["text"].render(f"WAVE {wave} / {waves}", True, TEXT), (left, 50))
    block = inner // waves
    for i in range(waves):
        color = (92, 66, 48)
        if i < env.wave:
            color = (92, 160, 72)
        elif i == env.wave and not env.done:
            color = GOLD
        pygame.draw.rect(screen, (34, 26, 30), (left + i * block, 76, block - 4, 10))
        pygame.draw.rect(screen, color, (left + i * block + 2, 78, block - 8, 6))

    # lives as hearts, then gold, kills and score
    for i in range(START_LIVES):
        draw_heart(screen, left + i * 25, 96, i < env.lives)
    draw_coin(screen, left, 126)
    screen.blit(fonts["big"].render(str(env.gold), True, GOLD), (left + 24, 120))
    screen.blit(fonts["text"].render(f"kills {env.kills}", True, TEXT), (left + 100, 126))
    screen.blit(fonts["text"].render(f"score {env.score:.0f}", True, TEXT), (left, 156))

    # the next wave, one row per enemy type
    kinds = []
    mix = wave_mix(env.waves, env.wave)
    for kind in mix:
        if mix[kind] > 0 and not env.done:
            kinds.append(kind)
    draw_card(screen, left - 6, 186, inner + 12, 40 + 32 * max(1, len(kinds)))
    title = "NEXT WAVE"
    if env.done:
        title = "NO MORE WAVES"
    screen.blit(fonts["small"].render(title, True, INK), (left + 4, 194))
    row = 218
    for kind in kinds:
        draw_enemy(screen, kind, (left + 20, row + 14), 2)
        label = fonts["text"].render(f"{mix[kind]} x {kind}", True, INK)
        screen.blit(label, (left + 44, row + 4))
        row += 32

    # the message from the game or the player, then the keys and the speed at the bottom
    row = 186 + 40 + 32 * max(1, len(kinds)) + 16
    for line in message.split("\n"):
        screen.blit(fonts["text"].render(line, True, TEXT), (left, row))
        row += 24

    bottom = screen.get_height() - 46
    screen.blit(fonts["small"].render("up/down: speed  P: pause  T: AI", True, DIM), (left, bottom))
    speed_text = f"speed {fps} ticks/s"
    if paused:
        speed_text += "   PAUSED"
    screen.blit(fonts["small"].render(speed_text, True, DIM), (left, bottom + 20))


def draw_end_banner(screen, fonts, board_width, board_height, won):
    shade = pygame.Surface((board_width, board_height), pygame.SRCALPHA)
    shade.fill((0, 0, 0, 140))
    screen.blit(shade, (0, 0))
    text = "VICTORY!"
    color = GOLD
    if not won:
        text = "DEFEAT"
        color = (230, 70, 70)
    label = fonts["huge"].render(text, True, color)
    x = (board_width - label.get_width()) // 2
    y = (board_height - label.get_height()) // 2
    banner = (x - 40, y - 20, label.get_width() + 80, label.get_height() + 40)
    outline = (banner[0] - 4, banner[1] - 4, banner[2] + 8, banner[3] + 8)
    pygame.draw.rect(screen, (34, 26, 30), outline)
    pygame.draw.rect(screen, BACKGROUND, banner)
    pygame.draw.rect(screen, EDGE, banner, 4)
    screen.blit(fonts["huge"].render(text, True, (34, 26, 30)), (x + 4, y + 4))
    screen.blit(label, (x, y))
