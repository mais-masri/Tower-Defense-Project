# Simple drawing with pygame: colored squares and circles, plain text.
# The board: grass, the enemy path, rocks, walls, towers, the spawn (S) and the base (B).
# During a wave: enemies as circles with a health bar, shots as lines.

import pygame

from td.coverage import tower_area
from td.enemies import wave_mix

CELL = 48            # pixels per cell
PANEL = 300          # width of the side panel

GRASS, PATH, ROCK, WALL = (150, 200, 120), (225, 205, 150), (110, 110, 110), (150, 100, 60)
TOWER, SPAWN, BASE = (50, 90, 200), (200, 60, 60), (60, 60, 160)
SHOT = (255, 240, 120)
TEXT = (235, 235, 235)
PANEL_COLOR = (40, 40, 48)
ENEMY_COLORS = {"runner": (240, 140, 40), "soldier": (200, 40, 40), "tank": (110, 20, 110)}
ENEMY_SIZES = {"runner": 9, "soldier": 12, "tank": 16}


def center(cell):
    return (cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL // 2)


def rect(cell):
    return pygame.Rect(cell[1] * CELL, cell[0] * CELL, CELL, CELL)


def draw_board(screen, env, font):
    path = set(env.path)
    for r in range(env.height):
        for c in range(env.width):
            color = GRASS
            if env.rocks[r, c]:
                color = ROCK
            elif env.walls[r, c]:
                color = WALL
            elif (r, c) in path:
                color = PATH
            pygame.draw.rect(screen, color, rect((r, c)))
            pygame.draw.rect(screen, (0, 0, 0), rect((r, c)), 1)   # grid lines
    for tower in env.towers:
        pygame.draw.rect(screen, TOWER, rect(tower).inflate(-10, -10))
    for cell, color, letter in [(env.spawn, SPAWN, "S"), (env.base, BASE, "B")]:
        pygame.draw.rect(screen, color, rect(cell).inflate(-6, -6))
        label = font.render(letter, True, TEXT)
        screen.blit(label, label.get_rect(center=center(cell)))


def enemy_position(path, enemy, progress):
    # between its cell and the next one, by how far it is in its wait
    here = center(path[enemy.step])
    there = center(path[min(enemy.step + 1, len(path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    return (int(here[0] + (there[0] - here[0]) * share), int(here[1] + (there[1] - here[1]) * share))


def draw_wave(screen, env, enemies, shots, progress):
    for enemy in enemies:
        x, y = enemy_position(env.path, enemy, progress)
        size = ENEMY_SIZES[enemy.kind]
        pygame.draw.circle(screen, ENEMY_COLORS[enemy.kind], (x, y), size)
        # health bar: red background, green part = health left
        share = max(0.0, enemy.hp / enemy.max_hp)
        pygame.draw.rect(screen, (200, 0, 0), (x - 12, y - size - 7, 24, 4))
        pygame.draw.rect(screen, (0, 200, 0), (x - 12, y - size - 7, int(24 * share), 4))
    if shots is not None and progress < 0.5:
        for tower, cell in shots:
            pygame.draw.line(screen, SHOT, center(tower), center(cell), 2)


def draw_hover(screen, env, hover):
    # where a tower on the cell under the mouse could shoot
    if hover is None:
        return
    for cell in tower_area(hover, env.height, env.width):
        pygame.draw.rect(screen, TOWER, rect(cell), 2)


def draw_thoughts(screen, env, scores, font):
    # how much the agent likes each move: blue number = tower, orange = wall (100 = its choice)
    n = env.n_cells
    best = max(env.legal_actions(), key=lambda action: scores[action])
    for r in range(env.height):
        for c in range(env.width):
            tower, wall = scores[n + r * env.width + c], scores[r * env.width + c]
            if max(tower, wall) >= 0.02:
                color = (70, 140, 255) if tower >= wall else (255, 150, 50)
                pygame.draw.rect(screen, color, rect((r, c)), 3)
                screen.blit(font.render(str(int(100 * max(tower, wall))), True, (0, 0, 0)),
                            (c * CELL + 6, r * CELL + 4))
    if best == env.start_action:
        text = "next: START THE WAVE"
    else:
        text = f"start the wave: {int(100 * scores[env.start_action])}"
        pygame.draw.circle(screen, (255, 230, 0), center(((best % n) // env.width, best % env.width)),
                           CELL // 2 - 2, 3)
    screen.blit(font.render(text, True, (0, 0, 0)), (6, env.height * CELL - 22))


def draw_panel(screen, env, font, message, fps, paused):
    x = env.width * CELL
    pygame.draw.rect(screen, PANEL_COLOR, (x, 0, PANEL, screen.get_height()))
    lines = [f"wave {min(env.wave + 1, len(env.waves))} / {len(env.waves)}",
             f"lives {env.lives}", f"gold {env.gold}", f"kills {env.kills}",
             f"score {env.score:.0f}", "", "next wave:"]
    mix = wave_mix(env.waves, env.wave)
    for kind in mix:
        if mix[kind] > 0 and not env.done:
            lines.append(f"  {mix[kind]} x {kind}")
    lines += [""] + message.split("\n")
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, TEXT), (x + 16, 14 + 24 * i))
    bottom = ["up/down: speed  P: pause  T: AI", f"speed {fps}" + ("   PAUSED" if paused else "")]
    for i, line in enumerate(bottom):
        screen.blit(font.render(line, True, (170, 170, 170)), (x + 16, screen.get_height() - 50 + 22 * i))
    if env.done:
        label = font.render("YOU WON!" if env.won else "LOST", True, (255, 230, 0) if env.won else (255, 80, 80))
        screen.blit(label, (x + 16, screen.get_height() - 80))
