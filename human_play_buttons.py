# Same as human_play.py, plus "New game" and "Close" buttons at the end of a game.
#   python human_play_buttons.py --map open --name ahmad
# (a separate file, human_play.py itself is unchanged)

# Play the game yourself.
#   python human_play.py --map open --name ahmad
#
# left click = wall (1 gold), right click = tower (4 gold), space = start the wave.
# During a wave: up / down arrow = faster / slower, P = pause.
# Your result is added to results/human_scores.csv, to compare with the agents.
# With --coach a trained PPO agent shows on the board where it would build.
#   python human_play.py --map open --coach models/experiments/ppo_random_seed0.pt

import argparse
import csv
import os

import pygame

from agents.loading import load_agent
from agents.scores import action_scores
from td.env import TowerDefenseEnv
from td.legal import TOWER, WALL
from graphics.window import GameView

HELP = "left click: wall (1)\nright click: tower (4)\nspace: start wave"


def save_score(name, env):
    os.makedirs("results", exist_ok=True)
    path = "results/human_scores.csv"
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["name", "map", "won", "waves", "lives", "kills", "score"])
        writer.writerow([name, env.map_name, int(env.won), env.wave, env.lives,
                         env.kills, env.score])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="open")
    parser.add_argument("--name", default="player")
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--seed", type=int, default=None, help="for --map random")
    parser.add_argument("--coach", default=None, help="a PPO model that gives hints")
    parser.add_argument("--theme", default=None,
                        choices=["medieval", "classic", "simple", "fantasy", "museum", "siege", "siege_sunset"],
                        help="the look of the game (default: siege)")
    args = parser.parse_args()

    env = TowerDefenseEnv(args.map, seed=args.seed, random_waves=args.random_waves)
    try:
        view = GameView(env, title="Tower defense - your turn", theme=args.theme)
    except TypeError:  # an older version of the project, its window has no themes
        view = GameView(env, title="Tower defense - your turn")
    coach = None
    if args.coach is not None:
        coach = load_agent("ppo", env, args.coach)
    while not view.closed:
        env.on_tick = view.on_tick
        play_game(env, view, coach)
        if view.closed or not env.done:
            break
        result = "YOU WON!" if env.won else "game over"
        print(f"{result} waves {env.wave}, lives {env.lives}, score {env.score:.0f}")
        save_score(args.name, env)
        view.message = result + "\n\nuse the buttons below"
        if not end_screen(view):
            break
        # a new game in the same window
        env = TowerDefenseEnv(args.map, seed=args.seed, random_waves=args.random_waves)
        view.env = env
        view.message = HELP
        view.thoughts = None
    view.close()


def play_game(env, view, coach):
    view.message = HELP
    coach_saw = -1
    hover = None
    while not view.closed and not env.done:
        for event in view.events():
            if env.done:  # the last wave ended, ignore the rest of the clicks
                break
            if event.type == pygame.MOUSEMOTION:
                hover = view.cell_at(event.pos)
            if event.type == pygame.MOUSEBUTTONDOWN:
                cell = view.cell_at(event.pos)
                if cell is None:
                    continue
                kind = WALL
                if event.button == 3:
                    kind = TOWER
                action = env.encode(kind, cell)
                if env.legal_mask()[action]:
                    env.step(action)
                    view.message = HELP
                else:
                    view.message = HELP + "\n\ncan't build there"
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                obs, reward, done, info = env.step(env.start_action)
                view.message = (HELP + f"\n\nlast wave: {info['wave kills']} killed,"
                                f"\n{info['wave lives lost']} lives lost")
        if coach is not None and coach_saw != env.version:
            # the coach looks again after every change to the board
            view.thoughts = action_scores(coach, "ppo", env, env.get_observation())
            coach_saw = env.version
        tower_hover = None
        if hover is not None and env.is_free(hover):
            tower_hover = hover
        view.draw(hover=tower_hover)
        view.clock.tick(30)


def end_screen(view):
    # two buttons after the game: True = play again, False = close the window
    width, height = view.screen.get_size()
    font = pygame.font.SysFont(None, 26)
    # two small buttons in the side panel, above the "keep has fallen" text
    panel = getattr(view.look, "PANEL", 300)
    gap = 12
    bw, bh = min(150, (panel - 3 * gap) // 2), 40
    left = width - panel + (panel - 2 * bw - gap) // 2
    top = height - 150
    again = pygame.Rect(left, top, bw, bh)
    quit_button = pygame.Rect(left + bw + gap, top, bw, bh)
    real_flip = pygame.display.flip
    while not view.closed:
        mouse = pygame.mouse.get_pos()
        pygame.display.flip = lambda: None  # draw the board and the buttons as one frame
        try:
            view.draw()
        finally:
            pygame.display.flip = real_flip
        for rect, text, color in ((again, "New game (N)", (46, 125, 50)),
                                  (quit_button, "Close (Esc)", (160, 50, 50))):
            shown = tuple(min(255, c + 30) for c in color) if rect.collidepoint(mouse) else color
            pygame.draw.rect(view.screen, shown, rect, border_radius=8)
            pygame.draw.rect(view.screen, (255, 255, 255), rect, 2, border_radius=8)
            label = font.render(text, True, (255, 255, 255))
            view.screen.blit(label, label.get_rect(center=rect.center))
        real_flip()
        for event in view.events():
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if again.collidepoint(event.pos):
                    return True
                if quit_button.collidepoint(event.pos):
                    return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n:
                    return True
                if event.key == pygame.K_ESCAPE:
                    return False
        view.clock.tick(20)
    return False


if __name__ == "__main__":
    main()
