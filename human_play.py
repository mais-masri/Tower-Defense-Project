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
    view = GameView(env, title="Tower defense - your turn", theme=args.theme)
    env.on_tick = view.on_tick
    view.message = HELP
    coach = None
    if args.coach is not None:
        coach = load_agent("ppo", env, args.coach)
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

    if env.done:
        result = "YOU WON!"
        if not env.won:
            result = "game over"
        print(f"{result} waves {env.wave}, lives {env.lives}, score {env.score:.0f}")
        save_score(args.name, env)
        view.message = result + "\nclose the window"
        while not view.closed:
            view.draw()
            view.events()
            view.clock.tick(20)


if __name__ == "__main__":
    main()
