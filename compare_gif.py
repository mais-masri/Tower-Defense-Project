# Two agents play the same random map side by side, recorded as a gif (for the README).
#   python compare_gif.py --model models/experiments/ppo_random_seed0.pt --game 2
# Left: greedy. Right: the planner on the given PPO model. The map is one of the 100 test
# maps of evaluate.py (--game 1 = the first one). Both sides always show the same wave:
# the side that finishes a wave first waits for the other one.

import argparse
import os
import random

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame
from PIL import Image

from agents.loading import load_agent
from graphics.simple import CELL, ENEMY_COLORS, draw_board, draw_wave
from td.env import TowerDefenseEnv
from td.legal import START

HEADER = 84
GAP = 24
BACKGROUND, WHITE, GRAY = (30, 32, 40), (240, 240, 240), (170, 175, 185)
GREEN, RED = (110, 220, 120), (255, 110, 100)


class Side:
    # plays one agent and keeps its pictures, one list per phase (building, wave, ...)
    def __init__(self, title, env, agent, every):
        self.title = title
        self.env = env
        self.agent = agent
        self.every = every
        self.ticks = 0
        self.phases = []
        self.big = pygame.font.SysFont(None, 40)
        self.small = pygame.font.SysFont(None, 30)
        self.letters = pygame.font.SysFont(None, 24)

    def picture(self, wave, enemies=None, shots=None):
        env = self.env
        width, height = env.width * CELL, env.height * CELL
        board = pygame.Surface((width, height))
        draw_board(board, env, self.letters)
        if enemies is not None:
            draw_wave(board, env, enemies, shots, 0.0)
        screen = pygame.Surface((width, HEADER + height))
        screen.fill(BACKGROUND)
        screen.blit(board, (0, HEADER))
        screen.blit(self.big.render(self.title, True, WHITE), (4, 8))
        status = f"wave {wave} / {len(env.waves)}     lives {env.lives}     towers {len(env.towers)}"
        screen.blit(self.small.render(status, True, GRAY), (4, 48))
        if env.done:
            text, color = "WON", GREEN
            if not env.won:
                text, color = f"LOST in wave {env.wave}", RED
            label = self.big.render(text, True, color)
            screen.blit(label, (width - label.get_width() - 4, 8))
        return screen

    def on_tick(self, enemies, shots):
        self.ticks += 1
        if self.ticks % self.every == 0:
            self.phases[-1].append(self.picture(self.env.wave + 1, enemies, shots))

    def play(self):
        env = self.env
        env.on_tick = self.on_tick
        obs = env.get_observation()
        self.phases.append([self.picture(1)])
        while not env.done:
            action = self.agent.act(env, obs, greedy=True)
            kind, cell = env.decode(action)
            if kind == START:
                self.phases.append([])
            obs, reward, done, info = env.step(action)
            if kind == START:
                # the result of the wave, then the next building phase starts
                self.phases.append([self.picture(min(env.wave + 1, len(env.waves)))])
                if env.done:
                    self.phases[-1] = [self.picture(env.wave)]
            else:
                self.phases[-1].append(self.picture(env.wave + 1))


def side_by_side(left, right):
    # fills up the shorter side of every phase with its last picture
    pairs = []
    last = [left.phases[0][0], right.phases[0][0]]
    for i in range(max(len(left.phases), len(right.phases))):
        parts = []
        for side in (left, right):
            parts.append(side.phases[i] if i < len(side.phases) else [])
        for j in range(max(len(parts[0]), len(parts[1]))):
            for k in range(2):
                if j < len(parts[k]):
                    last[k] = parts[k][j]
            pairs.append((last[0], last[1]))
    return pairs


def to_image(pair, width):
    w, h = pair[0].get_size()
    screen = pygame.Surface((2 * w + 3 * GAP, h + GAP))
    screen.fill(BACKGROUND)
    screen.blit(pair[0], (GAP, 0))
    screen.blit(pair[1], (2 * GAP + w, 0))
    image = Image.frombytes("RGB", screen.get_size(), pygame.image.tobytes(screen, "RGB"))
    return image.resize((width, image.height * width // image.width), Image.LANCZOS)


def new_game(game):
    # the same maps in the same order as evaluate.py
    env = TowerDefenseEnv("random", seed=1000)
    for i in range(game):
        env.reset()
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="the PPO model under the planner")
    parser.add_argument("--game", type=int, default=1, help="which test map, 1 to 100")
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--every", type=int, default=2, help="keep every Nth tick of a wave")
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--out", default="results/greedy_vs_planner.gif")
    args = parser.parse_args()

    random.seed(0)
    pygame.init()
    env = new_game(args.game)
    left = Side("Greedy rule", env, load_agent("greedy", env), args.every)
    env = new_game(args.game)
    planner = load_agent("planner", env, args.model, candidates=args.candidates)
    right = Side("Planner (PPO + look-ahead)", env, planner, args.every)
    for side in (left, right):
        side.play()
        print(f"{side.title}: won {side.env.won}, waves {side.env.wave}, "
              f"lives {side.env.lives}, score {side.env.score:.0f}")

    # one set of colors for all pictures, so the gif is small and does not flicker. It is
    # made from 12 pictures of the whole game plus a stripe of every small color
    pairs = side_by_side(left, right)
    samples = []
    for i in range(12):
        samples.append(to_image(pairs[i * (len(pairs) - 1) // 11], args.width))
    stripes = list(ENEMY_COLORS.values()) + [GREEN, RED]
    height = samples[0].height
    sheet = Image.new("RGB", (args.width, 12 * height + 40 * len(stripes)))
    for i in range(12):
        sheet.paste(samples[i], (0, i * height))
    for i in range(len(stripes)):
        top = 12 * height + 40 * i
        sheet.paste(stripes[i], (0, top, args.width, top + 40))
    palette = sheet.quantize(255)
    frames = []
    for pair in pairs:
        frames.append(to_image(pair, args.width).quantize(palette=palette, dither=Image.Dither.NONE))
    durations = [80] * len(frames)
    durations[-1] = 4000  # time to read the result
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"saved {args.out}: {len(frames)} frames, {os.path.getsize(args.out) // 1024} KB")


if __name__ == "__main__":
    main()
