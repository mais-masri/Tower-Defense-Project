# Record one game of an agent as a gif (for the README and the slides).
#   python make_gif.py --agent ppo --model models/ppo_open.pt --map open
# The window is drawn off screen, so nothing opens.

import argparse
import os
import random

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
from PIL import Image

from agents.loading import load_agent
from td.env import TowerDefenseEnv
from td.legal import START
from graphics.window import GameView


def grab(view, frames):
    data = pygame.image.tobytes(view.screen, "RGB")
    frames.append(Image.frombytes("RGB", view.screen.get_size(), data))


def save_gif(frames, out, duration=80):
    # one palette for all frames, and pixels that did not change are left see-through,
    # so only what moves is stored (a detailed theme like siege would be ~10 times bigger)
    w, h = frames[0].size
    picks = [frames[i] for i in sorted({0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1})]
    probe = Image.new("RGB", (w, h * len(picks)))
    for k, frame in enumerate(picks):
        probe.paste(frame, (0, h * k))
    palette = probe.quantize(colors=255, method=Image.Quantize.MEDIANCUT)    # colour 255 stays free
    colours = palette.getpalette()[:768]
    colours += [0] * (768 - len(colours))
    images, before = [], None
    for frame in frames:
        now = np.asarray(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        keep = now.copy()
        if before is not None:
            keep[now == before] = 255
        before = now
        image = Image.fromarray(keep.astype(np.uint8), "P")
        image.putpalette(colours)
        images.append(image)
    images[0].save(out, save_all=True, append_images=images[1:], duration=duration, loop=0,
                   transparency=255, disposal=1)


class Recorder:
    # called by the wave every tick, keeps a picture of every Nth tick
    def __init__(self, view, every):
        self.view = view
        self.every = every
        self.ticks = 0
        self.frames = []

    def on_tick(self, enemies, shots):
        self.ticks += 1
        if self.ticks % self.every == 0:
            self.view.draw(enemies, shots)
            grab(self.view, self.frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="greedy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--map", default="open")
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=3, help="keep every Nth tick of a wave")
    parser.add_argument("--candidates", type=int, default=3, help="planner: moves it tries")
    parser.add_argument("--rollouts", type=int, default=1, help="planner: imagined games per move")
    parser.add_argument("--label", default=None, help="the name shown in the window")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    env = TowerDefenseEnv(args.map, seed=1000 + args.seed, random_waves=args.random_waves)
    agent = load_agent(args.agent, env, args.model, rollouts=args.rollouts, candidates=args.candidates)
    label = args.label or args.agent
    view = GameView(env, fps=20)  # only shown in the panel, the gif is not timed by it
    recorder = Recorder(view, args.every)
    frames = recorder.frames
    env.on_tick = recorder.on_tick
    obs = env.reset()
    view.message = label
    view.draw()
    grab(view, frames)
    while not env.done:
        action = agent.act(env, obs, greedy=True)
        kind, cell = env.decode(action)
        obs, reward, done, info = env.step(action)
        if kind != START:
            view.draw()
            grab(view, frames)
    result = "won"
    if not env.won:
        result = "lost"
    view.message = f"{label}: {result}"
    for i in range(30):  # stay at the end for a moment (themes may still move: fireworks)
        view.draw()
        grab(view, frames)

    out = args.out
    if out is None:
        out = f"results/{args.agent}_{args.map}.gif"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_gif(frames, out)
    print(f"saved {out}: {len(frames)} frames, the agent {result}")


if __name__ == "__main__":
    main()
