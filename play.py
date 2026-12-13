# Watch an agent play.
#   python play.py --agent greedy --map open
#   python play.py --agent random --map random --games 3
#   python play.py --agent ppo --model models/experiments/ppo_random_seed0.pt --thoughts
#   python play.py --agent planner --model models/experiments/ppo_random_seed0.pt --map random
# --thoughts shows where the agent wants to build before every move.
# Keys: up / down arrow = faster / slower, P = pause, T = thoughts on / off.

import argparse
import random

from agents.loading import load_agent
from agents.scores import agent_thoughts
from td.env import TowerDefenseEnv
from td.legal import START
from graphics.window import GameView


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="greedy")
    parser.add_argument("--map", default="open")
    parser.add_argument("--model", default=None, help="path of a saved model")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--thoughts", action="store_true", help="show what the agent thinks")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--see-waves", action="store_true", help="for models trained with it")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--theme", default=None,
                        choices=["medieval", "classic", "simple", "fantasy", "museum", "siege", "siege_sunset"],
                        help="the look of the game (default: siege)")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
    random_waves = args.random_waves or args.see_waves
    env = TowerDefenseEnv(args.map, seed=args.seed, random_waves=random_waves,
                          see_waves=args.see_waves)
    agent = load_agent(args.agent, env, args.model)
    view = GameView(env, fps=args.fps, title="Tower defense - " + args.agent, theme=args.theme)
    env.on_tick = view.on_tick

    for game in range(1, args.games + 1):
        obs = env.reset()
        view.message = f"game {game}: building"
        view.draw()
        view.wait(500)
        while not env.done and not view.closed:
            if args.thoughts:
                view.thoughts = agent_thoughts(agent, args.agent, env, obs)
                view.draw()
                view.events()
                view.wait(700)  # time to look at what it thinks
            action = agent.act(env, obs, greedy=True)
            kind, cell = env.decode(action)
            if kind == START:
                view.message = f"game {game}: wave {env.wave + 1}"
            obs, reward, done, info = env.step(action)
            view.draw()
            view.events()
            if kind != START:
                view.wait(150)  # slow enough to see each placement
        if view.closed:
            return
        result = "won"
        if not env.won:
            result = "lost"
        print(f"game {game}: {result}, waves {env.wave}, lives {env.lives}, score {env.score:.0f}")
        view.message = f"game {game}: {result}"
        view.linger(2500)
    view.close()


if __name__ == "__main__":
    main()
