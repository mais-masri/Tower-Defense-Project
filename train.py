# Train one agent.
#   python train.py --agent approxq --map open --episodes 1000
#   python train.py --agent ppo --map open --name experiments/ppo_open_seed0
# Saves the model in models/, the training log and the test result in results/.

import argparse
import csv
import json
import os
import random

import numpy as np
import torch

from agents.loading import LEARNERS, model_extension, new_agent
from agents.training import evaluate, print_progress, run_episode
from td.env import TowerDefenseEnv
from td.observation import CHANNEL_NAMES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=LEARNERS, default="approxq")
    parser.add_argument("--map", default="open", help="open, rocks, unseen, random or a file")
    parser.add_argument("--test-map", default=None, help="map for the final test (default: --map)")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--name", default=None, help="run name, used for the output files")
    parser.add_argument("--test-games", type=int, default=100)
    parser.add_argument("--extra-tests", nargs="*", default=[],
                        help="more maps to test on at the end (generalization)")
    parser.add_argument("--no-double", action="store_true", help="DQN without double DQN")
    parser.add_argument("--small-dqn", action="store_true", help="DQN with a smaller network")
    parser.add_argument("--hide", nargs="*", default=[], choices=CHANNEL_NAMES,
                        help="observation grids to leave out (ablation)")
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--see-waves", action="store_true",
                        help="random waves, and the agent sees all the waves to come")
    parser.add_argument("--threads", type=int, default=None, help="cpu threads for torch")
    parser.add_argument("--init-model", default=None,
                        help="start from this trained model (same agent kind) instead of from zero")
    parser.add_argument("--lr", type=float, default=None, help="PPO: learning rate (default 3e-4)")
    parser.add_argument("--rollout-steps", type=int, default=None,
                        help="PPO: moves per update (default 1024); more = less noisy updates")
    parser.add_argument("--entropy-coef", type=float, default=None,
                        help="PPO: bonus for trying moves (default 0.01)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="save the model every N games, so a long run is not lost")
    return parser.parse_args()


def make_env(map_name, seed, args):
    hidden = []
    for channel in args.hide:
        hidden.append(CHANNEL_NAMES.index(channel))
    return TowerDefenseEnv(map_name, seed=seed, hidden_channels=hidden,
                           random_waves=args.random_waves, see_waves=args.see_waves)


def main():
    args = parse_args()
    name = args.name
    if name is None:
        name = args.agent + "_" + args.map
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    if args.see_waves:
        args.random_waves = True
    env = make_env(args.map, args.seed, args)
    ppo_options = {}
    if args.lr is not None:
        ppo_options["lr"] = args.lr
    if args.rollout_steps is not None:
        ppo_options["rollout_steps"] = args.rollout_steps
    if args.entropy_coef is not None:
        ppo_options["entropy_coef"] = args.entropy_coef
    if ppo_options and args.agent != "ppo":
        raise SystemExit("--lr, --rollout-steps and --entropy-coef are only for PPO")
    agent = new_agent(args.agent, env, args.episodes, double_dqn=not args.no_double,
                      small_dqn=args.small_dqn, ppo_options=ppo_options)
    if args.init_model is not None:
        # fine-tuning: e.g. a PPO trained with fixed waves, trained on in hard mode
        agent.load(args.init_model)
        print("starting from", args.init_model)
    model_file = "models/" + name + model_extension(args.agent)
    os.makedirs(os.path.dirname(model_file), exist_ok=True)
    test_map = args.test_map  # random maps are tested on other maps than in training
    if test_map is None:
        test_map = args.map

    log = []
    for episode in range(1, args.episodes + 1):
        score, won, waves = run_episode(env, agent, args.agent)
        log.append((episode, score, int(won), waves))
        if episode % 50 == 0:
            print_progress(log, agent, args.agent)
        if args.checkpoint_every > 0 and episode % args.checkpoint_every == 0:
            agent.save(model_file)

    agent.save(model_file)
    print("saved model to", model_file)
    os.makedirs(os.path.dirname("results/" + name), exist_ok=True)
    with open("results/" + name + ".csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "score", "won", "waves"])
        for row in log:
            writer.writerow(row)

    test_env = make_env(test_map, 1000, args)
    result = evaluate(test_env, agent, args.test_games)
    print(f"test on {test_map}: wins {result['win_rate']:.0%}, score {result['score']:.1f}, "
          f"waves {result['waves']:.1f}, lives {result['lives']:.1f}")
    result["seed"] = args.seed
    result["episodes"] = args.episodes
    result["test_map"] = test_map
    for map_name in args.extra_tests:
        extra_env = make_env(map_name, 1000, args)
        extra = evaluate(extra_env, agent, args.test_games)
        print(f"test on {map_name}: wins {extra['win_rate']:.0%}, score {extra['score']:.1f}")
        result["on " + map_name] = extra
    with open("results/" + name + "_test.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
