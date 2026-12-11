# Test any agent on any maps, without random moves.
#   python evaluate.py --agent greedy --maps open rocks unseen random
#   python evaluate.py --agent dqn --model models/dqn_random.pt --maps unseen random
# The results are added to results/evaluations.json.

import argparse
import json
import os
import random
import time

from agents.loading import LEARNERS, load_agent
from agents.training import evaluate
from td.env import TowerDefenseEnv


def save_result(key, result):
    path = "results/evaluations.json"
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    results[key] = result
    os.makedirs("results", exist_ok=True)
    # several evaluations can run at the same time: write a new file, then swap it in,
    # so nobody ever reads a half written file
    temp = path + "." + str(os.getpid())
    with open(temp, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    for attempt in range(50):
        try:
            os.replace(temp, path)
            return
        except PermissionError:  # Windows: someone is reading it right now
            time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="greedy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--maps", nargs="*", default=["open", "rocks", "unseen", "random"])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--see-waves", action="store_true", help="for models trained with it")
    parser.add_argument("--label", default=None, help="name in the results file")
    parser.add_argument("--rollouts", type=int, default=1, help="planner: games per action")
    parser.add_argument("--candidates", type=int, default=3,
                        help="planner: how many moves it tries before every move")
    parser.add_argument("--base", choices=LEARNERS, default="ppo",
                        help="planner: which kind of agent --model is")
    parser.add_argument("--test-seed", type=int, default=1000,
                        help="another number = other random maps and waves")
    args = parser.parse_args()

    label = args.label
    if label is None:
        label = args.agent
        if args.model is not None:
            label = os.path.splitext(os.path.basename(args.model))[0]
            if args.agent == "planner":  # not the same name as the model alone
                label = "planner_" + label
                if args.rollouts > 1:
                    label += "_rollouts" + str(args.rollouts)
                if args.candidates != 3:
                    label += "_candidates" + str(args.candidates)
    if args.see_waves:
        args.random_waves = True
    if args.random_waves:
        label += " (random waves)"
    if args.test_seed != 1000:
        label += " (test seed " + str(args.test_seed) + ")"
    for map_name in args.maps:
        random.seed(0)
        # the same test maps (and waves) for every agent
        env = TowerDefenseEnv(map_name, seed=args.test_seed, random_waves=args.random_waves,
                              see_waves=args.see_waves)
        agent = load_agent(args.agent, env, args.model, args.rollouts, args.candidates,
                           args.base)
        result = evaluate(env, agent, args.games)
        print(f"{label:28s} {map_name:7s} wins {result['win_rate']:4.0%}  "
              f"score {result['score']:6.1f}  waves {result['waves']:3.1f}  "
              f"lives {result['lives']:4.1f}", flush=True)
        save_result(label + " on " + map_name, result)


if __name__ == "__main__":
    main()
