# Runs every test in results/evaluations.json again: the baselines and the planner on
# the trained models. Needs the trained models of run_experiments.py. The planner runs
# are slow (hours on a CPU).
#   python run_evaluations.py
#   python run_evaluations.py --only greedy "planner hard seed0" --workers 4

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from experiment_list import SEEDS

M = "models/experiments/"
ALL_MAPS = ["open", "rocks", "unseen", "random"]


def evaluation_list():
    # label -> the options for evaluate.py
    tests = {}
    tests["random"] = ["--agent", "random", "--maps"] + ALL_MAPS
    tests["greedy"] = ["--agent", "greedy", "--maps"] + ALL_MAPS
    tests["random (random waves)"] = ["--agent", "random", "--random-waves", "--maps"] + ALL_MAPS
    tests["greedy (random waves)"] = ["--agent", "greedy", "--random-waves", "--maps"] + ALL_MAPS
    tests["greedy (test seed 2000)"] = [
        "--agent", "greedy", "--maps", "random", "--test-seed", "2000"]
    for seed in SEEDS:
        s = str(seed)
        # result 5: the planner on PPO from random maps, fixed waves
        tests["planner_ppo_random_seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_seed" + s + ".pt",
            "--maps", "open", "unseen", "random"]
        # the same, but the planner tries more moves than the usual 3
        for candidates in ["5", "10"]:
            tests["planner_ppo_random_seed" + s + "_candidates" + candidates] = [
                "--agent", "planner", "--model", M + "ppo_random_seed" + s + ".pt",
                "--candidates", candidates, "--maps", "open", "unseen", "random"]
        # result 5 again on 100 other random maps (the settings were chosen on the first 100)
        new_maps = ["--maps", "random", "--test-seed", "2000"]
        model = M + "ppo_random_seed" + s + ".pt"
        tests["ppo_random_seed" + s + " (test seed 2000)"] = [
            "--agent", "ppo", "--model", model] + new_maps
        for candidates in ["3", "5", "10"]:
            name = "planner_ppo_random_seed" + s
            if candidates != "3":
                name += "_candidates" + candidates
            tests[name + " (test seed 2000)"] = [
                "--agent", "planner", "--model", model, "--candidates", candidates] + new_maps
        # the PPO with 3 times more training, alone on the other maps and with the planner
        model = M + "ppo_random_long_seed" + s + ".pt"
        tests["ppo_random_long_seed" + s + " (test seed 2000)"] = [
            "--agent", "ppo", "--model", model] + new_maps
        name = "planner_ppo_random_long_seed" + s + "_candidates10"
        planner = ["--agent", "planner", "--model", model, "--candidates", "10"]
        tests[name] = planner + ["--maps", "open", "unseen", "random"]
        tests[name + " (test seed 2000)"] = planner + new_maps
        # the planner on approximate Q-learning instead of PPO, on both sets of maps
        name = "planner_approxq_random_seed" + s + "_candidates10"
        planner = ["--agent", "planner", "--base", "approxq", "--candidates", "10",
                   "--model", M + "approxq_random_seed" + s + ".json"]
        tests[name] = planner + ["--maps", "open", "unseen", "random"]
        tests[name + " (test seed 2000)"] = planner + new_maps
        tests["approxq_random_seed" + s + " (test seed 2000)"] = [
            "--agent", "approxq", "--model", M + "approxq_random_seed" + s + ".json"] + new_maps
        # result 6: the planner on PPO trained in hard mode from scratch
        tests["planner hard seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_waves_seed" + s + ".pt",
            "--random-waves", "--maps", "random", "open"]
    tests.update(hard_mode_list())
    return tests


def hard_mode_list():
    # result 8: hard mode with the PPO trained longer. The 30,000 game PPO (fixed waves)
    # needs no new training; the other two come from run_experiments.py on a graphics card
    tests = {}
    waves = ["--random-waves", "--maps", "random", "open", "unseen"]
    for seed in SEEDS:
        s = str(seed)
        for model in ["ppo_random_long", "ppo_random_waves_finetune", "ppo_random_waves_long"]:
            path = M + model + "_seed" + s + ".pt"
            tests[model + "_seed" + s + " (random waves)"] = [
                "--agent", "ppo", "--model", path] + waves
            planner = ["--agent", "planner", "--model", path, "--candidates", "10"]
            name = "planner_" + model + "_seed" + s
            tests[name + "_candidates10 (random waves)"] = planner + waves
            # 4 imagined futures per move, the move that is best on average
            tests[name + "_rollouts4_candidates10 (random waves)"] = (
                planner + ["--rollouts", "4"] + waves)
    return tests


def gpu_list():
    # every test of the models that run_experiments.py --gpu trains
    labels = []
    for label in hard_mode_list():
        if "ppo_random_long_seed" not in label:  # those models exist already
            labels.append(label)
    return labels


def run_test(label, options):
    name = label
    for ending in [" (random waves)", " (test seed 2000)"]:  # evaluate.py adds these itself
        if name.endswith(ending):
            name = name[:-len(ending)]
    command = [sys.executable, "evaluate.py", "--label", name] + options
    print("start", label, flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        print("FAILED", label, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="labels to run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--hard-mode", action="store_true",
                        help="only the hard mode tests of the 30,000 game PPO (no new training)")
    parser.add_argument("--gpu", action="store_true",
                        help="only the tests of the models from run_experiments.py --gpu")
    args = parser.parse_args()

    tests = evaluation_list()
    labels = list(tests)
    if args.only is not None:
        labels = args.only
    elif args.hard_mode:
        labels = [label for label in hard_mode_list() if "ppo_random_long_seed" in label]
    elif args.gpu:
        labels = gpu_list()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for label in labels:
            pool.submit(run_test, label, tests[label])
    print("all done, the results are in results/evaluations.json")


if __name__ == "__main__":
    main()
