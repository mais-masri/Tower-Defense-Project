# Runs every experiment with 3 seeds, a few trainings at the same time.
# Runs that already finished are skipped, so it can be stopped and started again.
#   python run_experiments.py
#   python run_experiments.py --only ppo_open dqn_open --workers 4
# Afterwards: python summarize.py

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from experiment_list import EXPERIMENTS, GPU_EXPERIMENTS, SEEDS


def run_job(experiment, seed):
    name = f"experiments/{experiment}_seed{seed}"
    if os.path.exists("results/" + name + "_test.json"):
        print(f"skip  {name} (already done)", flush=True)
        return
    command = [sys.executable, "train.py"]
    for option in EXPERIMENTS[experiment]:
        command.append(option.replace("{seed}", str(seed)))
    command += ["--seed", str(seed), "--name", name, "--threads", "1"]
    print(f"start {name}", flush=True)
    start = time.time()
    with open("results/" + name + ".log", "w") as log_file:
        result = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT)
    minutes = (time.time() - start) / 60
    if result.returncode == 0:
        print(f"done  {name} in {minutes:.1f} min", flush=True)
    else:
        print(f"FAILED {name}, see results/{name}.log", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="experiment names to run")
    # 3 at a time: 6 used too much memory together with other programs
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--gpu", action="store_true",
                        help="only the long runs for a graphics card server (result 8)")
    args = parser.parse_args()

    names = list(EXPERIMENTS)
    if args.only is not None:
        names = args.only
    elif args.gpu:
        names = GPU_EXPERIMENTS
    os.makedirs("results/experiments", exist_ok=True)

    jobs = []
    for experiment in names:
        for seed in SEEDS:
            jobs.append((experiment, seed))
    print(f"{len(jobs)} runs, {args.workers} at a time")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for experiment, seed in jobs:
            pool.submit(run_job, experiment, seed)
    print("all done, now run: python summarize.py")


if __name__ == "__main__":
    main()
