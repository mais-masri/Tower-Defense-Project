# The experiments for run_experiments.py: name -> the options for train.py.
# Every experiment runs once per seed; "{seed}" in an option is replaced by the seed.

SEEDS = [0, 1, 2]

# the slowest ones come first so the workers stay busy until the end
EXPERIMENTS = {
    # 2. a new random map every game, tested on other random maps and on "unseen"
    "dqn_random": ["--agent", "dqn", "--map", "random", "--episodes", "10000",
                   "--extra-tests", "unseen", "open"],
    # the same DQN with 3 times more games (trained on a graphics card)
    "dqn_random_long": ["--agent", "dqn", "--map", "random", "--episodes", "30000",
                        "--extra-tests", "unseen", "open"],
    "ppo_random": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                   "--extra-tests", "unseen", "open"],
    # the same PPO with as many games as the long DQN, for an equal comparison
    "ppo_random_long": ["--agent", "ppo", "--map", "random", "--episodes", "30000",
                        "--extra-tests", "unseen", "open"],
    # 1. one fixed map where the greedy strategy loses
    "dqn_open": ["--agent", "dqn", "--map", "open", "--episodes", "3000"],
    "ppo_open": ["--agent", "ppo", "--map", "open", "--episodes", "3000"],
    "approxq_open": ["--agent", "approxq", "--map", "open", "--episodes", "1000"],
    # 3. trained on the unseen map itself, to compare with the random map agents
    "dqn_unseen": ["--agent", "dqn", "--map", "unseen", "--episodes", "3000"],
    "ppo_unseen": ["--agent", "ppo", "--map", "unseen", "--episodes", "3000"],
    "approxq_random": ["--agent", "approxq", "--map", "random", "--episodes", "1000",
                       "--extra-tests", "unseen", "open"],
    # 5. hard mode: a new random mix of enemies every game, so nothing can be memorized
    "ppo_random_waves": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                         "--random-waves", "--extra-tests", "open", "unseen"],
    "dqn_open_waves": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                       "--random-waves"],
    "ppo_open_waves": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                       "--random-waves"],
    # 8. hard mode with a much bigger budget (on a graphics card). The PPO trained with
    # fixed waves already beats greedy in hard mode, so the first one starts from it
    # and only learns to adapt to the waves; the second one learns from zero, 10 times
    # longer than ppo_random_waves. Bigger rollouts, because the reward is noisy.
    "ppo_random_waves_finetune": ["--agent", "ppo", "--map", "random", "--episodes", "60000",
                                  "--random-waves",
                                  "--init-model", "models/experiments/ppo_random_long_seed{seed}.pt",
                                  "--lr", "1e-4", "--rollout-steps", "4096",
                                  "--checkpoint-every", "5000", "--extra-tests", "open", "unseen"],
    "ppo_random_waves_long": ["--agent", "ppo", "--map", "random", "--episodes", "100000",
                              "--random-waves", "--rollout-steps", "4096",
                              "--checkpoint-every", "5000", "--extra-tests", "open", "unseen"],
    # 6. hard mode again, but the agent also sees all the waves still to come
    "ppo_random_seen": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                        "--see-waves", "--extra-tests", "open", "unseen"],
    "dqn_open_seen": ["--agent", "dqn", "--map", "open", "--episodes", "3000", "--see-waves"],
    "ppo_open_seen": ["--agent", "ppo", "--map", "open", "--episodes", "3000", "--see-waves"],
    # 4. ablations on the open map
    "dqn_open_small": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                       "--small-dqn"],
    "dqn_open_no_double": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                           "--no-double"],
    "ppo_open_no_path": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                         "--hide", "path", "distance"],
    "ppo_open_no_coverage": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                             "--hide", "coverage"],
}

# the long runs of result 8, for a server with a graphics card:
#   python run_experiments.py --gpu --workers 6
#   python run_evaluations.py --gpu --workers 9
GPU_EXPERIMENTS = ["ppo_random_waves_finetune", "ppo_random_waves_long"]
