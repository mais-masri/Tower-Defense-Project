# Creating agents by name, and loading trained ones.

import os

from agents.approx_q import ApproxQAgent
from agents.baselines import GreedyAgent, RandomAgent
from agents.dqn import DQNAgent
from agents.planner import PlannerAgent
from agents.ppo import PPOAgent

LEARNERS = ["approxq", "dqn", "ppo"]


def model_extension(kind):
    if kind == "approxq":
        return ".json"
    return ".pt"


def model_path(kind, map_name):
    return "models/" + kind + "_" + map_name + model_extension(kind)


def new_agent(kind, env, episodes, double_dqn=True, small_dqn=False, ppo_options=None):
    obs_shape = (env.n_channels, env.height, env.width)
    if kind == "approxq":
        # random moves fade out over the first 60% of the training
        return ApproxQAgent(eps_episodes=max(1, int(episodes * 0.6)))
    if kind == "dqn":
        if small_dqn:
            # the faster setting that turned out not to learn (kept as an ablation)
            return DQNAgent(obs_shape, env.n_actions, eps_episodes=max(1, int(episodes * 0.6)),
                            double_dqn=double_dqn, width=32, train_every=2)
        return DQNAgent(obs_shape, env.n_actions, eps_episodes=max(1, int(episodes * 0.6)),
                        double_dqn=double_dqn)
    if kind == "ppo":
        if ppo_options is None:
            ppo_options = {}
        return PPOAgent(obs_shape, env.n_actions, **ppo_options)
    raise ValueError("unknown learning agent: " + kind)


def load_agent(kind, env, path=None, rollouts=1, candidates=3, base="ppo"):
    if kind == "random":
        return RandomAgent()
    if kind == "greedy":
        return GreedyAgent()
    if kind == "planner":
        # plans on top of a trained agent (base = its kind), path = that agent's model
        return PlannerAgent(load_agent(base, env, path), base_kind=base,
                            candidates=candidates, rollouts=rollouts)
    if path is None:
        path = model_path(kind, env.map_name)
    if not os.path.exists(path):
        raise FileNotFoundError(path + " not found, train it first with train.py")
    agent = new_agent(kind, env, 1)
    agent.load(path)
    return agent
