# Checks that an agent really learns from the reward: after training on a
# small map it must play clearly better than before training. Takes about a minute.
#   python -m unittest tests.test_learning -v

import random
import unittest

import numpy as np

from agents.approx_q import ApproxQAgent
from agents.training import evaluate, run_episode
from td.env import TowerDefenseEnv

SMALL = """
........
........
S......B
........
........
"""


class TestLearning(unittest.TestCase):
    def test_approximate_q_learning_improves(self):
        for seed in range(3):
            random.seed(seed)
            np.random.seed(seed)  # the replay batches
            env = TowerDefenseEnv(SMALL, seed=seed)
            agent = ApproxQAgent(eps_episodes=360)
            # untrained, every action has Q = 0, so it starts the wave without building
            before = evaluate(env, agent, 1)["score"]
            for episode in range(600):
                run_episode(env, agent, "approxq")
            after = evaluate(env, agent, 1)["score"]
            self.assertGreater(after, before + 10)


if __name__ == "__main__":
    unittest.main()
