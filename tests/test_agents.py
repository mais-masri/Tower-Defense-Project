# Tests for the baselines and the features of approximate Q-learning.
# The networks, DQN and PPO are in test_networks.py.
#   python -m unittest -v

import unittest

from agents.approx_q import ApproxQAgent
from agents.baselines import GreedyAgent, RandomAgent
from agents.features import FEATURE_NAMES, all_features, readiness
from td.enemies import WAVES
from td.env import TowerDefenseEnv
from td.legal import TOWER


class TestBaselines(unittest.TestCase):
    def test_agents_pick_legal_actions(self):
        env = TowerDefenseEnv("rocks", seed=0)
        for agent in [RandomAgent(), GreedyAgent()]:
            for i in range(10):
                self.assertTrue(env.legal_mask()[agent.act(env)])

    def test_greedy_builds_a_tower_first(self):
        env = TowerDefenseEnv("open")
        kind, cell = env.decode(GreedyAgent().act(env))
        self.assertEqual(kind, TOWER)


class TestFeatures(unittest.TestCase):
    def test_every_legal_action_has_features(self):
        env = TowerDefenseEnv("open")
        features = all_features(env)
        self.assertEqual(sorted(features), env.legal_actions())

    def test_readiness(self):
        self.assertEqual(readiness(0.0, WAVES, 0), 0.0)
        self.assertEqual(readiness(1000.0, WAVES, 0), 1.0)

    def test_features_are_not_shared_between_two_games(self):
        # both games are at version 1, but the boards are different
        agent = ApproxQAgent()
        first = agent.features(TowerDefenseEnv("open"))
        second = agent.features(TowerDefenseEnv("rocks"))
        self.assertNotEqual(sorted(first), sorted(second))

    def test_q_learning_update_moves_towards_the_target(self):
        env = TowerDefenseEnv("open")
        agent = ApproxQAgent(warmup=1)
        features = agent.features(env)[env.start_action]
        agent.update(features, 10.0, env, True)
        self.assertGreater(agent.q_value(features), 0.0)

    def test_q_learning_target_weights_wait(self):
        env = TowerDefenseEnv("open")
        agent = ApproxQAgent(warmup=1, target_every=2)
        features = agent.features(env)[env.start_action]
        agent.update(features, 10.0, env, True)
        self.assertEqual(abs(agent.target_w).sum(), 0.0)
        agent.update(features, 10.0, env, True)
        self.assertEqual(agent.target_w.tolist(), agent.w.tolist())

    def test_every_feature_has_a_weight(self):
        for row in all_features(TowerDefenseEnv("open")).values():
            self.assertLessEqual(set(row), set(FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
