# Tests for the action scores (what the agent thinks) and the planner.
#   python -m unittest tests.test_planning -v

import unittest

from agents.approx_q import ApproxQAgent
from agents.baselines import GreedyAgent
from agents.planner import PlannerAgent
from agents.ppo import PPOAgent
from agents.scores import action_scores, best_actions
from td.env import TowerDefenseEnv

SMALL = """
......
S....B
......
"""


class WatchedPlanner(PlannerAgent):
    # remembers the waves of every game it plays in its head
    def __init__(self, base, candidates, rollouts=1):
        PlannerAgent.__init__(self, base, candidates=candidates, rollouts=rollouts)
        self.seen = []

    def finish_game(self, game):
        self.seen.append(list(game.waves))
        return 0.0


class TestScores(unittest.TestCase):
    def test_best_action_gets_one_and_illegal_ones_zero(self):
        env = TowerDefenseEnv("open")
        scores = action_scores(GreedyAgent(), "greedy", env, env.get_observation())
        mask = env.legal_mask()
        highest = 0.0
        for action in range(env.n_actions):
            if not mask[action]:
                self.assertEqual(scores[action], 0.0)
            highest = max(highest, scores[action])
        self.assertEqual(highest, 1.0)

    def test_best_actions_are_sorted(self):
        scores = [0.1, 0.9, 0.5, 0.7]
        self.assertEqual(best_actions(scores, [0, 1, 2, 3], 3), [1, 3, 2])


class TestPlanner(unittest.TestCase):
    def test_planner_picks_a_legal_move_and_leaves_the_game_alone(self):
        env = TowerDefenseEnv(SMALL)
        shape = (env.n_channels, env.height, env.width)
        planner = PlannerAgent(PPOAgent(shape, env.n_actions), "ppo", candidates=2)
        obs = env.reset()
        version = env.version
        action = planner.act(env, obs)
        self.assertTrue(env.legal_mask()[action])
        # the planner plays in copies, the real game must not change
        self.assertEqual(env.version, version)
        self.assertEqual(env.wave, 0)

    def test_planner_works_on_q_learning(self):
        env = TowerDefenseEnv(SMALL)
        base = ApproxQAgent()
        base.w[:] = 0.1
        # with one candidate the planner can only do what Q-learning does itself
        planner = PlannerAgent(base, "approxq", candidates=1)
        obs = env.get_observation()
        self.assertEqual(planner.act(env, obs), base.act(env, obs, greedy=True))
        planner = PlannerAgent(base, "approxq", candidates=3)
        self.assertTrue(env.legal_mask()[planner.act(env, obs)])

    def test_planner_does_not_know_the_future_waves(self):
        env = TowerDefenseEnv(SMALL, seed=0, random_waves=True)
        shape = (env.n_channels, env.height, env.width)
        planner = WatchedPlanner(PPOAgent(shape, env.n_actions), candidates=2)
        planner.act(env, env.get_observation())
        self.assertEqual(len(planner.seen), 2)
        for waves in planner.seen:
            self.assertEqual(waves[0], env.waves[0])        # the next wave is shown
            self.assertNotEqual(waves[1:], env.waves[1:])   # the rest is drawn again

    def test_several_rollouts_use_the_same_futures_for_every_action(self):
        env = TowerDefenseEnv(SMALL, seed=0, random_waves=True)
        shape = (env.n_channels, env.height, env.width)
        planner = WatchedPlanner(PPOAgent(shape, env.n_actions), candidates=2, rollouts=3)
        planner.act(env, env.get_observation())
        self.assertEqual(len(planner.seen), 6)              # 2 actions x 3 futures
        self.assertEqual(planner.seen[:3], planner.seen[3:])  # the same 3 for both
        self.assertNotEqual(planner.seen[0], planner.seen[1])

    def test_fixed_waves_are_kept(self):
        env = TowerDefenseEnv(SMALL)
        planner = PlannerAgent(None)
        self.assertEqual(planner.imagine_waves(env), env.waves)


if __name__ == "__main__":
    unittest.main()
