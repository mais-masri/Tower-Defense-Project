# Tests for the networks, the replay buffer, DQN and PPO.
#   python -m unittest tests.test_networks -v

import os
import tempfile
import unittest

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.networks import QNetwork
from agents.ppo import PPOAgent
from agents.replay_buffer import ReplayBuffer
from td.env import TowerDefenseEnv

SMALL = """
......
S....B
......
"""


def shape(env):
    return (env.n_channels, env.height, env.width)


class TestNetworks(unittest.TestCase):
    def test_one_output_per_action_on_any_map(self):
        for map_name in ["open", SMALL]:
            env = TowerDefenseEnv(map_name)
            net = QNetwork(env.n_channels)
            q = net(torch.tensor(env.get_observation()).unsqueeze(0))
            self.assertEqual(tuple(q.shape), (1, env.n_actions))

    def test_replay_buffer_overwrites_the_oldest(self):
        buffer = ReplayBuffer(3, (1, 2, 2), 5)
        for i in range(5):
            obs = np.zeros((1, 2, 2), dtype=np.float32)
            buffer.add(obs, 0, i, obs, False, np.ones(5, dtype=bool))
        self.assertEqual(sorted(buffer.rewards.tolist()), [2.0, 3.0, 4.0])


class TestDQN(unittest.TestCase):
    def test_only_legal_actions(self):
        env = TowerDefenseEnv(SMALL)
        agent = DQNAgent(shape(env), env.n_actions, eps_episodes=10)
        obs = env.get_observation()
        for i in range(20):
            self.assertTrue(env.legal_mask()[agent.act(env, obs)])
        self.assertTrue(env.legal_mask()[agent.act(env, obs, greedy=True)])

    def test_training_and_saving(self):
        env = TowerDefenseEnv(SMALL)
        agent = DQNAgent(shape(env), env.n_actions, warmup=8, batch_size=4)
        before = agent.net.trunk.conv1.weight.detach().clone()
        for i in range(12):
            obs = env.reset()
            next_obs, reward, done, info = env.step(env.start_action)
            agent.remember(obs, env.start_action, reward, next_obs, done, env.legal_mask())
        self.assertFalse(torch.equal(before, agent.net.trunk.conv1.weight))
        path = os.path.join(tempfile.mkdtemp(), "dqn.pt")
        agent.save(path)
        other = DQNAgent(shape(env), env.n_actions)
        other.load(path)
        x = torch.tensor(env.get_observation(), device=agent.device).unsqueeze(0)
        self.assertTrue(torch.equal(agent.net(x), other.net(x)))


class TestPPO(unittest.TestCase):
    def test_advantages(self):
        env = TowerDefenseEnv(SMALL)
        agent = PPOAgent(shape(env), env.n_actions, gamma=1.0, lam=1.0, reward_scale=1.0)
        for reward in [1.0, 0.0, 1.0]:
            agent.remember(None, None, 0, 0.0, 0.0, reward, False)
        advantages, returns = agent.advantages(0.0)
        self.assertEqual(advantages.tolist(), [2.0, 1.0, 1.0])

    def test_learning_changes_the_policy(self):
        env = TowerDefenseEnv(SMALL)
        agent = PPOAgent(shape(env), env.n_actions, batch_size=4)
        before = agent.net.cells.weight.detach().clone()
        obs = env.reset()
        for i in range(8):
            action, log_prob, value, mask = agent.sample(env, obs)
            self.assertTrue(mask[action])
            next_obs, reward, done, info = env.step(action)
            agent.remember(obs, mask, action, log_prob, value, reward, done)
            obs = next_obs
            if done:
                obs = env.reset()
        agent.learn(obs, env.legal_mask(), False)
        self.assertFalse(torch.equal(before, agent.net.cells.weight))


if __name__ == "__main__":
    unittest.main()
