# Approximate Q-learning with a linear model over hand made features.
#   Q(s, a) = w . f(s, a)
#   target  = r + gamma * max Q_target(s', a')
#   w moves to make (target - Q(s, a))^2 smaller, on a random batch of old steps
#
# Two ideas from DQN keep the learning stable: a replay buffer (random batches of old
# steps) and a target copy of the weights that only changes every target_every steps.
# Without them the play changed completely from one game to the next.

import json
import random

import numpy as np

from agents.features import FEATURE_NAMES, all_features


class ApproxQAgent:
    def __init__(self, lr=0.003, gamma=0.95, batch_size=32, buffer_size=10000, warmup=500,
                 target_every=500, eps_start=1.0, eps_end=0.05, eps_episodes=500,
                 reward_scale=0.1):
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.warmup = warmup
        self.target_every = target_every
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_episodes = eps_episodes
        self.reward_scale = reward_scale  # wave rewards go up to about 30
        self.episodes = 0
        self.steps = 0
        self.updates = 0
        self.w = np.zeros(len(FEATURE_NAMES))
        self.target_w = self.w.copy()
        self.grad_mean = np.zeros(len(FEATURE_NAMES))    # for the Adam step
        self.grad_square = np.zeros(len(FEATURE_NAMES))
        self.buffer = []
        self.cache_game = None
        self.cache_id = None
        self.cache = None

    def epsilon(self):
        progress = min(1.0, self.episodes / self.eps_episodes)
        return self.eps_start + progress * (self.eps_end - self.eps_start)

    def feature_table(self, env):
        # (legal actions, one row of features per action), worked out once per state
        # the same version number can come up in another game, so check the game too
        if self.cache_game is not env or self.cache_id != env.version:
            features = all_features(env)
            rows = []
            for action in features:
                rows.append([features[action].get(name, 0.0) for name in FEATURE_NAMES])
            self.cache = list(features), np.array(rows, dtype=np.float32)
            self.cache_game = env
            self.cache_id = env.version
        return self.cache

    def features(self, env):
        actions, rows = self.feature_table(env)
        return dict(zip(actions, rows))

    def q_value(self, features):
        return float(features @ self.w)

    def act(self, env, obs=None, greedy=False):
        if not greedy and random.random() < self.epsilon():
            return random.choice(env.legal_actions())
        actions, rows = self.feature_table(env)
        return actions[int(np.argmax(rows @ self.w))]

    def update(self, features, reward, env, done):
        # features of the action taken; env is already in the next state
        next_rows = None
        if not done:
            next_rows = self.feature_table(env)[1]
        step = (features, reward * self.reward_scale, next_rows)
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(step)
        else:
            self.buffer[self.steps % self.buffer_size] = step  # overwrite the oldest
        self.steps += 1
        if self.steps >= self.warmup:
            self.train_step()
        if self.steps % self.target_every == 0:
            self.target_w = self.w.copy()

    def train_step(self):
        rows = []
        targets = []
        for i in np.random.randint(0, len(self.buffer), self.batch_size):
            features, target, next_rows = self.buffer[i]
            if next_rows is not None:
                target += self.gamma * (next_rows @ self.target_w).max()
            rows.append(features)
            targets.append(target)
        rows = np.stack(rows)
        diff = np.array(targets) - rows @ self.w
        self.adam_step(-(rows.T @ diff) / self.batch_size)

    def adam_step(self, grad):
        self.updates += 1
        self.grad_mean = 0.9 * self.grad_mean + 0.1 * grad
        self.grad_square = 0.999 * self.grad_square + 0.001 * grad ** 2
        mean = self.grad_mean / (1 - 0.9 ** self.updates)
        square = self.grad_square / (1 - 0.999 ** self.updates)
        self.w = self.w - self.lr * mean / (np.sqrt(square) + 1e-8)

    def end_episode(self):
        self.episodes += 1

    def save(self, path):
        with open(path, "w") as f:
            json.dump(dict(zip(FEATURE_NAMES, self.w.tolist())), f, indent=2)

    def load(self, path):
        with open(path) as f:
            weights = json.load(f)
        self.w = np.array([weights[name] for name in FEATURE_NAMES])
        self.target_w = self.w.copy()
