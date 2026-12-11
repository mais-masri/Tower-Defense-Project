# Planning with the game as a model, the idea behind AlphaZero in a very small form.
# Before every move:
#   1. take the few actions the base agent (trained PPO) likes most
#   2. for each one, copy the game, make that move in the copy, and let the base
#      agent play the copy to the end (a few times with random waves, see below)
#   3. make the move whose copies ended with the most reward on average
# This is "control via Monte-Carlo simulation" from the planning lecture (lecture 8).
# The base agent learned without knowing the rules (model-free). The planner uses the
# real rules of the game to look ahead (model-based), so it can fix the base agent's
# mistakes, at the price of playing many games in its head for every move.
#
# With random waves the planner must not know the future: only the next wave is shown
# to the player. So in the copies, the waves after the next one are drawn again at
# random. With rollouts = K it imagines K different futures per move and uses the
# same K for every action it tries, so the actions are compared on the same futures.

import copy
import random

from agents.scores import best_actions, raw_scores
from td.enemies import make_random_waves


class PlannerAgent:
    def __init__(self, base, base_kind="ppo", candidates=3, rollouts=1, seed="planner"):
        self.base = base
        self.base_kind = base_kind
        self.candidates = candidates
        self.rollouts = rollouts  # imagined games per action (only differ with random waves)
        # a text seed: a number could be the same as the game's seed, and then the
        # planner would "draw" exactly the real waves
        self.rng = random.Random(seed)

    def imagine_waves(self, env):
        # the waves the planner may use: the real ones up to the next wave, then new ones
        if not env.random_waves:
            return env.waves  # the fixed waves are part of the rules, always the same
        new_waves = make_random_waves(self.rng)
        waves = []
        for i in range(len(env.waves)):
            if i <= env.wave:
                waves.append(env.waves[i])
            else:
                waves.append(new_waves[i])
        return waves

    def copy_game(self, env):
        # the drawing function can't be copied, so it is taken off while copying
        on_tick = env.on_tick
        env.on_tick = None
        game = copy.deepcopy(env)
        env.on_tick = on_tick
        return game

    def finish_game(self, game):
        # the base agent plays the copy to the end, returns the reward it collects
        total = 0.0
        obs = game.get_observation()
        while not game.done:
            action = self.base.act(game, obs, greedy=True)
            obs, reward, done, info = game.step(action)
            total += reward
        return total

    def act(self, env, obs, greedy=True):
        scores = raw_scores(self.base, self.base_kind, env, obs)
        legal = env.legal_actions()
        futures = []
        count = 1
        if env.random_waves:  # with fixed waves every copy would play the same game
            count = self.rollouts
        for i in range(count):
            futures.append(self.imagine_waves(env))
        best_action = None
        best_average = None
        for action in best_actions(scores, legal, self.candidates):
            total = 0.0
            for waves in futures:
                game = self.copy_game(env)
                game.waves = waves
                obs_after, reward, done, info = game.step(action)
                total += reward + self.finish_game(game)
            average = total / len(futures)
            if best_average is None or average > best_average:
                best_average = average
                best_action = action
        return best_action
