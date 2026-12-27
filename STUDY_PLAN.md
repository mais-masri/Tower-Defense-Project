# How to study the code

Read the code in the order it runs: first the game, then the agents, then the
training loop. In each step, read the files, run the command, and check that you can
answer the questions without looking. Together it is about 6 short sessions.

## Day 1: play the game first (30 min)

```
python human_play.py --map open
python play.py --agent greedy --map open
python play.py --agent ppo --map open --thoughts
```

- Play 2 or 3 games yourself, then watch greedy and PPO.
- **Questions:** what are walls for, if they don't shoot? Why does greedy lose the
  open map?

## Day 2: the rules and the map (`td/`, about 1.5 h)

1. `td/rules.py` and `td/enemies.py`: all the numbers, the 8 fixed waves,
   `make_random_waves`.
2. `td/maps.py`: how a map is written, and `random_map`.
3. `td/paths.py`: breadth-first search from the base gives each cell's distance; the
   enemy path follows those distances down.
4. `td/legal.py` and `td/coverage.py`: why a move can be illegal, and a tower's range.
5. `td/wave.py`: one wave, tick by tick. This is where the reward comes from.

- **Questions:** what happens in one tick? Which enemy does a tower shoot?

## Day 3: the environment (about 1 h)

1. `td/grid.py`: action numbers 0–216, `decode`, the legal moves.
2. `td/env.py`: `reset()` and `step()`. Trace one placement and one "start the wave"
   step by hand.
3. `td/observation.py`: the 14 layers the networks see.

- The graphics are all in `graphics/` (the window is `graphics/window.py`). You can
  skip them; nothing in the rules or the agents depends on them.
- **Exercise:** in Python, create `TowerDefenseEnv("open")`, call `reset()`, take a
  few `step()`s and print `env.path`, `env.gold` and the reward.

## Day 4: baselines and approximate Q-learning (about 1 h)

1. `agents/effects.py`: what each placement would change, without changing the game.
2. `agents/baselines.py`: greedy is only about 15 lines once you understand
   "exposure".
3. `agents/features.py` and `agents/approx_q.py`: match the `update` function to the
   formula in the README.

- **Question:** why does a linear model fail to find the "corridor" build?

## Day 5: DQN and PPO (about 2 h, the core of the course)

1. `agents/networks.py`: draw the network on paper (input 14 × 9 × 12, then
   convolutions, then one value per cell, plus "start the wave").
2. `agents/replay_buffer.py` and `agents/dqn.py`: find the target network, the double
   DQN line and the mask in `train_step`.
3. `agents/ppo_math.py`: compare the two functions with the GAE and clipped-loss
   formulas in the README, line by line.
4. `agents/ppo.py`: `sample`, then `remember`, then `learn`.
5. `agents/training.py` and `train.py`: the loop that connects the agent to the game.

```
python train.py --agent ppo --map open --episodes 300
```

- **Exercise:** run the command above and watch the score go up.
- **Questions:** why does DQN need a target network? What does the PPO clip protect
  against?

## Day 6: hard mode and the planner (about 1 h)

1. `agents/planner.py`: 87 lines. Compare `act` with the slide "Control via
   Monte-Carlo Simulation" of lecture 8. Explain `imagine_waves`: it hides the real future waves.
2. `tests/test_planning.py`: the test that proves the planner can't see the future
   waves.

- Then read README results 5 to 8 and conclusions 5 to 7.

## Throughout

- **Tests are the best documentation.** `tests/test_game.py`, `tests/test_waves.py`
  and the others show exactly what each function should do. Run
  `python -m unittest -v`.
- **Re-explain out loud.** After each day, explain that part to a teammate in 2
  minutes without looking.
- **Split the work.** Each of you reads Days 1–3 (everyone must know the game). Then
  each person goes deep on their own part from `DESIGN.md` and skims the others.
