# Learning to Defend: Reinforcement Learning for Wall and Tower Placement

**Mais Masri, Ahmad Kais, Raghad Arrabi**

Final project, Introduction to Reinforcement Learning, University of Haifa. Lecturer: Prof. Teddy Lazebnik.

A tower defense game written from scratch, where agents learn **where to build** walls
and towers to stop waves of enemies, using only the reward of the game. We compare
three model-free reinforcement learning methods and a model-based planner with a hand
written strategy (and you can play it yourself):

1. **Approximate Q-learning**: a linear model over features we designed
2. **DQN**: a fully convolutional network that looks at the whole board
3. **PPO**: an actor-critic network with the same input
4. **Planner**: a trained agent (PPO or Q-learning) plus look-ahead, it tries its best moves in a copy of the game
   before choosing (control by Monte-Carlo simulation)

## The three cases

We test every agent in three cases, from easy to hard. The question is the same in all of
them: does the agent **adapt**, or does it only **memorize** one solution?

| case | map | enemies | greedy rule wins | our best agent wins |
|---|---|---|---|---|
| **1. One fixed map** | the same every game | the same every game | 0% | **100%** (planner on PPO) |
| **2. A new random map** | new every game | the same every game | 14% | **99%** (planner on PPO) |
| **3. Hard mode** | new every game | new every game | 14% | **45%** (planner on fine-tuned PPO) |

The games below use the default "siege" look: wizards and archers on the towers, goblins,
raiders and trolls on the road, and the castle is the base. Wizards and archers only look
different: in the rules every tower is the same. In each pair both agents play the same
map against the same enemies.

Under each pair, one moment of the winning game shows **what the agent thinks**, drawn as a
simple grid: S = cave, B = castle, blue square = tower, brown = wall, grey = rock, sand = the
road of the enemies. The numbers are the moves it likes most (blue frame = tower, orange
frame = wall, 100 = the best), and the yellow ring is the move it makes.

### Case 1: one fixed map

| PPO (learned): wins, score 118 | greedy rule (hand written): loses, score 51 |
|---|---|
| ![PPO on the fixed map](results/case1_ppo.gif) | ![greedy on the fixed map](results/case1_greedy.gif) |

*The open map. PPO plays a perfect game: all 118 enemies killed and no life lost. But it was
trained on exactly this map, so it can win by memorizing one build. This is seed 2; one of
the 3 PPO seeds loses here. Details: results 1, 3 and 4, and the human experiment.*

![what PPO thinks on the fixed map](results/case1_thoughts.png)

*The same game before wave 4. PPO is almost sure: the next tower goes into the road, next to
its other towers, so the enemies have to walk around them. Its second choice gets only 19.*

### Case 2: a new random map every game

| PPO (learned): wins | greedy rule (hand written): loses |
|---|---|
| ![PPO on a new random map](results/siege_ppo.gif) | ![greedy on a new random map](results/siege_greedy.gif) |

*A random map never seen in training. PPO walls off a long winding road and wins with 9 of
10 lives. Greedy builds a short road, the enemies reach the castle and it falls in the last
wave. Details: results 2 and 5.*

![what PPO thinks on a new random map](results/case2_thoughts.png)

*The same game before wave 3. The line of towers already forces the enemies to walk down
first. PPO now wants to block the road again at the bottom, and likes two cells almost
equally (100 and 93).*

### Case 3: hard mode, a new map and new enemies every game

| planner on fine-tuned PPO: wins | greedy rule (hand written): loses |
|---|---|
| ![the planner in hard mode](results/hard_planner.gif) | ![greedy in hard mode](results/hard_greedy.gif) |

*A new random map and a new random mix of enemies, never seen in training. The planner (10
moves, 4 imagined futures) builds a long winding maze and wins with all 10 lives. Greedy
loses the same game. Details: results 6, 7 and 8.*

![what the planner thinks in hard mode](results/case3_thoughts.png)

*The same game before wave 2. Here the numbers come from the planner: how well each of its 10
moves did on average in 4 imagined futures (the worst of them = 0). With 3 gold left it
cannot buy a tower, so it compares walls with starting the wave (71), and builds the wall
that did best.*

### Play the three cases yourself

After the [installation](#installation):

```
python human_play_buttons.py --name your_name --map open                     # case 1
python human_play_buttons.py --name your_name --map random                   # case 2
python human_play_buttons.py --name your_name --map random --random-waves    # case 3
```

Left click = wall (1 gold), right click = tower (4 gold), space = start the wave.

## Main findings

The question behind the project: **can RL learn to adapt, or does it only memorize?**

| setting | greedy (hand written) | best learned agent |
|---|---|---|
| **case 1:** one fixed map, fixed waves | 0% wins | DQN and PPO: win with 2 of 3 seeds (a memorized build); planner on PPO from random maps: **100%** on the open and the unseen map, all 3 seeds |
| **case 2:** a new random map every game | 14% | PPO: **80%**, planner on Q-learning: **71%**, planner on PPO: **99%** |
| **case 3, hard mode:** new map *and* new enemies every game | 14% | PPO fine-tuned in hard mode: **31%**, planner on it: **45%** (3 times greedy) |

- With fixed waves the networks find perfect defenses that the hand written rule
  never finds, and PPO trained on random maps carries its strategy to new maps.
- Training PPO on 30,000 games instead of 10,000 raises its wins on new maps from 51% to 80%.
- Looking ahead with the rules of the game (the planner) on top of PPO raises the win rate
  on the same maps from 51% to 89% with the shorter PPO, and from 80% to **99%** with the
  longer one. On 100 other maps the best planner also wins 99%.
- The same look-ahead lifts our simplest learner, linear Q-learning with 15 weights, from
  21% to 71%, without any extra training.
- When the enemies change every game (hard mode), our first agents, trained only in hard
  mode, did not beat the simple rule (results 6 and 7). What worked: start from the PPO
  that learned to build mazes with fixed waves, train it on in hard mode, and let the
  planner average over 4 imagined futures. That wins 45% of new random maps, against 14%
  for greedy, and every seed beats greedy (result 8).
- We found and fixed a bug where our planner could see the future waves; a unit test
  now guards it.

## Contents

- [The three cases](#the-three-cases)
- [Main findings](#main-findings)

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [The game](#the-game)
4. [The algorithms](#the-algorithms)
5. [How the experiments were run](#how-the-experiments-were-run)
6. [Results](#results)
7. [Related work](#related-work)
8. [What we would do next](#what-we-would-do-next)
9. [Project structure](#project-structure)
10. [Team](#team)
11. [Tests](#tests)
12. [References](#references)

## Installation

Everything runs on a normal computer, no GPU and no internet after the installation.
Tested with Python 3.12 on Windows 11, from a fresh clone in a new virtual environment.

**1. Install Python 3.12** from [python.org](https://www.python.org/downloads/). On
Windows, tick "Add python.exe to PATH" in the installer.

**2. Get the code**, with git:

```
git clone https://github.com/mais-masri/Tower-Defense-Project.git
cd Tower-Defense-Project
```

or without git: on the GitHub page click *Code → Download ZIP*, unzip it and open a
terminal in the unzipped folder.

**3. Install the packages** in a virtual environment (a private folder of packages for
this project, so nothing else on the computer changes):

Windows (PowerShell or cmd):

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

This downloads about 800 MB (mostly PyTorch) and takes a few minutes. In a new terminal
later, only run the `activate` line again before starting the game.

**4. Start it:**

```
python demo.py
```

A menu asks what to show, and the game opens in its own window. The very first start
draws the pictures of the siege look once (about half a minute, the window says
"painting the pictures"); after that it starts at once.

The trained models of every experiment are in `models/experiments/`, so everything
works without training first.

**If something goes wrong**

- `python` is not found: on Windows use `py` instead of `python`
  (`py -3.12 -m venv venv`); on macOS / Linux use `python3`.
- PowerShell says running scripts is disabled when you activate: run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use cmd instead.
- `pip install` fails on torch: check that the Python is 3.12 and 64 bit
  (`python --version`).

## Quick start

The easiest way is the menu. It asks what to show (a demo, one agent, or your own game),
the map, the speed and the look, and starts it:

```
python demo.py
```

Or start everything directly. Play it yourself:

```
python human_play_buttons.py --map open --name your_name
```

Left click = wall (1 gold), right click = tower (4 gold), space = start the wave.
During a wave: up / down arrow = faster / slower, P = pause. At the end: N = new game,
Esc = close (`human_play.py` is the same game without these two buttons). Your result is saved in
`results/human_scores.csv`.

Watch an agent:

```
python play.py --agent greedy --map rocks
python play.py --agent ppo --model models/experiments/ppo_open_seed2.pt --map open
python play.py --agent dqn --model models/experiments/dqn_random_long_seed1.pt --map random --games 3
python play.py --agent ppo --model models/experiments/ppo_random_seed0.pt --map random --thoughts
python play.py --agent planner --model models/experiments/ppo_random_seed0.pt --map random
```

`--thoughts` shows **what the agent thinks** before every move: its 10 favourite moves
are coloured on the board (blue = tower, orange = wall, the number = how much it likes
it, 100 = its choice), and the yellow ring is the move it makes. T turns it on and off.

![what DQN thinks](results/thoughts_dqn.png)

The window uses the realistic "siege" look (wizards and archers on stone towers,
goblins, raiders and trolls, a castle as the base, on a clear spring noon). It is only the
drawing: every tower is the same tower of the rules. The first start draws the pictures
once, in about half a minute.

Play with a coach, a trained PPO agent that shows where it would build:

```
python human_play.py --map open --coach models/experiments/ppo_random_seed0.pt
```

Hard mode, a new random mix of enemies every game: add `--random-waves` to any of
these commands. For example, watch the planner in hard mode, or train your own agent:

```
python play.py --agent planner --model models/experiments/ppo_random_waves_seed0.pt --random-waves --map random
python train.py --agent ppo --map random --episodes 10000 --random-waves --name my_agent
python evaluate.py --agent planner --model models/my_agent.pt --maps random open unseen --random-waves
```

The last command needs the model that the command before it trains.

Train and test:

```
python train.py --agent ppo --map open --episodes 3000
python train.py --agent dqn --map random --episodes 6000 --extra-tests unseen
python evaluate.py --agent greedy --maps open rocks unseen random
python heatmaps.py --agent ppo --model models/experiments/ppo_open_seed2.pt --map open
python run_experiments.py        # every experiment with 3 seeds (many hours)
python summarize.py              # results table and charts
python -m unittest -v
```

## The game

### Rules

- A 9 × 12 grid with rocks. Enemies come in at the spawn (S) and always walk the
  **shortest path** to the base (B), found with breadth-first search.
- Before every wave the player spends gold, one action at a time:

| action | cost | what it does |
|---|---|---|
| wall | 1 | blocks a cell, so the enemies walk around it |
| tower | 4 | blocks a cell too, and shoots one enemy within ~2 cells every tick (1 damage) |
| start the wave | – | the enemies come |

- A placement that would cut the enemies off from the base is not allowed.
- 8 waves, three enemy types. Enemies get 15% more health with every wave.

| enemy | health | speed | lives it costs |
|---|---|---|---|
| runner | 4 | 1 cell per tick | 1 |
| soldier | 10 | 1 cell per 2 ticks | 1 |
| tank | 30 | 1 cell per 3 ticks | 2 |

- 10 lives. Start with 12 gold, +7 after every wave.
- Reward: **+1 per enemy killed, −2 per life lost**. With the fixed waves the best
  possible score is 118 (every enemy killed). The game is won by surviving all 8 waves.
- Towers shoot the enemy in range that is closest to the base. A wave is played tick
  by tick: new enemies come in every 2 ticks, every tower shoots, then the enemies move.

**Why it is hard.** A tower on its own does little and a wall on its own does nothing.
What is strong is *mazing*: walls that force the enemies to walk a long way past the
same towers, again and again. The value of a wall depends on where the towers are and
the other way round, and it only shows when the wave comes, many moves later. A rule
that looks one placement ahead (our greedy baseline) cannot plan this.

### Maps

`open` (empty), `rocks`, `unseen` (spawn and base in opposite corners, only used for
testing), and `random`: new rocks (12% of the cells), the spawn somewhere on the left
edge and the base somewhere on the right edge, every game.

### Hard mode: random waves

With `--random-waves` the 8 waves are drawn again for every game. Each random wave
gets a danger budget equal to the fixed wave with the same number (× 1.7), and spends
it on one or two random enemy types (danger of one enemy = health / ticks per step ×
lives it costs). So the waves are about as hard as the fixed ones, but the mix is
different every game: one game is a flood of runners, the next one mostly tanks.
Like a human player, the agent is only told the mix of the **next** wave. With
`--see-waves` it also gets a preview: how dangerous all the remaining waves are
together, per enemy type, but not which wave brings what.

With fixed waves, a perfect score on one map means the agent found one good build
and repeats it: memorizing. Hard mode tests whether it can adapt.

### The game as an RL problem

| | |
|---|---|
| state | the board (rocks, walls, towers, spawn, base), gold, lives, the wave number and the mix of the next wave |
| actions | 217 numbers: wall on cell i (0–107), tower on cell i (108–215), start the wave (216). Most are illegal at any moment (occupied, no gold, would cut the path), so every agent gets a **mask** of the legal ones |
| reward | 0 for a placement; when a wave is played: kills − 2 × lives lost |
| episode | ends after wave 8 or when the lives reach 0; about 20 actions for greedy, more for an agent that builds many walls |
| transitions | deterministic with fixed waves; with random waves the future waves are unknown |

The environment has the usual `reset()` / `step(action)` interface (`td/env.py`).

## The algorithms

All agents see the same game and get the same mask of legal actions. An illegal
action is never chosen: the value networks give it −∞, the policy network gives it
probability 0.

| agent | type | what it learns from |
|---|---|---|
| random | baseline | nothing, picks a legal action at random |
| greedy | baseline, hand written | builds where a tower covers the most of the path per gold, then starts the wave |
| approximate Q-learning | value based RL, linear | Q(s, a) = w · f(s, a), with features we designed |
| DQN | value based RL, deep | a convolutional network on the whole board, replay buffer, target network, double DQN |
| PPO | policy based RL, deep | an actor-critic network with the same body as DQN, clipped updates, GAE |
| planner | model-based planning | before every move: copy the game, try the favourite moves of a trained agent (PPO, or another one with `--base`; 3 moves, or more with `--candidates`), let that agent play each copy to the end, keep the move with the most reward |

Every method is from the course: the MDP and the Bellman equation (lectures 1–3),
Monte Carlo and multi-step TD returns (lecture 5), ε-greedy and Q-learning (lecture 6),
linear function approximation (lecture 7), planning with a model by Monte-Carlo
simulation (lecture 8), policy gradients, actor-critic and trust regions (lecture 9), and
DQN with experience replay, target networks and double Q-learning (lecture 10). The
numbers are the ones printed on the slides (5: model-free prediction, 6: model-free
control, 7: function approximation, 8: planning and models, 9: policy gradients and
actor critics, 10: deep reinforcement learning).

### Greedy (the hand written baseline)

The **exposure** of a board is the number of tower shots an enemy takes on its way:
for every cell of the enemy path, count the towers that reach it, and add them up.
Greedy tries every legal placement, computes how much it would raise the exposure
(a wall can raise it by making the path longer past the towers), divides by the cost,
and takes the best one. When nothing it can buy raises the exposure, it starts the
wave (`agents/baselines.py`). It is a strong rule, but it only looks one placement
ahead, and it never builds a wall that pays off only after the next tower.

### Approximate Q-learning

The Q-value is a weighted sum of features of the state and the action:

```math
Q(s, a) = \sum_i w_i \, f_i(s, a)
```

After every step the weights move towards the Q-learning target, averaged over a random
batch of 32 old steps:

```math
\delta = r + \gamma \max_{a'} Q_{\text{target}}(s', a') - Q(s, a), \qquad w_i \leftarrow w_i + \alpha \, \overline{\delta \, f_i(s, a)}
```

The batches come from a **replay buffer** (10,000 steps) and $Q_{\text{target}}$ uses a copy
of the weights that is updated every 500 steps, the same two ideas as in DQN. The step
size of each weight is set by Adam.

| feature | for | meaning |
|---|---|---|
| wall, tower | placements | which kind of placement it is |
| shots-gain | placements | how much the exposure grows, per gold |
| ready-gain | placements | how much more of the next wave the towers could kill, per gold |
| path-gain | placements | how many cells longer the enemy path gets |
| cell-coverage | placements | how many towers already reach this cell |
| build-ready, build-shots | placements | how ready the defense is after the placement |
| start, start-ready, start-shots | start the wave | how ready the defense is now |
| build-wave, build-lives, start-wave, start-lives | both | the wave number and the lives left |

α = 0.003, γ = 0.95, ε-greedy exploration from 1 to 0.05 (`agents/features.py`,
`agents/approx_q.py`). The features are designed to describe the choice a player makes
every move: build more, or is the defense ready?

**Why the replay buffer and the state features.** Our first version updated the weights
online, one step at a time, and described a placement only by what it *adds*. Its play
changed completely from one test to the next late in training (scores between −36 and 49
on the open map), so the result depended on when the training stopped. We tried these
versions (3 seeds each, open map, 1,000 games):

| version | final score of each seed |
|---|---|
| online updates, first features | 4 / 12 / 49 |
| replay and target weights, first features | −11 / −11 / 4 (stable, but weak) |
| online updates with a falling α, state features | 70 / −32 / 49 (better, not stable) |
| **replay and target weights, state features** | **82 / 82 / 82** |

Both changes are needed. The price: it learns more slowly at the start.

**The theory behind it: the deadly triad.** Lecture 7 shows that learning can become
unstable when three things are combined, and our agent has all three:

| part of the triad | in our agent |
|---|---|
| function approximation | Q is a weighted sum of features, so changing a weight for one state changes many others |
| bootstrapping | the target uses the agent's own guess, max Q(s', a') |
| off-policy learning | it learns the value of the greedy policy while it plays with random moves (and, with replay, from old games) |

With online updates the target moves every time the weights move, so an error can feed
itself. Lecture 10 gives the remedy: a separate copy of the weights for the target, which
"breaks the feedback loop". The table fits this: both versions with replay and target
weights are stable, both online versions are not. The triad explains the *instability*,
not the low score: the stable version with the first features is still weak, because the
features were missing information. This is our interpretation; we changed replay and
target weights together, so we can't say how much each one helped.

### The network (DQN and PPO)

**Input:** 14 grids of 9 × 12 (17 with `--see-waves`):

| grids | content |
|---|---|
| rocks, walls, towers, spawn, base | the board |
| path | the cells of the current enemy path |
| coverage | how many towers reach each cell |
| distance | the walking distance of each cell to the base |
| gold, wave, lives | one number copied into every cell |
| runners, soldiers, tanks | the mix of the next wave |
| (with `--see-waves`) 3 more | the danger of *all* waves still to come, one per enemy type |

**Body:** three 3 × 3 convolutions with 64 channels, the second and the third dilated
(2 and 4), so each cell sees most of the board. Then the average over the whole board
goes through a linear layer and is added back to every cell, so every cell also knows
"the whole picture" (gold, wave, how the board looks).

**Heads:** a 1 × 1 convolution gives two numbers per cell, "wall here" and "tower
here", and a linear layer on the board average gives "start the wave" (and for PPO,
the value of the state). Because the network is **fully convolutional**, the same
weights work on any map, which is what makes generalization to new maps possible.
(`agents/networks.py`)

### DQN

DQN learns Q(s, a) with the network above. It plays with ε-greedy (ε from 1 to 0.05
over the first 60% of training), stores every step in a **replay buffer** of 20,000
steps, and after every step trains on a random batch of 64 old steps. Random batches
break the correlation between steps that follow each other.

The target uses a second network, the **target network**, a copy that is updated
only every 500 steps, so the target does not move with every update. With **double
DQN** the online network picks the best next action and the target network scores it,
which reduces the overestimation of a plain max:

```math
y = r + \gamma \, Q_{\text{target}}\big(s', \arg\max_{a' \text{ legal}} Q(s', a')\big), \qquad \text{loss} = \text{Huber}\big(Q(s, a) - y\big)
```

The max is only over legal actions in s' (the mask is stored in the buffer). Learning
rate 3e-4, γ = 0.99, rewards × 0.1, gradients clipped at 10 (`agents/dqn.py`,
`agents/replay_buffer.py`).

### PPO

PPO is the actor-critic of lecture 9 with a trust region. It learns a **policy**
π(a | s) (the actor: a softmax over the legal actions) and a
**value** V(s) (the critic: how much reward is still to come), with one network and two
heads. It plays 1,024 steps with its current policy, then learns from them:

1. **Advantages with GAE.** How much better each action turned out than the critic
   expected. This is the λ-mix of multi-step returns (lecture 5) used for the
   advantage, with λ = 0.95:

```math
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda A_{t+1}
```

2. **The clipped objective**, PPO's simple form of the trust region of lecture 9 (keep
   the new policy close to the old one). The actor is pushed towards actions with A > 0 and away
   from actions with A < 0, but the ratio between the new and the old policy may only
   move by ±20% per update, so one bad batch cannot destroy the policy:

```math
\rho_t = \frac{\pi_{\text{new}}(a_t | s_t)}{\pi_{\text{old}}(a_t | s_t)}, \qquad
L = -\min\big(\rho_t A_t, \ \text{clip}(\rho_t, 0.8, 1.2) \, A_t\big) + 0.5 \, (V(s_t) - R_t)^2 - 0.01 \, H(\pi)
```

The last term is an entropy bonus, which keeps the policy from becoming sure of itself
too early. 4 epochs over each rollout in batches of 128, learning rate 3e-4, γ = 0.99,
gradients clipped at 0.5 (`agents/ppo.py`, `agents/ppo_math.py`).

### The planner (look-ahead with the game as a model)

PPO and DQN are **model-free**: they never use the rules of the game, only the
rewards. But we *have* the rules, so we can look ahead. Before every move the planner:

1. takes the 3 moves the trained PPO policy likes most (`--candidates` in
   `evaluate.py` changes how many),
2. for each one, copies the game, makes the move in the copy, and lets PPO play the
   copy to the end (a *rollout*),
3. makes the move whose copy ended with the most reward.

This is *rollout policy improvement* (Tesauro and Galperin, 1996): the planner is
never worse than PPO at choosing between those moves, as far as the copies are right.
It is the "control by Monte-Carlo simulation" of lecture 8, with PPO as the simulation
policy and one simulated game per move: a learned policy suggests moves and a search
with the real rules checks them. The price is time: about 75 games in its
head per real game (about 15 seconds instead of 0.2), and it grows with the number of
moves it tries.

**What the planner may know.** With random waves a player only sees the next wave.
So in its copies the planner keeps the real next wave and draws new random waves for
the rest. With `--rollouts K` (in `evaluate.py`) it imagines K different futures per
move, plays every candidate move in all K, and picks the best **average**, as the
lecture 8 slide does with K episodes per action; the default is 1. It does not use the `--see-waves` preview to draw
them; doing that would be a fair way to make it stronger. An earlier version used the real future waves by
mistake, which made it look better than it is (`agents/planner.py`; now
`tests/test_planning.py` checks it).

## How the experiments were run

- Every experiment was trained with **3 seeds** (0, 1, 2). The numbers are the
  mean ± standard deviation over the seeds, with the single seeds in brackets.
- Every trained agent was tested on **100 games** with no random moves and seed 1000,
  so the test games were never seen in training. On a fixed map the game is
  deterministic, so a test there is really "does it win or not". On random maps the
  100 test games are 100 different maps.
- Training length: 3,000 games on a fixed map, 10,000 on random maps (1,000 for
  approximate Q-learning). DQN and PPO were also trained on 30,000 random maps.
- **How much a result can move by chance:** with 100 test games a win rate has a
  standard error of about 4 points (for win rates around 15 to 30%). So a difference of
  less than about 10 points between two agents is not evidence of anything, and
  we say so where it happens.
- Everything ran on a laptop CPU, 3 trainings at a time. One DQN run on random maps
  took about 6 hours, one PPO run about 35 minutes. The exceptions are the 30,000 game runs,
  trained on a server with an RTX 4090: 41 minutes for DQN and 22 minutes for PPO, with all
  3 seeds at the same time, and the long hard mode runs of result 8 (about 2 hours, 6 runs at
  the same time).
- The list of every experiment and its settings is in `experiment_list.py`, and every
  test result is in `results/evaluations.json` and `results/experiments/`.

```
python run_experiments.py    # every training run, skips the ones already done
python run_evaluations.py    # every test in results/evaluations.json (the planner)
python summarize.py          # the tables and the charts below
```

## Results

### 1. Case 1, one fixed map: the open map

| agent | wins | score (max 118) | waves survived |
|---|---|---|---|
| random | 0% | −25 | 2.2 |
| greedy | 0% | 51 | 6 |
| approximate Q-learning | 0% ± 0 | 82 ± 0 | 8 |
| DQN | 67% ± 58 | 108 ± 17 | 8 |
| PPO | 67% ± 58 | 94 ± 37 | 7 |

Both networks win with 2 of the 3 seeds. Both winning DQN seeds and one PPO seed are perfect
(score 118: every enemy killed, no life lost); the other PPO seed wins with 113. The third DQN seed survived all the waves but lost lives (89),
and the third PPO seed got stuck at the greedy level (52). Approximate Q-learning
beats greedy's score with every seed (82 against 51) and reaches the last wave, but
loses there: a weighted sum of features cannot express "build a corridor".

A fixed map with fixed waves is the same game every time, so a perfect score here means
the agent found **one** perfect build and repeats it: memorizing, not adapting. That is
why the next results change the map (result 2) and the enemies (results 6 to 8) in
every game.

![open map](results/open_map.png)

**What they learned:** greedy puts each tower where it covers the most path, and the
enemies walk past them once. PPO and DQN put a line of towers next to the spawn that
works like a wall: the enemies have to walk down and back up along it, past the same
towers twice.

| greedy | PPO | DQN |
|---|---|---|
| ![](results/heatmap_greedy_open.png) | ![](results/heatmap_ppo_open.png) | ![](results/heatmap_dqn_open.png) |

### 2. Case 2, generalization: a new random map every game

| agent | wins on 100 new random maps | score | wins on the open map | wins on the unseen map |
|---|---|---|---|---|
| greedy | 14% | 69 | 0% | 0% |
| approximate Q-learning | 21% ± 1 | 78 ± 1 | 0% | 0% |
| DQN | 18% ± 11 | 51 ± 10 | 1 of 3 seeds | 1 of 3 seeds |
| DQN, 30,000 games | 37% ± 12 | 74 ± 8 | 2 of 3 seeds | 0 of 3 seeds |
| PPO | 51% ± 7 | 83 ± 3 | all 3 seeds | 1 of 3 seeds |
| **PPO, 30,000 games** | **80% ± 6** | **99 ± 4** | **all 3 seeds** | 1 of 3 seeds |

This is the main result for learning alone. Already with 10,000 games, PPO trained on random maps
wins more than **3 times as often as greedy** on maps it has never seen, and wins the open map with every seed although
it never trained on it. DQN learns much more slowly here (see the chart): a little
better than greedy in wins, worse in score. Approximate Q-learning, with only 15
weights, is at the level of DQN here and a little above greedy in score; its lead in
wins (21% against 14%) is within the noise. (This paragraph is about the runs before the longer ones below.)

| PPO (learned) | greedy strategy (hand written) |
|---|---|
| ![ppo](results/ppo_open.gif) | ![greedy](results/greedy_open.gif) |

*Left: PPO, trained only on random maps, wins the open map it never saw (score 118
of 118). Right: the greedy strategy loses the same map in wave 6.*

**DQN needed more games.** With 3 times more training (and nothing else changed) DQN wins
37% (24 / 46 / 41) instead of 18% (28 / 19 / 7). Two seeds improved a lot and one did not,
so with 3 seeds the size of the gain is uncertain. It got worse on the unseen map (two seeds lose it early).

**PPO gains even more.** With the same 30,000 games PPO wins 80% (86 / 81 / 74) instead of 51%
(53 / 56 / 43), and every seed improved. So with an equal number of games PPO clearly beats DQN
here (80% against 37%). On 100 other maps the longer PPO wins 73% ± 10 (81 / 76 / 61), against
49% for the shorter one. Its win rate in training was still rising at the end.

The "unseen" map (spawn and base in opposite corners) is the hardest case: at most one
seed of each network wins it without look-ahead, also after 30,000 games. We kept this map as it was on purpose, because changing
it after seeing the results would mean tuning the test to the agents.

![random maps](results/random_maps.png)

### 3. Case 1 on another map: trained directly on the unseen map

| agent | wins | score |
|---|---|---|
| greedy | 0% | 47 |
| DQN | **100% ± 0** | **118 ± 0** |
| PPO | 0% ± 0 | 71 ± 16 |

A surprise: on this map DQN found the perfect defense with all 3 seeds, and PPO with
none. Our guess is that PPO's policy becomes sure of itself too early here and stops
exploring, while DQN keeps 5% random moves and its replay buffer keeps the rare good
games. So neither method is better everywhere.

![](results/dqn_unseen.gif)

### 4. Case 1, ablations (open map)

| change | wins | score | compare with |
|---|---|---|---|
| PPO, path and distance layers hidden | 100% ± 0 | 111 ± 12 | PPO: 67% |
| PPO, coverage layer hidden | 100% ± 0 | 110 ± 9 | PPO: 67% |
| DQN without double DQN | 100% ± 0 | 118 ± 0 | DQN: 67% |
| DQN with a small network (32 channels, a step every 2 moves) | 0% ± 0 | 60 ± 21 | DQN: 67% |

- Hiding the path or the coverage did **not** hurt PPO: the network works them out
  from the walls and towers by itself. With 3 seeds, 100% against 67% is one seed,
  not a real gain.
- Double DQN did not help here; plain DQN won with all 3 seeds. The overestimation
  that double DQN fixes seems small in this game.
- **The network size matters a lot**: the smaller, faster DQN never won.

![ablations](results/ablations.png)

### 5. Cases 1 and 2, planning: looking ahead with the game as a model

The planner uses the three PPO agents trained on random maps, without any extra
training. Same 100 new random maps as in result 2:

| agent | wins on 100 new random maps | score | wins on the open map | wins on the unseen map |
|---|---|---|---|---|
| greedy | 14% | 69 | 0% | 0% |
| PPO | 51% ± 7 | 83 ± 3 | all 3 seeds | 1 of 3 seeds |
| planner, tries 3 moves | 79% ± 8 | 103 ± 3 | all 3 seeds | 2 of 3 seeds |
| planner, tries 5 moves | 85% ± 10 | 107 ± 3 | all 3 seeds | 2 of 3 seeds |
| **planner, tries 10 moves** | **89% ± 8** | **109 ± 3** | all 3 seeds | 2 of 3 seeds |

![greedy against the planner](results/greedy_vs_planner.gif)

*The same random map, never seen in training. Left: the greedy strategy loses in wave 8.
Right: the planner builds one long corridor and wins without losing a life. On 100 random
maps greedy wins 14% and our best planner 99%. This is the first of them that greedy loses;
the planner here still uses the PPO trained on 10,000 games.*

Looking ahead with 3 moves raises the win rate from 51% to 79%, and every seed improved (53 → 87,
56 → 78, 43 → 71). PPO's policy is a good guide to which moves are worth trying, and
the simulation catches its mistakes. The price is time: the planner plays about 75
games in its head per real game, so one game takes about 15 seconds instead of 0.2.

**Trying more moves helps.** With 10 moves instead of 3 the planner wins 89%, again
better with every seed (87 → 98, 78 → 85, 71 → 83), so a better move is sometimes outside
PPO's first 3. Each extra move helps less (+6 points for 2 more moves, then +4 for 5
more) while the time keeps growing: 10 moves took about 3 times as long as 3. One limit: the
seed that loses the unseen map still loses it with 10 moves.

```
python evaluate.py --agent planner --model models/experiments/ppo_random_seed0.pt --maps random --candidates 10
```

**Is it luck?** We compared the three settings on the same 100 test maps, so the best one
could simply fit those maps. So we tested everything once more on 100 other random maps
(`--test-seed 2000`):

| agent | first 100 maps | 100 other maps | other maps, per seed |
|---|---|---|---|
| greedy | 14% | 12% | – |
| PPO | 51% ± 7 | 49% ± 10 | 58 / 49 / 39 |
| planner, 3 moves | 79% ± 8 | 81% ± 7 | 89 / 79 / 76 |
| planner, 5 moves | 85% ± 10 | 88% ± 5 | 93 / 83 / 87 |
| **planner, 10 moves** | **89% ± 8** | **94% ± 3** | 97 / 93 / 92 |

The order is the same and 10 moves beat 3 with every seed on both sets.

**A better PPO makes a better planner.** The same planner with 10 moves, on the PPO agents
trained on 30,000 games:

| agent | first 100 maps | 100 other maps | open map | unseen map |
|---|---|---|---|---|
| PPO, 30,000 games | 80% ± 6 (86 / 81 / 74) | 73% ± 10 (81 / 76 / 61) | all 3 seeds | 1 of 3 seeds |
| **planner on it, 10 moves** | **99% ± 1** (100 / 99 / 98) | **99% ± 1** (100 / 100 / 98) | all 3 seeds | **all 3 seeds** |

It loses 5 of 600 games on random maps. We changed only the length of the training, and tested
this planner once on each set of maps. This is our best agent for the fixed waves. Result 8 tests
it in hard mode and trains PPO longer there.

This is control by Monte-Carlo simulation (lecture 8): a learned policy suggests moves,
and simulations with the real rules check them. It only works because we have a
perfect simulator of our own game.

**The planner on Q-learning.** The planner can use any trained agent (`--base`). With our
approximate Q-learning agents instead of PPO, again without extra training and with 10 moves:

| agent | 100 new random maps | 100 other maps | open map | unseen map |
|---|---|---|---|---|
| approximate Q-learning | 21% ± 1 | 18% ± 2 (19 / 16 / 18) | 0 of 3 seeds | 0 of 3 seeds |
| **planner on Q-learning** | **71% ± 5** (76 / 71 / 67) | **69% ± 2** (71 / 67 / 70) | all 3 seeds | all 3 seeds |
| planner on PPO (10,000 games) | 89% ± 8 (98 / 85 / 83) | 94% ± 3 (97 / 93 / 92) | all 3 seeds | 2 of 3 seeds |

A linear model with 15 weights often ranks the best move wrong, but it seems to have a good
one among its first 10, and the simulation finds it. Its three seeds are also close to each
other. On random maps PPO is still the better base. Planning on Q-learning also wins
less than the longer PPO alone (80%), although the planner may try its moves in copies of the
real game and PPO alone may not.

```
python evaluate.py --agent planner --base approxq --model models/experiments/approxq_random_seed0.json --maps random --candidates 10
```

### 6. Case 3, hard mode: random waves

With `--random-waves` every game gets a new mix of enemies (see the game section),
so the agent cannot learn one build by heart. 100 test games, 3 seeds:

| agent | open map wins | open map score | random maps wins | random maps score |
|---|---|---|---|---|
| greedy | **17%** | **94** | **14%** | **91** |
| DQN (3,000 games, open) | 10% ± 8 (8 / 19 / 3) | 80 | – | – |
| PPO (3,000 games, open) | 2% ± 3 (0 / 0 / 6) | 27 | – | – |
| PPO (10,000 games, random maps) | 2% ± 1 | 38 | 5% ± 2 (3 / 6 / 5) | 46 |
| planner (that PPO + look-ahead) | 9% ± 5 (5 / 14 / 9) | 56 | 10% ± 5 (6 / 16 / 9) | 64 |

This is a negative result, and we report it as one. With fixed waves PPO and DQN
win the open map on 2 of 3 seeds; with random waves none of them beats the simple
greedy rule on average. The best single seeds (DQN 19%, planner 16%) are within the
noise of greedy. The PPO trained on random maps and random waves won 0% on the
unseen map.

Why we think it happens:

- With fixed waves there is one right answer per map and the networks find it.
  With random waves the best build depends on the enemies, the reward is much
  noisier, and the same training budget is not enough.
- The agent only sees the next wave in its input. A good build has to be ready for
  waves it cannot see yet, which is what greedy's "cover as much path as possible"
  rule does well.
- The look-ahead helps a little (PPO 5% → planner 10% on random maps), but it only
  checks the moves that the weak PPO policy suggests, and it does not know the waves
  after the next one either (it imagines new random ones).

Longer training and the whole list of waves in the input are the obvious next
steps. Result 7 tries the second, result 8 the first.

### 7. Case 3, showing the agent all the waves to come

With the same training budget as in result 6, `--see-waves` adds three more input grids
with the danger of all remaining waves, one per enemy type, with the extra health of
later waves included. Before, the agent only saw the next wave.

| agent | only the next wave | all the waves to come |
|---|---|---|
| PPO, open map | 2% ± 3, score 27 | 4% ± 3 (6 / 6 / 0), score 42 |
| DQN, open map | 10% ± 8, score 80 | 3% ± 1 (3 / 4 / 3), score 41 |
| PPO, random maps | 5% ± 2, score 46 | 7% ± 5 (4 / 13 / 4), score 47 |
| same PPO, tested on the open map | 2% ± 1, score 38 | 13% ± 10 (13 / 23 / 4), score 73 |

PPO improved a little, DQN got worse, and nothing beat greedy. More information alone
is not enough: the agent still has to find a decent defense from random moves, and with
waves that change every game the reward is too noisy for that.

### 8. Case 3, hard mode again, with more training and a better planner

Three changes, all tested on the same 100 random maps with random waves as in result 6
(3 seeds; greedy wins 14% there, 17% on the open map and 9% on the unseen map):

1. **Start from what works.** The PPO trained 30,000 games with *fixed* waves (result 2)
   was never trained in hard mode, but it already builds long mazes, and those help
   against every mix of enemies.
2. **Train it on in hard mode** (fine-tuning): 60,000 more games with random waves, a
   smaller learning rate (1e-4 instead of 3e-4) and 4 times more moves per update (4096),
   because the reward is noisy. For comparison, the same PPO from zero: 100,000 games
   in hard mode, 10 times the budget of result 6.
3. **A planner that averages over futures:** 10 moves tried, each in 4 imagined futures
   (`--rollouts 4`), the move with the best average. It still knows only the next wave.

| agent | random maps | open map | unseen map |
|---|---|---|---|
| greedy | 14% | 17% | 9% |
| best agent of result 6 (planner, PPO 10,000 games in hard mode) | 10% ± 5 | 9% ± 5 | – |
| PPO from zero, 100,000 games in hard mode | 18% ± 3 (15 / 21 / 18) | 49% | 1% |
| planner on it, 4 futures | 31% ± 5 (26 / 35 / 32) | 54% | 15% |
| PPO from fixed waves, no hard mode training | 23% ± 3 (26 / 20 / 23) | 45% | 16% |
| planner on it, 10 moves | 37% ± 3 (39 / 37 / 34) | 48% | 62% |
| planner on it, 10 moves, 4 futures | 44% ± 1 (45 / 45 / 43) | 56% | **76%** |
| **PPO fine-tuned in hard mode** | **31% ± 4** (34 / 32 / 26) | 57% | 30% |
| planner on it, 10 moves | 40% ± 5 (44 / 41 / 35) | 57% | 56% |
| **planner on it, 10 moves, 4 futures** | **45% ± 7** (45 / 52 / 39) | **60%** | 65% |

A game of the best agent against greedy is at the top of this page, case 3
(`results/hard_planner.gif` and `results/hard_greedy.gif`, made with
`python make_gif.py --agent planner --model models/experiments/ppo_random_waves_finetune_seed1.pt --candidates 10 --rollouts 4 --map random --random-waves --seed 1`).

What we learn from it:

- **Hard mode is no longer a negative result.** The best agent wins 45% of new random maps
  in hard mode, 3 times as often as greedy, and every single seed beats greedy by more than
  20 points.
- **Starting from the fixed-wave PPO matters more than training longer.** From zero, even
  100,000 games in hard mode give only 18%, about greedy's level. Fine-tuning the PPO that
  already builds mazes gives 31% with fewer games. Learning to build a maze is the hard
  part, and fixed waves teach it much faster, because there the reward is not noisy.
- **Fine-tuning helps PPO alone (23% → 31%) but hardly helps the planner (44% → 45%).**
  The planner already fixes many of the mistakes that fine-tuning fixes.
- **Imagining 4 futures beats imagining one:** +7 points on random maps (37% → 44%) and +14
  on the unseen map, with every seed. The move that is good on average is safer than the
  move that is good for one lucky draw of waves.
- **The limit.** A planner that cheats and sees the real future waves (only a check, not an
  agent) won 53% of 30 test games, against 47% for the fair planner on the same games. So
  not knowing the future costs only about 6 points. The other losses come from PPO's
  suggestions missing the right build, or from mixes of enemies that the gold cannot stop;
  we do not know how many hard mode games can be won at all.

```
python run_experiments.py --gpu --workers 6     # the two long trainings, 3 seeds each
python run_evaluations.py --gpu --workers 9     # their tests
python run_evaluations.py --hard-mode           # the tests of the fixed-wave PPO in hard mode
python evaluate.py --agent planner --model models/experiments/ppo_random_waves_finetune_seed0.pt --candidates 10 --rollouts 4 --random-waves --maps random
```

### Does it really learn?

`learning_check.py` tests the same agent before and after training, on the same games:

| agent (open map) | before training | after training |
|---|---|---|
| PPO | 0% wins, score −12 | 100% wins, score 118 |
| DQN | 0% wins, score −12 | 100% wins, score 118 |
| approximate Q-learning | 0% wins, score −32 | 0% wins, score 82 |

`tests/test_learning.py` checks this automatically on a small map.


### Human experiment

To put the agents' scores in context, we asked 13 people to play the same game. Every player played the open map with the same fixed waves used to test the agents, through the mouse interface of the game (human_play.py). The game saves every result to results/human_scores.csv, and human_vs_agents.py draws the chart below from such a file. The file with the players' games is not in this repository, so the numbers of this section cannot be recomputed from it. Players could play more than once. We therefore report two numbers for every person: the score of the first game, which shows how well a person plays without practice, and the score of the best game, which shows what practice gives.

In the first game, the mean score of the players was 33 (median 35), against 51 for the greedy rule, 82 for approximate Q-learning, 94 for PPO and 108 for DQN (means of three seeds on the open map). Only one of the 13 players (79) beat greedy in the first game. In the best game, the mean rises to 47, and three players beat greedy (79, 85 and 105). Players got better quickly with practice: one player improved from 6 to 85 in six games.

There were 27 games in total and one win, with a score of 105 (the maximum is 118). The win came in the player's sixth game, and this player is a member of our team, so it is not typical for a first-time player. The planner on top of PPO reaches 118 on this map.

We conclude that the trained agents play clearly better than a person who sees the game for the first time, and that a person who practices can come close to the best agents but, in our data, did not match them.

Limitations. The experiment is small: 13 people (at least one of them from our team), one map, fixed waves. We did not record whether a player used the hints of the coach agent.

![people against the agents on the open map](results/human_vs_agents.png)

*Scores on the open map. Bars and blue dots: agents (mean and single seeds). Red dots: people who lost, one dot per person. Green star: the one win. Black line: mean of the people.*

### Conclusions

1. RL finds defenses that a simple hand written rule does not: on the open map greedy
   always loses, and both networks can play perfectly.
2. Learning on random maps gives a strategy that carries over to new maps. PPO did
   this best (80% wins after 30,000 games, against 14% for greedy).
3. The results depend a lot on the seed. With one seed we could have reported anything
   from "PPO loses" to "PPO is perfect", which is why every experiment has 3.
4. With good features and stable updates, a linear model with 15 weights scores better
   than the hand written rule, but without look-ahead only the networks find perfect defenses.
5. Learning and planning work best together: PPO alone wins 80% of new maps, PPO plus
   a look-ahead with the game rules wins 99%. The same look-ahead takes linear Q-learning from
   21% to 71%.
6. When the enemies change every game (hard mode), agents trained only in hard mode
   barely reach the greedy rule, even with 100,000 games: the reward is too noisy to
   learn mazes from zero. Learning mazes first with fixed waves, then training on in hard
   mode, and planning over several imagined futures wins 45% of new random maps against
   greedy's 14%. Hard mode is still far from solved.
7. Check what the agent is allowed to know. Our first planner secretly used the real
   future waves and looked better than it is; a unit test now guards this.
8. People are a useful reference. On the open map, 13 players scored 33 on average in their first game (greedy: 51), and only one of 27 games was won (score 105, in a sixth game). Players improve quickly with practice, but the trained agents (DQN 108, planner 118) still play better.


**Limits:** only 3 seeds and one board size. On random maps PPO, and DQN with 2 of
3 seeds, were still improving at 30,000 games. In hard mode the best agent still loses more
than half of the games, and we do not know how many of those games can be won at all.

## Related work

Reinforcement learning has been used for tower defense games before, but almost
always in games where towers go on fixed spots next to a road that never changes:

| work | what it does | how our project differs |
|---|---|---|
| [Bergdahl, Sestini and Gisslén, CoG 2024](https://arxiv.org/abs/2406.07980) | RL for the high-level decisions in Plants vs. Zombies, combined with a scripted AI; the combination succeeds in 57% of 40 levels against 48% for the scripted AI alone | fixed lanes, no maze. They also found a general agent hard to train, and like us found that a learned agent works best together with a hand written one or with planning |
| [Harrison, Rivera, Stevens and Hogg, PACISE 2024](https://cs.millersville.edu/~chogg/static/papers/pacise2024-harrison_rivera_stevens_hogg-btdrl.pdf) | PPO in a balloon-popping tower defense game made in Unity; the path and the building areas change between games | the closest to our random maps, but the agent cannot change the path |
| [Andersen, Goodwin and Granmo, 2017](https://arxiv.org/abs/1712.06180) | a Tower Line Wars environment (from Warcraft III) with deep Q-learning | an early proof of concept with DQN only |
| [Green et al., 2019](https://arxiv.org/abs/1901.05431) | a tower defense testbed ("Attackers and Defenders") with a large discrete action space, used for curriculum learning | studies how to order the training levels, not where to build |
| [Dias et al., 2022](https://link.springer.com/10.1007/978-3-030-95305-8_10) | a neural network agent that plays a tower defense game through high-level actions | plays an existing game, no maze building |
| [Manolaki, master's thesis, 2020](https://pergamos.lib.uoa.gr/uoa/dl/object/2928827/file.pdf) | a tower defense game written for the thesis, with deep RL agents and a way to handle the large action space | the most similar setup: an own game and a large action space |
| [TowerMind, 2026](https://arxiv.org/abs/2601.05899) | a tower defense benchmark for language model agents, with DQN and PPO as baselines | about language models; fixed building spots and fixed roads |

What our project adds:

1. **Building a maze.** Walls change the enemies' shortest path, so the worth of a
   placement depends on everything else on the board. This is why the one-step greedy
   rule and the linear Q-learning agent lose the open map, and the networks can win it.
2. **New maps in every game.** The agents are tested on maps they never saw in
   training, and one map that was never used for training at all.
3. **Planning with the game as a model** (control by Monte-Carlo simulation, lecture 8)
   on top of a learned policy, compared with the policy alone on the same games.

## What we would do next

1. **A faster planner.** It plays every move it tries to the end of the game, in 4 imagined
   futures. Stopping each copy after the next wave and using the critic's value for the
   rest would make every check much cheaper, so it could try more moves and more futures
   in the same time. Drawing the futures from the `--see-waves` preview would make them
   closer to the real waves.
2. **Fine-tuning with the preview of the waves** (`--see-waves`). It did not help from zero
   (result 7), but the fine-tuned PPO already builds mazes, so it may now learn to use it.
3. **More seeds and longer tests** for the results that are close to the noise.

## Project structure

```
td/                  the game
  rules.py           costs, gold, lives, rewards
  enemies.py         enemy types, the 8 waves and the random waves (hard mode)
  maps.py            fixed maps and the random map generator
  paths.py           breadth first search distances and the shortest path
  legal.py           which placements are allowed
  coverage.py        tower range and coverage
  wave.py            plays a wave tick by tick
  observation.py     the board layers the networks see
  grid.py            the board: blocked cells, the path, action numbers, legal moves
  env.py             the environment: reset, step, waves, rewards
agents/
  baselines.py       random and greedy
  effects.py, features.py, approx_q.py    approximate Q-learning
  networks.py        the convolutional networks
  replay_buffer.py, dqn.py                DQN
  ppo.py, ppo_math.py   PPO and its formulas (GAE, clipped loss)
  planner.py         the planner: look-ahead in copies of the game
  scores.py          how much an agent likes each action (overlay, coach, planner)
  training.py        the play, train and evaluate loops
  loading.py         create, save and load agents
train.py, evaluate.py, play.py, human_play.py
human_play_buttons.py   human_play.py with "new game" and "close" buttons
human_vs_agents.py      the chart of the human experiment
demo.py              a menu that asks what to show and starts play.py or human_play.py
experiment_list.py, run_experiments.py   every training run and how to run it
run_evaluations.py   every test of results/evaluations.json (the planner)
summarize.py, charts.py, heatmaps.py, make_gif.py, compare_gif.py, learning_check.py
graphics/            only the drawing, nothing in the game or the agents depends on it
  window.py          the pygame window (GameView): keys, speed, one frame per draw
  siege/             the look: wizards and archers on towers, a castle, trolls
  art.py             drawing helpers for the siege look
  simple.py          plain shapes, used only by compare_gif.py
tests/               unit tests for the game, the agents and the learning
models/experiments/  the trained model of every run
results/             charts, heat maps, gifs, and the results of every run
```

Every Python file of the game and the agents is at most about 120 lines. To learn the code, follow
[STUDY_PLAN.md](STUDY_PLAN.md): the files in the order to read them, with questions
to check yourself. [STUDY_GUIDE.md](STUDY_GUIDE.md) explains the theory behind
every part (MDPs, BFS, Q-learning, DQN, PPO, planning) with the course lecture it
comes from, and links each idea to the lines of code that do it.

## Team

Mais Masri, Ahmad Kais and Raghad Arrabi.

| member | part |
|---|---|
| 1 | the game, the baselines, human play, the visualizations |
| 2 | value based RL: approximate Q-learning and DQN |
| 3 | policy based RL: PPO, the experiments and the analysis |

`DESIGN.md` lists the files each member owns.

## Tests

```
python -m unittest -v
```

39 tests: paths, legal placements, waves, random waves, observations, the agents,
the action scores, the planner (it must not change the real game, and it must not know
the future random waves), and a test that approximate Q-learning really improves with
training.

## References

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018.
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015.
- van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.
- Huang and Ontañón, *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*, FLAIRS 2022.
- Tesauro and Galperin, *On-line Policy Improvement using Monte-Carlo Search*, NeurIPS 1996.
- The course slides, lectures 1–3 and 5–10 (from the DeepMind x UCL Reinforcement Learning Lecture Series, 2021).
