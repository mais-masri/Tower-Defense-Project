# Study guide: the theory, then the code

This guide goes through every idea the project uses. Each section first explains the
theory, then shows where it is in the code (the links open the exact lines on GitHub).
At the end of each part there are questions to check yourself, with the answers hidden
under "answer".

Every part starts with **Course:**, the lecture it comes from (the number printed
on the slides), so you can go back to them. A few small implementation details are not in the slides;
they are marked **(not in the slides)** with a one-line explanation you can give if
the lecturer asks.

[STUDY_PLAN.md](STUDY_PLAN.md) says in what order to read the files; this guide says
*why* the code is the way it is. The numbers in the results come from the
[README](README.md#results).

## Contents

1. [The game as a Markov decision process](#part-1-the-game-as-a-markov-decision-process)
2. [The rules in code: paths, legal moves, waves](#part-2-the-rules-in-code-paths-legal-moves-waves)
3. [What the agent sees: the observation](#part-3-what-the-agent-sees-the-observation)
4. [Baselines: random and greedy](#part-4-baselines-random-and-greedy)
5. [Value based RL: Q-learning and approximate Q-learning](#part-5-value-based-rl-q-learning-and-approximate-q-learning)
6. [The neural network](#part-6-the-neural-network)
7. [DQN](#part-7-dqn)
8. [Policy gradients and PPO](#part-8-policy-gradients-and-ppo)
9. [The training loop and testing](#part-9-the-training-loop-and-testing)
10. [Model based planning: the planner](#part-10-model-based-planning-the-planner)
11. [How the experiments were run](#part-11-how-the-experiments-were-run)
12. [The other scripts, the graphics and the tests](#part-12-the-other-scripts-the-graphics-and-the-tests)
13. [Cheat sheet: concept → file and lecture](#part-13-cheat-sheet-concept--file-and-lecture)

---

## Part 1: The game as a Markov decision process

**Course:** lectures 1–3 (the RL problem, MDPs, returns, discounting, the Bellman equation). Partial observability is mentioned in lecture 1.

### Theory

Reinforcement learning works on a **Markov decision process (MDP)**, written
$(S, A, P, R, \gamma)$:

- $S$: the states. A state must hold everything needed to predict what happens next
  (the **Markov property**: the future depends only on the present state, not on how we
  got there).
- $A$: the actions.
- $P(s' \mid s, a)$: the transition, the chance of ending in state $s'$ after action
  $a$ in state $s$.
- $R(s, a)$: the reward.
- $\gamma \in [0, 1)$: the discount, how much a reward later is worth compared with
  one now.

The agent follows a **policy** $\pi(a \mid s)$. Its goal is the largest expected
**return**, the discounted sum of the rewards to come:

```math
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
```

A game that ends is an **episode**. Our episodes always end: after 8 waves, or
earlier when the lives run out.

### Our game as an MDP

| MDP part | in our game | code |
|---|---|---|
| state | walls, towers, rocks, gold, lives, wave number, the waves to come | the fields set in [`reset()`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L47-L64) |
| actions | 217 numbers: a wall on one of 108 cells, a tower on one of 108 cells, or start the wave | [`td/grid.py` L4–5, L23–33](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/grid.py#L23-L33) |
| transition | a placement changes the board; "start the wave" plays the wave | [`step()`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L66-L82), [`run_wave()`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L84-L102) |
| reward | +1 per enemy killed, −2 per life lost, 0 for a placement | [`env.py` L92](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L92), [`td/rules.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/rules.py) |
| discount | 0.99 for DQN and PPO, 0.95 for approximate Q-learning | the agents' `__init__` |
| episode end | lives = 0 (lost) or all 8 waves done (won) | [`env.py` L94–98](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L94-L98) |

The environment has the same interface as OpenAI Gym:
`obs = env.reset()` and `obs, reward, done, info = env.step(action)`. Every agent and
every script uses only these two functions, so any agent can play any map.

**Important points:**

- **The rewards are sparse and delayed.** A wall gives 0 reward. Its worth only shows
  when the wave is played, many actions later. That is the **credit assignment
  problem**, and it is why we need methods that look at future rewards
  ($\gamma$ close to 1).
- **With fixed waves the game is deterministic**: the same moves always give the same
  result. Then $P$ is 1 for one next state and 0 for every other.
- **With `--random-waves` it is stochastic and only partly observable.** The agent sees
  only the next wave ([`observation.py` L37–39](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/observation.py#L37-L39)),
  but the result depends on waves it can't see. Strictly this is a **POMDP** (partially
  observable MDP). `--see-waves` gives it the danger of all the waves to come, which
  makes the state Markov again (see Part 3).
- **The maximum score is 118.** The fixed waves have 6+10+14+10+22+16+16+24 = 118
  enemies; killing all of them without losing a life gives 118.

### The numbers of the game

All of them are in one file, [`td/rules.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/rules.py):
12 starting gold, +7 gold after every wave, 10 lives, a wall costs 1 and a tower 4,
and a tower reaches every cell with $dr^2 + dc^2 \le 5$ (about 2 cells) and does 1
damage per tick.

The enemy types and the 8 fixed waves are in [`td/enemies.py` L6–25](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/enemies.py#L6-L25):

| type | health | ticks per step | lives it costs |
|---|---|---|---|
| runner | 4 | 1 (fast) | 1 |
| soldier | 10 | 2 | 1 |
| tank | 30 | 3 (slow) | 2 |

Enemies get 15% more health in every wave: `hp = hp * (1 + 0.15 * wave)`
([L32](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/enemies.py#L32)).

### Randomness: random maps and random waves

These make the game harder, and test whether the agent **generalizes** (plays well on
games it never saw) or only **memorizes** one build.

- **Random maps** ([`random_map`, `td/maps.py` L74–85](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/maps.py#L74-L85)):
  each cell outside the edge columns is a rock with chance 12%. The spawn is on the
  left edge and the base on the right. It draws again until the base can be reached
  (rejection sampling).
- **Random waves** ([`make_random_waves`, `td/enemies.py` L74–92](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/enemies.py#L74-L92)):
  each wave gets a "danger budget" = 1.7 × the danger of the fixed wave with the same
  number. The danger of one enemy is
  ```math
  \text{threat} = \frac{\text{health}}{\text{ticks per step}} \times \text{lives it costs}
  ```
  ([`threat`, L60–64](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/enemies.py#L60-L64)),
  so runner = 4, soldier = 5, tank = 20. Two random types share the budget
  (30% to 70% each), or 30% of the time one type takes all of it. No more than 30 of a
  type. 1.7 was tuned so greedy wins about as often as with the fixed waves.
- **Seeds.** The environment has its own `random.Random(seed)`
  ([`env.py` L34](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L34)),
  so with the same seed you get the same maps and waves. Every test uses seed 1000, so
  every agent is tested on exactly the same games.

<details><summary>Questions</summary>

1. Why does placing a wall give reward 0, and how can the agent still learn that walls are good?
   *Answer:* the reward only comes when the wave is played. Methods that estimate the
   return (Q-values, the critic, GAE) pass the reward back to the earlier actions
   through $\gamma$.
2. Why is the game a POMDP with random waves?
   *Answer:* what will happen depends on future waves that are not in the observation.
3. What is the maximum score with the fixed waves, and why?
   *Answer:* 118, one point for each of the 118 enemies and no lives lost.
</details>

---

## Part 2: The rules in code: paths, legal moves, waves

**Course:** this part is the game, not RL. BFS is a standard graph algorithm **(not in the slides)**. Action masking is **(not in the slides)** either: it only means that the agent chooses among the legal moves.

### Theory: breadth-first search (BFS)

Enemies always walk the **shortest path** from the spawn to the base, so the path
changes when you build. On a grid where every step costs 1, BFS finds the shortest
distances. Start at the target with distance 0, then visit the neighbours level by
level with a queue (first in, first out). Each cell gets distance = the distance of
the cell it was found from + 1. That costs $O(\text{cells})$.

The project runs BFS **from the base**, not from the spawn. That gives the distance
from *every* cell to the base (a **distance field**) in one pass. The path is then
easy: from the spawn, keep stepping to a neighbour whose distance is one less, until
you reach 0.

### Code

- [`distance_field`, `td/paths.py` L11–34](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/paths.py#L11-L34):
  the BFS. It uses `deque` (the queue), −1 means "can't be reached", and it turns the
  numpy array into plain lists first because they are faster for single cells.
- [`shortest_path`, L37–54](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/paths.py#L37-L54):
  follows the distances down. When there is a tie, the order of `MOVES` (up, down,
  left, right) decides, so the path is always the same for the same board
  (**determinism**).
- [`update_path`, `td/grid.py` L17–21](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/grid.py#L17-L21):
  runs both after every change. It also clears the cached legal moves and adds 1 to
  `version` (see the caching below).

### Theory: action masking

Many of the 217 actions are illegal at a given moment: the cell is taken, there is
not enough gold, or the building would **cut the enemies off** completely. The rule
that the path must stay open keeps the game fair. An agent must never pick an
illegal action, so we give it a **mask** (True = allowed) and every agent only
chooses among the legal actions. Masking is much better than punishing illegal
moves: the agent doesn't waste its experience learning what isn't allowed.

### Code

- [`legal_mask`, `td/legal.py` L28–44](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/legal.py#L28-L44).
  "Start the wave" is always legal. A cell is legal if it is free
  ([`is_free`, L15–18](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/legal.py#L15-L18))
  and blocking it doesn't cut the path.
- **The speed-up at L37–39:** blocking a cell that is *not* on the current path can
  never cut the enemies off, because the current path still works. So the expensive
  BFS check ([`path_if_blocked`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/legal.py#L21-L25))
  only runs for the cells on the path, about 12 instead of 108.
- **Caching:** [`grid.py` L41–44](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/grid.py#L41-L44)
  works out the mask once per state and keeps it until the board changes.
- **Action numbers** ([`encode` / `decode`, L23–33](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/grid.py#L23-L33)):
  wall on cell $i$ = $i$, tower on cell $i$ = $108 + i$, start = 216, where
  $i = \text{row} \times 12 + \text{column}$. The network's outputs use exactly this
  order (Part 6).

### Theory and code: playing one wave

The wave is a small **simulation, tick by tick**
([`simulate_wave`, `td/wave.py` L34–73](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/wave.py#L34-L73)).
In every tick:

1. Every 2 ticks the next enemy of the wave comes in at the spawn (L45–46).
2. Every tower shoots **one** enemy in its range, the one closest to the base, that is
   the one with the highest `step` ([`pick_target`, L22–31](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/wave.py#L22-L31)).
   Shooting the one that is furthest along is the usual tower defense rule, because it
   is the most dangerous.
3. Dead enemies are counted as kills and removed (L57–59).
4. The others count down `wait`. At 0 they move one cell and `wait` starts again from
   `delay` (L60–63). That is how a tank moves only every 3 ticks.
5. An enemy that reaches the last cell of the path (the base) costs `damage` lives
   (L64–65).

[`towers_per_cell`, L10–19](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/wave.py#L10-L19)
works out once per wave which towers reach each cell of the path, so the inner loop
doesn't have to.

`on_tick` (L70–71) is a **callback**: the game window passes a drawing function, and
training passes nothing. So the same rules are used for fast training and for the
animated game, and the drawing code doesn't need to know the rules.

**Why walls matter even though they don't shoot:** they make the path longer, and a
longer path that goes past towers means more ticks in range, so more damage. This is
the "exposure" of Part 4. The best defenses build a **corridor** (a maze) that walks the
enemies past the same towers twice.

<details><summary>Questions</summary>

1. Why run BFS from the base and not from the spawn?
   *Answer:* one BFS gives the distance from every cell to the base, which is all you
   need to follow the path, and the same field is also an input for the network
   (the "distance" layer).
2. Why only check cells on the path when testing if a placement cuts the enemies off?
   *Answer:* blocking a cell off the path leaves the current path open, so a path
   still exists.
3. Which enemy does a tower shoot, and why?
   *Answer:* the one in range that is furthest along the path; it is the closest to
   costing lives.
</details>

---

## Part 3: What the agent sees: the observation

**Course:** the state and its features (lecture 7, function approximation) and the inputs of deep RL agents (lecture 10).

### Theory

The network doesn't get Python objects but an **observation tensor**. A good
observation for a grid game is a **stack of images** with the size of the board, one
**channel** per kind of information, like the RGB channels of a photo. Then a
convolutional network (Part 6) can see where things are relative to each other. Every
channel is **normalized** to about 0 to 1, because networks learn badly when inputs
have very different sizes.

Numbers about the whole game (gold, wave number) are **copied into every cell** of
their own channel. Then the network can use them at every cell.

### Code

[`make_observation`, `td/observation.py` L19–40](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/observation.py#L19-L40),
14 channels of 9 × 12:

| # | channel | value | normalized by |
|---|---|---|---|
| 0–2 | rocks, walls, towers | 1 where there is one | – |
| 3–4 | spawn, base | 1 on that cell | – |
| 5 | path | 1 on every cell of the enemies' path | – |
| 6 | coverage | how many towers reach the cell | ÷ 4, at most 1 |
| 7 | distance | steps to the base (the BFS field) | ÷ 108 |
| 8 | gold | everywhere | ÷ 20, at most 1 |
| 9 | wave | everywhere | ÷ 8 |
| 10 | lives | everywhere | ÷ 10 |
| 11–13 | runners, soldiers, tanks in the next wave | everywhere | ÷ 10 |

Channels 5–7 are **hand made features**: the network could work them out from
channels 0–4, but giving them makes learning easier. The ablation in result 4 hides
them (`--hide path distance`, `--hide coverage`) and PPO still learned, so the network
can work them out itself. The hiding is done in
[`env.py` L110–111](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L110-L111).

Known limit: gold above 20 looks the same as 20 (L34).

**`--see-waves`** adds 3 channels
([`future_threat`, L43–57](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/observation.py#L43-L57)):
for each enemy type, the total danger of all the waves still to come (with the
health growth of later waves), divided by the danger of a whole random game. This is
the information a player would need to plan for the waves after the next one.
[`env.py` L112–113](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/env.py#L112-L113)
adds them, so the observation has 17 channels.

<details><summary>Questions</summary>

1. Why copy the gold into every cell of a channel?
   *Answer:* a convolution only sees nearby cells, so a number about the whole game
   must be in every cell for every part of the network to use it.
2. What did the ablation that hid the path and distance channels show?
   *Answer:* PPO still learned (100% on the open map), so the network works out the
   path from the walls and towers by itself.
</details>

---

## Part 4: Baselines: random and greedy

**Course:** no RL theory is needed here. Greedy is a hand written rule that looks one move ahead.

### Theory

A **baseline** is a simple agent we compare with. Without one, "PPO wins 80%" means
nothing. The random agent shows the floor. The greedy agent is a **hand written
heuristic** that a person could think of: it shows whether learning finds something a
simple rule doesn't. It is **greedy** because it looks only one move ahead and takes
whatever is best right now, without planning.

### Exposure, the idea behind greedy

The **exposure** of a path is how many tower shots an enemy walking it can get, one
tick per cell:

```math
\text{exposure} = \sum_{c \,\in\, \text{path}} \text{coverage}(c)
```

where coverage$(c)$ is the number of towers that reach cell $c$
([`exposure`, `td/coverage.py` L33–41](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/coverage.py#L33-L41),
[`coverage_grid`, L24–30](https://github.com/mais-masri/Tower-Defense-Project/blob/main/td/coverage.py#L24-L30)).
A tower adds exposure by covering cells of the path. A wall adds exposure only if the
longer path goes through covered cells.

### Code

- [`placement_effects`, `agents/effects.py` L19–41](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/effects.py#L19-L41):
  for every legal placement, what it *would* change (the new path, how much longer it
  is, the exposure gain), worked out **without changing the game**. This is a
  **one-step model** of the game.
- [`GreedyAgent`, `agents/baselines.py` L20–32](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/baselines.py#L20-L32):
  picks the placement with the most **exposure gain per gold**. When nothing it can
  buy has a gain above 0, it starts the wave.
- [`RandomAgent`, L15–17](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/baselines.py#L15-L17):
  any legal action.

**Why greedy loses the open map** (0% wins, score 51): it puts each tower where it
covers the most path *right now*. It never builds a corridor, because one wall alone
gains almost nothing; only many walls together pay off. Looking one step ahead can't
find a plan whose reward comes only after several steps. That is the gap RL fills.

<details><summary>Questions</summary>

1. Why can't greedy find the corridor build?
   *Answer:* every single wall of a corridor gains almost no exposure alone. The value
   only appears after several moves, and greedy looks one move ahead.
2. Why divide the gain by the cost?
   *Answer:* gold is the limit; the question is the most defense per gold, not the
   most per action.
</details>

---

## Part 5: Value based RL: Q-learning and approximate Q-learning

**Course:** lecture 5 (TD learning), lecture 6 (ε-greedy, Q-learning, on- and off-policy), lecture 7 (linear function approximation with features).

### Theory: value functions and the Bellman equation

The **action value** $Q^\pi(s, a)$ is the expected return when you take action $a$ in
state $s$ and follow $\pi$ after that. The best one, $Q^*$, satisfies the **Bellman
optimality equation**:

```math
Q^*(s, a) = \mathbb{E}\left[ r + \gamma \max_{a'} Q^*(s', a') \right]
```

If you know $Q^*$, the best policy is simply $\pi^*(s) = \arg\max_a Q^*(s, a)$.

**Q-learning** learns $Q^*$ from experience with a **temporal difference (TD)**
update: after a step $(s, a, r, s')$, move $Q(s,a)$ towards the **TD target**
$r + \gamma \max_{a'} Q(s', a')$:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha \underbrace{\left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]}_{\text{TD error } \delta}
```

It is **off-policy**: it learns the value of the best policy while it acts with a
different one (with random moves). It **bootstraps**: the target uses its own current
guess $Q(s', a')$. At the last step of an episode there is no $s'$, so the target is
just $r$.

### Theory: exploration with ε-greedy

If the agent always takes the action it currently thinks is best, it never finds out
whether other actions are better (the **exploration versus exploitation** trade-off).
**ε-greedy**: with probability ε take a random legal action, otherwise the best one.
ε starts at 1 (all random) and goes down **linearly** to 0.05 over the first 60% of
the training games:

```math
\varepsilon = \varepsilon_\text{start} + \min\left(1, \frac{\text{episode}}{\text{decay episodes}}\right)(\varepsilon_\text{end} - \varepsilon_\text{start})
```

Code: [`approx_q.py` L44–46](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/approx_q.py#L44-L46),
the same in [`dqn.py` L42–44](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/dqn.py#L42-L44);
the 60% is set in [`agents/loading.py` L26–35](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/loading.py#L26-L35).
In tests `greedy=True` turns the random moves off.

### Theory: approximate Q-learning

A table with one $Q$ per (state, action) is impossible here: there are far too many
boards. **Function approximation** replaces the table with a function that
**generalizes** between similar states. The simplest is a **linear** one over
**features** $f_i(s, a)$, numbers we design to describe an action:

```math
Q(s, a) = \sum_i w_i \, f_i(s, a)
```

The update is the same TD error, now applied to the weights (it is gradient descent on
$\frac{1}{2}\delta^2$, with the target treated as a constant):

```math
w_i \leftarrow w_i + \alpha \, \delta \, f_i(s, a)
```

Done online, one step at a time, this was unstable in our game: steps that follow each
other are similar, and the target moves with every update. So we use the two ideas of
DQN (Part 7 explains them): a **replay buffer** (learn from a random batch of old steps)
and **target weights** (a copy that changes only every 500 steps). The README shows the
score of each version.

### Theory: the deadly triad

Lecture 7 says learning **may diverge** when these three are combined:

1. **Function approximation:** one weight is shared by many states, so fixing one state
   can spoil another. (With a table, each state has its own number.)
2. **Bootstrapping:** the target $r + \gamma \max_{a'} Q(s', a')$ uses our own guess.
3. **Off-policy learning:** we learn about the greedy policy from the data of another one
   (random moves, old games in the buffer).

**Example from the slides.** Two states share one weight: $v(s) = w$ and $v(s') = 2w$, with
reward 0. Updating only $s$ gives $w \leftarrow w + \alpha (2\gamma - 1) w$. For
$\gamma > \frac{1}{2}$ the weight grows forever: raising $v(s)$ raises its own target
twice as much.

Our agent has all three parts. Online it was unstable (4 / 12 / 49 on 3 seeds). The **target
weights** hold the target still for 500 steps, which breaks that feedback loop (lecture 10).
The **replay buffer** makes the steps in a batch less similar, but it does *not* remove the
triad: old data is even more off-policy. The new features fixed a different problem, the
weak play. DQN has the same three parts, which is why it needs a target network too. PPO is
on-policy, so it avoids the third part.

### Code

- **The features** ([`all_features`, `agents/features.py` L39–78](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/features.py#L39-L78)):
  - for a placement: `wall` or `tower` (an indicator, works like a bias per action
    type), `ready-gain` (how much more of the next wave the towers could kill, per
    gold), `shots-gain` (exposure gain per gold), `path-gain` (how many cells longer
    the path gets), `cell-coverage` (how many towers already reach this cell),
    `build-ready` and `build-shots` (how ready the defense is after it);
  - for "start the wave": `start`, `start-ready` (how ready the defense is now) and
    `start-shots`;
  - for both: the wave number and the lives (`build-wave`, `start-lives`, ...), with
    separate weights for building and starting. Without these a placement had nearly the
    same value in a good position and in a lost one.
  - `readiness` ([L25–36](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/features.py#L25-L36))
    guesses which share of the next wave the towers can kill: each enemy gets
    shots × its delay hits, compared with its health.
  - The comment about gold at the top is a real lesson: an earlier version had gold as a feature, and
    the agent learned that cheap walls are good only because they leave gold over.
    **Features can teach the wrong thing.**
- **The update** ([`update` and `train_step`, `agents/approx_q.py` L74–101](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/approx_q.py#L74-L101)):
  `update` stores the step, `train_step` takes a random batch. `target = r`, plus
  `gamma * max Q_target(s', a')` if not done, `diff` is $\delta$, and the gradient is the
  batch average of `-diff * f_i`. `adam_step` turns it into a step for each weight.
- **Reward scaling** (`reward_scale = 0.1`): a wave can give about 30 reward; scaling
  it down keeps the Q-values and the weight updates small and stable. DQN and PPO do
  the same.
- **The cache** ([`feature_table`, L48–59](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/approx_q.py#L48-L59)):
  working out the features is slow, so it is done once per state. The key is the game
  object *and* its `version`, because two different games can have the same version
  number (that was a real bug, fixed and tested in
  [`tests/test_agents.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_agents.py#L38-L43)).
- The weights are saved as JSON with their feature names, so you can open
  `models/experiments/approxq_open_seed0.json` and read what it learned.

### Result and why

Approximate Q-learning scores better than greedy on the open map (82 against 51, the same
with all 3 seeds) but still never wins it. On new random maps it wins 21%. A
**linear** model can only add up feature values; it cannot express "this wall is good
*because* of the other walls and towers". A corridor is exactly that kind of
interaction. The features also come from the same one-step view as greedy. This is the reason to move to neural networks,
which learn their own features from the raw board.

<details><summary>Questions</summary>

1. Write the approximate Q-learning update and point to each part in `update()`.
   *Answer:* $w_i \leftarrow w_i + \alpha[r + \gamma \max Q(s',a') - Q(s,a)] f_i$:
   `target` and `diff` in `train_step`, the step on the weights in `adam_step`.
2. Why is Q-learning off-policy?
   *Answer:* the target uses the max over the next actions (the best policy) while the
   agent acts ε-greedily.
3. Why does a linear model fail to find the corridor?
   *Answer:* the value of a wall depends on the other buildings (an interaction), and a
   weighted sum of features can't express that.
4. What is the deadly triad, and where is it in our project?
   *Answer:* function approximation + bootstrapping + off-policy learning. Linear
   Q-learning and DQN have all three. Linear Q-learning was unstable online (4 / 12 / 49);
   with replay, target weights and better features all 3 seeds reach 82.
5. Which of our changes attacks the triad?
   *Answer:* mainly the target weights: they stop the target from moving with every update.
   We added replay at the same time, so we did not measure each one alone.
</details>

---

## Part 6: The neural network

**Course:** lecture 10 (deep RL: a neural network as the function approximator, convolutional networks for images). Dilated convolutions and global average pooling are **(not in the slides)**: they are just ways to let every cell see the whole board.

### Theory: convolutional networks

A **convolution** slides a small filter (3 × 3 here) over the board. The same weights
are used at every cell (**weight sharing**), so something learned in one corner works
everywhere. That fits a board game: a corridor is a corridor wherever it is.

- **Receptive field**: how far a cell can "see". One 3 × 3 convolution sees 1 cell in
  every direction. A **dilated** convolution spreads the 3 × 3 filter out (dilation 2
  skips one cell between taps), so it sees further with the same number of weights.
  Our three layers (dilation 1, 2, 4) give a receptive field of
  $1 + 2(1 + 2 + 4) = 15$ cells, more than the 12-cell board width.
- **Global average pooling**: the average of each channel over the whole board gives
  one vector that sums up the board.
- **Fully convolutional**: no layer depends on the board size, so the same weights work
  on any map. The output for every cell comes from a 1 × 1 convolution.

### Code

[`agents/networks.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/networks.py):

- [`Trunk`, L14–29](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/networks.py#L14-L29):
  3 convolutions with 64 channels and dilation 1, 2 and 4, each with ReLU. Then the
  board average goes through a linear layer and is **added to every cell** (L26–28),
  so each cell knows about the whole game. It returns the per-cell features and the
  board summary.
- [`QNetwork`, L38–47](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/networks.py#L38-L47)
  (DQN): a 1 × 1 convolution gives 2 numbers per cell (the wall value and the tower
  value), and a linear layer on the summary gives the "start the wave" value.
- [`ActorCritic`, L50–62](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/networks.py#L50-L62)
  (PPO): the same outputs, used as action scores (**logits**), plus a **value head**
  $V(s)$ on the summary.
- [`all_actions`, L32–35](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/networks.py#L32-L35):
  flattens (2 × 9 × 12) + 1 = 217 outputs **in the same order as the action numbers**
  of `encode` (walls, then towers, then start). So output $i$ is action $i$.

Input 14 (or 17) × 9 × 12 → 64 channels → 217 outputs. With the shared trunk, actor
and critic learn from the same features.

The ablation "DQN with a small network" (32 channels, a training step every 2 moves)
never won: **capacity matters**.

<details><summary>Questions</summary>

1. Why does the same network work on a 9 × 12 map and on a 6 × 6 map?
   *Answer:* every layer is a convolution or works on the board average; none has a
   size that depends on the board (`tests/test_networks.py` checks it).
2. How far does one cell see after the trunk?
   *Answer:* 15 cells from the convolutions, plus the whole board through the average.
</details>

---

## Part 7: DQN

**Course:** lecture 10 (experience replay, target networks, double Q-learning) and lecture 6 (double Q-learning). The Huber loss, the Adam optimizer and gradient clipping are **(not in the slides)**: standard deep learning details from the DQN paper.

### Theory

**DQN** (Deep Q-Network, Mnih et al. 2015) is Q-learning with a neural network as
$Q$. The loss is the squared TD error:

```math
L(\theta) = \left( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \right)^2
```

Plain Q-learning with a network is unstable. DQN adds two fixes:

1. **Replay buffer.** Steps that follow each other are very similar (correlated), and
   training on them in order makes the network forget and swing. DQN stores the last
   N transitions $(s, a, r, s', \text{done})$ and trains on **random batches** from
   them. That breaks the correlation and uses each experience many times.
2. **Target network** $\theta^-$. If the target uses the same network you are
   training, every update moves the target too, like chasing your own tail. DQN keeps
   a copy of the network for the target and copies the weights over only every C
   steps.

And one improvement:

3. **Double DQN** (van Hasselt et al. 2016). Taking the max over noisy estimates is
   biased upwards (**overestimation**): the max picks up the noise. Double DQN uses the
   online network to **pick** the next action and the target network to **score** it:
   ```math
   y = r + \gamma \, Q_{\theta^-}\!\left(s', \arg\max_{a'} Q_\theta(s', a')\right)
   ```

### Code

- **Replay buffer** ([`agents/replay_buffer.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/replay_buffer.py)):
  numpy arrays used as a **ring buffer** (`pos = (i + 1) % capacity`, L27): when it is
  full the oldest transition is overwritten. It also stores the **legal mask of the
  next state** (L17), needed for the target. `sample` takes random indices (L30–33).
- **Acting** ([`act`, `agents/dqn.py` L51–60](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/dqn.py#L51-L60)):
  ε-greedy, and the best action is searched **only among the legal ones**.
- **Remember and train** ([`remember`, L62–68](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/dqn.py#L62-L68)):
  store the step, train once per step after 1000 warm-up steps (so the buffer has some
  variety first), and copy the weights to the target network every 500 steps (L67–68).
- **The training step** ([`train_step`, L70–95](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/dqn.py#L70-L95)):
  - L79: $Q_\theta(s, a)$ of the actions that were taken (`gather` picks one column
    per row).
  - L81: the target network's values, with **illegal next actions set to −10⁹** so the
    max can never pick them. Without that, the target would use the value of a move
    that can't be made.
  - L82–86: double DQN: the online net chooses (`argmax`), the target net scores it.
  - L88: plain DQN (the `--no-double` ablation).
  - L89: `target = r + γ (1 − done) next_value`. `(1 − done)` drops the future at the
    end of the game.
  - L91: the **Huber loss** (`smooth_l1_loss`) **(not in the slides)**: the squared TD
    error of the slides for small errors, but linear for big ones, so a few huge
    errors can't blow up the gradient.
  - L94: **gradient clipping** to norm 10, for the same reason.
  - `torch.no_grad()` (L80) means the target is a constant: no gradient flows through
    it, as in the formula.
- **Settings** (L17–20): learning rate 3·10⁻⁴ (Adam), γ = 0.99, batch 64, buffer
  20,000, ε from 1 to 0.05.

### Results

DQN found a perfect defense on the open map with 2 of 3 seeds, and on the unseen map
(trained there) with all 3. On random maps it learned much more slowly than PPO (18%
wins against 51% after 10,000 games, 37% against 80% after 30,000). Without double DQN it did *better* on the open map: here the
overestimation seems small.

<details><summary>Questions</summary>

1. What problem does each one solve: the replay buffer, the target network, double DQN?
   *Answer:* correlated samples; a moving target; overestimation from the max.
2. Why mask illegal actions in the target, and not only when acting?
   *Answer:* the max in the target must be over actions that can really be taken next,
   otherwise the target uses the value of an impossible move.
3. What does `(1 - dones)` do?
   *Answer:* at the end of the game there is no future, so the target is only the reward.
</details>

---

## Part 8: Policy gradients and PPO

**Course:** lecture 9 (policy gradients, REINFORCE, the baseline, the softmax policy, actor-critic, the advantage, trust regions; the slide names PPO) and lecture 5 (mixing multi-step returns with λ, which is what GAE does). The exact clip formula and the entropy bonus are **(not in the slides)**; both are explained below.

### Theory: learning the policy directly

Value-based methods learn $Q$ and then act on it. **Policy gradient** methods learn the
policy $\pi_\theta(a \mid s)$ itself, as a probability for every action. The
**policy gradient theorem** says how to improve it:

```math
\nabla_\theta J(\theta) = \mathbb{E}\left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, A_t \right]
```

In words: make actions that turned out **better than expected** more likely and the
others less likely. $A_t$ is the **advantage**, how much better action $a_t$ was than
the average in that state, $A(s,a) = Q(s,a) - V(s)$. Subtracting $V(s)$ (a
**baseline**) doesn't change the expected gradient but makes it much less noisy.

**Actor-critic**: the *actor* is the policy, and the *critic* learns $V(s)$ to give the
baseline. Our `ActorCritic` network has both heads (Part 6).

**Masked softmax**: the policy is a softmax over the logits. Setting the logits of
illegal actions to −10⁹ makes their probability 0
([`ppo.py` L43–47](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py#L43-L47)).

### Theory: GAE (generalized advantage estimation)

How do you estimate $A_t$? The one-step TD error
$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ has little variance but is biased when
$V$ is wrong. The full Monte Carlo return minus $V$ is unbiased but very noisy. **GAE**
(Schulman et al. 2016) mixes them with a parameter $\lambda$:

```math
\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)
```
```math
A_t = \delta_t + \gamma \lambda (1 - d_t) A_{t+1}
```

$\lambda = 0$ gives the TD error, $\lambda = 1$ gives Monte Carlo. We use
$\lambda = 0.95$. This is the same idea as the mixed multi-step returns of lecture 5
(an exponentially weighted mix of 1-step, 2-step, ... returns), applied to the advantage. It is computed **backwards** through the rollout. The **return
target** for the critic is $A_t + V(s_t)$.

Code: [`compute_advantages`, `agents/ppo_math.py` L12–26](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo_math.py#L12-L26).
`delta` (L22) and `running` (L23) are the two formulas exactly. `not_done` stops the
sum from crossing into the next game. `last_value` is $V$ of the state after the last
step of the rollout (0 if the game ended there), see
[`learn`, `ppo.py` L81–85](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py#L81-L85).

### Theory: PPO, the clipped objective

The policy gradient is only correct near the policy that collected the data. One big
step can ruin the policy, and then the new data is bad too (lecture 9: "bad policies
lead to bad data"). Lecture 9's answer is a **trust region**: keep the new policy close
to the old one, for example by maximizing $J(\theta) - \eta \, \text{KL}(\pi_\text{old} \| \pi_\theta)$.
The slide names TRPO and PPO as methods that do this. **PPO** (Schulman et al. 2017)
does it in a simpler way, with a clip instead of the KL term. With the **probability
ratio**

```math
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}
```

the actor loss is

```math
L^\text{clip} = -\mathbb{E}\left[ \min\left( \rho_t A_t, \ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t \right) \right]
```

With $\epsilon = 0.2$: once an action's probability has gone up (or down) by 20%,
pushing it further gives no more gain, so the update stops there. The min makes it a
**pessimistic** bound: the clip can make the objective worse, never better. This lets
PPO safely do **several epochs** of updates on the same data.

The full loss adds the critic and an **entropy bonus**:

```math
L = L^\text{clip} + c_v \left(V_\theta(s_t) - G_t\right)^2 - c_e \, H\!\left(\pi_\theta(\cdot \mid s_t)\right)
```

The entropy $H$ **(not in the slides)** is high when the policy is unsure (all actions
about equally likely) and 0 when it is certain. Rewarding it a little ($c_e = 0.01$)
keeps the policy from becoming certain too early, which keeps it **exploring**. PPO
explores by sampling from its own policy, not with ε.

### Code

- [`ppo_loss`, `agents/ppo_math.py` L29–39](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo_math.py#L29-L39):
  the ratio from log-probabilities (`exp(new - old)`, L34, more stable than dividing),
  the clip (L35), the min and the minus sign (L36), the critic MSE (L37), the entropy
  (L38), all together with $c_v = 0.5$, $c_e = 0.01$ (L39).
- [`PPOAgent`, `agents/ppo.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py):
  - [`sample`, L56–62](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py#L56-L62):
    samples an action and returns what PPO must remember: $\log \pi_\text{old}(a|s)$,
    $V(s)$ and the mask.
  - [`remember`, L64–71](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py#L64-L71):
    adds the step to the **rollout**.
  - [`learn`, L80–108](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/ppo.py#L80-L108):
    when the rollout has 1024 steps: compute the advantages, **normalize** them to mean
    0 and std 1 (L87, makes the step size the same whatever the reward size), then 4
    epochs of shuffled mini-batches of 128 (L97–107), with gradient clipping to 0.5.
    Then it **throws the rollout away** (L108).
  - `act` with `greedy=True` takes the most likely action (L52–53), for tests.

**On-policy vs off-policy:** PPO is **on-policy**. It can only learn from data
collected by its current policy, which is why the rollout is thrown away after each
update. DQN is **off-policy** and reuses old data from its buffer. That makes DQN more
sample-efficient in principle, and PPO more stable.

### Results

PPO is the best of the model-free agents on random maps: **51% wins on new maps
after 10,000 games and 80% after 30,000, against 14% for greedy**, and it wins the open map (never seen in training) with all 3
seeds. On the unseen map, trained there, it found nothing (0%) where DQN found the
perfect build: probably PPO became certain too early and stopped exploring, while DQN
keeps 5% random moves and its buffer keeps rare good games.

<details><summary>Questions</summary>

1. What is the advantage, and why subtract $V(s)$?
   *Answer:* how much better the action was than the average in that state. The
   baseline lowers the noise without changing the expected gradient.
2. What do $\lambda = 0$ and $\lambda = 1$ give in GAE?
   *Answer:* the one-step TD error (low noise, biased) and the Monte Carlo advantage
   (unbiased, noisy).
3. What does the PPO clip protect against?
   *Answer:* updates that change the policy too much from the data it was collected
   with; it makes several epochs on one rollout safe.
4. Why is the rollout thrown away after `learn`?
   *Answer:* PPO is on-policy; the data was collected by the old policy.
</details>

---

## Part 9: The training loop and testing

**Course:** lectures 6 and 9 (on-policy and off-policy learning, exploration).

### Theory

Training = play many episodes, and learn from each step. Testing = play **without**
exploration (greedy actions) on games kept apart, and average over many games because
single games are noisy.

### Code

- [`run_episode`, `agents/training.py` L7–30](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/training.py#L7-L30):
  one training game. The comment on top explains the main difference between the
  three learners:
  - approximate Q-learning saves the features of the action **before** the step and
    gives them to `update`, which stores the step and trains on a random batch;
  - DQN puts the transition in its buffer (`remember`), which trains by itself;
  - PPO gets the log-probability and value from `sample`, adds them to the rollout,
    and learns when the rollout is full (L26–27). Note it can learn in the middle of a
    game.
- [`play_game` and `evaluate`, L33–52](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/training.py#L33-L52):
  play with `greedy=True` and average win rate, score, waves and lives.
- [`train.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/train.py):
  - [L65–68](https://github.com/mais-masri/Tower-Defense-Project/blob/main/train.py#L65-L68):
    the seed is set for Python, numpy and torch, so runs can be repeated.
  - [L96–103](https://github.com/mais-masri/Tower-Defense-Project/blob/main/train.py#L96-L103):
    the main loop.
  - [L114–127](https://github.com/mais-masri/Tower-Defense-Project/blob/main/train.py#L114-L127):
    the final test on 100 games with **seed 1000**. The training games use the run's
    seed, so on random maps the test maps are different from the training maps: this
    is a real **generalization** test.
- [`agents/loading.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/loading.py):
  creates agents by name and loads saved models. Every agent has the same
  `act(env, obs, greedy)` function, so the scripts don't care which agent they get.
- [`evaluate.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/evaluate.py):
  tests any agent on any maps and saves the result in `results/evaluations.json`. It
  writes to a temporary file and then swaps it in (L25–35), so several tests running
  together never leave a half-written file.
- [`learning_check.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/learning_check.py):
  the same agent before and after training, on the same games. It proves the learning
  comes from the reward and not from the architecture (PPO: score −12 before, 118 after).

---

## Part 10: Model based planning: the planner

**Course:** lecture 8 (model-based RL, planning with a model, "Control via Monte-Carlo Simulation", rollouts, MCTS).

### Theory

**Model-free** RL (everything so far) learns from experience without knowing the
rules. **Model-based** methods use a model of the environment to look ahead. We have a
perfect model: the game itself. So we can **simulate** moves before making them.

Our planner is the **"Control via Monte-Carlo Simulation"** slide of lecture 8: given a
model and a simulation policy, for each action simulate episodes from the current
state, evaluate each action by its return, and pick the best. We use the trained PPO as
the simulation policy, K simulated games per action (`rollouts`, 1 by default), and only PPO's favourite actions
(MCTS, from the same lecture, would also grow a search tree; ours is the simpler
version):

1. Ask the trained PPO policy for its **3 favourite** legal actions. The policy prunes
   217 actions down to 3 worth checking. `--candidates` in `evaluate.py` changes the 3.
2. For each one: **copy the game**, make that move in the copy, then let PPO play the
   copy to the end (the **rollout**) and add up the reward. With random waves this is
   done K times, each time with other imagined future waves.
3. Make the real move with the highest **mean return** over its K copies:
   ```math
   q(s, a) = \frac{1}{K} \sum_{k=1}^{K} G^k, \qquad a^* = \arg\max_a q(s, a)
   ```
   This is the formula on the slide. With fixed waves all K copies would play the same
   game, so K = 1 is used.

This is **policy improvement** by search: the planner is at least as good as its base
policy if the rollouts are realistic, because it only switches from the policy's first
choice when a simulation shows something better. The price is time: about 75 games
simulated per real game with 3 candidates, and more when it tries more moves.

**Information leakage.** A planner must only use what a player could know. With random
waves, a player sees only the next wave. If the copies use the *real* future waves, the
planner is cheating, and its results are too good. We had exactly this bug. Now the
planner keeps the real waves up to the next one and **draws new random waves** for the
rest.

### Code

[`agents/planner.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py):

- [`act`, L65–87](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py#L65-L87):
  the 3 steps above. The candidates come from
  [`raw_scores` and `best_actions`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/scores.py#L15-L63)
  (PPO's probabilities, the 3 highest by default).
- [`copy_game`, L47–53](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py#L47-L53):
  `copy.deepcopy` of the whole environment. The drawing callback is taken off first
  because it can't be copied.
- [`finish_game`, L55–63](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py#L55-L63):
  the rollout, PPO with greedy actions until the copy ends.
- [`imagine_waves`, L34–45](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py#L34-L45):
  the fix for the leak. Fixed waves are part of the rules, so they are kept. With
  random waves: the real waves up to `env.wave`, new draws after that. The same K
  draws are used for all candidates of one move, so they are compared on the same
  imagined futures (a fair comparison).
- [L30–32](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/planner.py#L30-L32):
  the planner's random generator uses a *text* seed, because a number could be the same
  as the game's seed and then the "new" waves would be the real ones again.
- [`tests/test_planning.py` L72–89](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_planning.py#L72-L89)
  checks that the imagined waves after the next one are not the real ones, and that
  with K rollouts every candidate is tried on the same K futures.

Known limit: the planner doesn't use the `--see-waves` information when it draws the
imagined waves.

### Results

On random maps with fixed waves (average of 3 seeds, 100 new maps each):

| agent | wins | single seeds | score |
|---|---|---|---|
| PPO | 51% | 53 / 56 / 43 | 83 |
| planner, 3 candidates | 79% | 87 / 78 / 71 | 103 |
| planner, 5 candidates | 85% | 96 / 83 / 76 | 107 |
| planner, 10 candidates | 89% | 98 / 85 / 83 | 109 |
| PPO, 30,000 games | 80% | 86 / 81 / 74 | 99 |
| **planner, 10 candidates, on PPO with 30,000 games** | **99%** | 100 / 99 / 98 | 115 |

More candidates help because a better move is sometimes outside PPO's first 3. Each
extra candidate helps less than the one before, and 10 candidates take about 3 times as long as 3. The settings
were compared on the same 100 maps, so we tested them once more on 100 other maps
(`--test-seed 2000`): greedy 12%, PPO 49%, planner 81% / 88% / **94%** with 3 / 5 / 10
candidates. The order is the same, so the result is not luck with the first maps. The
planner on the longer PPO wins 99% on both sets (it loses 5 of 600 games) and wins the unseen
map with all 3 seeds. A better policy suggests better moves and plays better rollouts.

**The planner on Q-learning** (`--base approxq`, 10 candidates, no extra training):

| | 100 random maps | per seed | 100 other maps | open and unseen map |
|---|---|---|---|---|
| approximate Q-learning alone | 21% | – | 18% | 0 of 3 seeds |
| **planner on Q-learning** | **71%** | 76 / 71 / 67 | 69% | 3 of 3 seeds on both |

In hard mode (with 3 candidates) it raised PPO from 5% to 10% on new random maps, still below greedy's 14%:
the look-ahead can only fix so much when the policy it builds on is weak.

<details><summary>Questions</summary>

1. Why is the planner model-based while PPO is model-free?
   *Answer:* the planner uses the rules of the game (by copying it) to predict what a
   move leads to; PPO only learned from rewards.
2. Why does a better policy make a better planner?
   *Answer:* the planner only tries the moves the policy likes most and uses the policy
   in the rollouts. A bad policy suggests bad candidates and plays the rollouts badly.
3. Why does trying 10 moves work better than 3, and why not try all of them?
   *Answer:* the best move can be one PPO ranks 4th to 10th, and the simulation finds it.
   But every extra candidate costs one more simulated game per move, and moves PPO ranks
   low are rarely good, so the gain shrinks while the time grows.
4. How do you know that 99% is not just luck with the test maps?
   *Answer:* the settings were chosen on one set of 100 maps and then tested once on 100
   other maps. The order of the agents was the same. The planner on the longer PPO won 99%
   on both sets, with all 3 seeds between 98% and 100%.
5. Why does the planner help linear Q-learning so much (21% to 71%)? Does this show that
   Q-learning is better than PPO?
   *Answer:* with only 15 weights its first choice is often wrong, but a good move seems to be
   among its first 10, and the simulation finds it (we did not test this explanation on its
   own). It is not better than PPO: the planner uses the real rules of the game and PPO alone
   does not. PPO alone wins 80% with 30,000 games, and 99% with the planner.
6. What was the leak and how was it fixed?
   *Answer:* the copies used the real future waves. Now the waves after the next one are
   drawn again at random, and a test checks it.
</details>

---

## Part 11: How the experiments were run

**Course:** the course structure lists a lecture on RL evaluation, but it has no slides; this part is general good practice for experiments.

### Theory: honest experiments

- **Several seeds.** RL results vary a lot with the random seed. Every experiment runs
  with 3 seeds and reports mean ± standard deviation (and the 3 values). With one seed
  we could have reported anything from "PPO loses" to "PPO is perfect".
- **Held-out test games.** Test maps and waves (seed 1000) are not the training ones.
  The "unseen" map was never used for training the random-map agents and was **not
  changed after seeing the results**.
- **Noise of a win rate.** With $n$ test games the standard error of a win rate $p$ is
  $\sqrt{p(1-p)/n}$. At $p = 0.2$ and $n = 100$ test games that is 4 points, so a
  difference under about 10 points between two agents is not evidence of anything.
- **Ablations.** Remove one part and see if the result changes (hide input layers, no
  double DQN, a smaller network). This shows which parts matter.
- **Report negative results.** Hard mode from scratch did not beat greedy; the README
  says so.

### Code

- [`experiment_list.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/experiment_list.py):
  every experiment as train.py options. The comments are numbered like the results in
  the README.
- [`run_experiments.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/run_experiments.py):
  runs all of them × 3 seeds, 3 at a time, in separate processes. Finished runs are
  skipped, so it can be stopped and started again.
- [`run_evaluations.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/run_evaluations.py):
  re-runs every test in `results/evaluations.json` (the baselines and the planner).
- [`summarize.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/summarize.py)
  and [`charts.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/charts.py):
  the table (mean ± std over seeds) and the learning curves (moving average of 50
  games, mean line with a ±1 std band).
- [`heatmaps.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/heatmaps.py):
  where each agent builds, counted over many games. This is how we *saw* that PPO and
  DQN build a line of towers next to the spawn that works like a wall.

---

## Part 12: The other scripts, the graphics and the tests

### Scripts you run

| script | what it does |
|---|---|
| [`play.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/play.py) | watch an agent play; `--thoughts` shows what it thinks of every cell |
| [`human_play.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/human_play.py) | play yourself (left click wall, right click tower, space starts the wave); `--coach` gives PPO hints |
| [`make_gif.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/make_gif.py) | records the GIFs in the README |
| `compare_gif.py` | records greedy and the planner side by side on the same test map |

"What the agent thinks" comes from [`agents/scores.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/agents/scores.py):
PPO's probabilities, DQN's and approximate Q-learning's Q-values, or greedy's gain per
gold, scaled so the best action is 1.

### The graphics (you don't need them for the theory)

All drawing is in the `graphics/` folder and nothing in the rules depends on it. The
window gets each tick through the `on_tick` callback (Part 2).
[`graphics/window.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/graphics/window.py)
is the window (`GameView`: keys, speed, pause). The look is the realistic
`graphics/siege/` theme: wizards and archers on stone towers defend a castle on a clear
spring noon. The pictures are drawn once by `graphics/siege/build.py` and kept in a cache;
each frame only pastes them. ([`graphics/simple.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/graphics/simple.py)
draws plain shapes and is used only by `compare_gif.py`.)
Each tick is drawn as 3 frames so the enemies move smoothly between cells.

### The tests

`python -m unittest -v` runs 39 tests. Read them as examples of how each function
should behave:

| file | what it checks |
|---|---|
| [`tests/test_game.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_game.py) | BFS distances, the path, legal moves (no cutting off, no gold), encode/decode, waves, the observation shape |
| [`tests/test_waves.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_waves.py) | random waves (8 waves, no floods, new every game), the `--see-waves` grids |
| [`tests/test_agents.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_agents.py) | baselines pick legal moves, features, readiness, the Q-learning update moves towards the target, the cache bug |
| [`tests/test_networks.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_networks.py) | one output per action on any map, the ring buffer, DQN picks only legal moves, GAE, PPO learning changes the policy |
| [`tests/test_planning.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_planning.py) | scores, the planner leaves the real game alone and doesn't see the future waves |
| [`tests/test_learning.py`](https://github.com/mais-masri/Tower-Defense-Project/blob/main/tests/test_learning.py) | approximate Q-learning really improves on a small map |

---

## Part 13: Cheat sheet: concept → file and lecture

| concept | where | lecture |
|---|---|---|
| MDP, reset / step, reward, episode end | `td/env.py` | 1–3 |
| all the numbers of the game | `td/rules.py`, `td/enemies.py` | – |
| maps, random maps (rejection sampling) | `td/maps.py` | – |
| BFS, distance field, shortest path | `td/paths.py` | not RL |
| legal actions, action masking | `td/legal.py`, `td/grid.py` | not in the slides |
| action numbers ↔ (kind, cell) | `td/grid.py` `encode` / `decode` | – |
| tower range, coverage, exposure | `td/coverage.py` | – |
| the wave simulation, targeting | `td/wave.py` | – |
| random waves, threat | `td/enemies.py` `make_random_waves`, `threat` | – |
| observation channels, see-waves | `td/observation.py` | 7, 10 |
| one-step look-ahead of a placement | `agents/effects.py` | – |
| random and greedy baselines | `agents/baselines.py` | – |
| features, readiness | `agents/features.py` | 7 |
| TD learning, linear Q, ε-greedy, the deadly triad | `agents/approx_q.py` | 5, 6, 7 |
| CNN, dilation, global pooling, Q and actor-critic heads | `agents/networks.py` | 10 (dilation: not in the slides) |
| replay buffer (ring buffer) | `agents/replay_buffer.py` | 10 |
| DQN, target network, double DQN, Huber loss | `agents/dqn.py` | 6, 10 (Huber: not in the slides) |
| GAE, clipped PPO loss, entropy bonus | `agents/ppo_math.py` | 5, 9 (clip, entropy: not in the slides) |
| rollouts, mini-batch epochs, advantage normalization | `agents/ppo.py` | 9 |
| training loop, greedy test | `agents/training.py`, `train.py` | 6, 9 |
| control by Monte-Carlo simulation, information leakage | `agents/planner.py` | 8 |
| seeds, ablations, summaries | `experiment_list.py`, `run_experiments.py`, `summarize.py` | – |

### The one-minute version

The game is an MDP with 217 masked actions and a delayed reward. Greedy looks one move
ahead and can't plan a corridor. Approximate Q-learning is linear and can't either. DQN
and PPO use a convolutional network over the whole board and find perfect defenses on a
fixed map. PPO trained on random maps carries its strategy to new maps (80% against
14%). Planning with the game as a model (control by Monte-Carlo simulation, lecture 8)
raises that to 99% when it tries 10 moves, and it lifts linear Q-learning
from 21% to 71%. When the enemies change every game, no learned agent beat greedy,
not even with a preview of all the waves to come: the reward gets too noisy for our
training budget, and we report that as a negative result.
