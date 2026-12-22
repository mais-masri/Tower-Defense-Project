# Humans against the agents on the open map: one chart for the report.
#   python human_vs_agents.py
#   python human_vs_agents.py --humans results/human_scores.csv --out results/human_vs_agents.png
#
# The humans come from results/human_scores.csv (written by human_play.py).
# The agents come from the test results that already exist in results/, so nothing
# is trained or played again. The open map with the fixed waves is the same game every
# time, so one human game is one comparable result (max score 118).

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt

MAX_SCORE = 118


def read_json(path):
    with open(path) as f:
        return json.load(f)


def agent_scores(results_dir):
    # {group name: [score of seed 0, 1, 2 ...]} on the open map with the fixed waves
    evaluations = read_json(os.path.join(results_dir, "evaluations.json"))
    groups = {
        "random": [evaluations["random on open"]["score"]],
        "greedy (hand written)": [evaluations["greedy on open"]["score"]],
    }
    for kind, label in [("approxq", "approximate Q-learning"), ("dqn", "DQN"), ("ppo", "PPO")]:
        scores = []
        for seed in range(3):
            path = os.path.join(results_dir, "experiments", f"{kind}_open_seed{seed}_test.json")
            scores.append(read_json(path)["score"])
        groups[label + " (trained on open)"] = scores
    scores = []
    for seed in range(3):
        name = f"planner_ppo_random_long_seed{seed}_candidates10 on open"
        scores.append(evaluations[name]["score"])
    groups["planner on PPO (trained on random maps)"] = scores
    return groups


def read_humans(path, map_name, first_only=False):
    # [(name, won, score)] of the games on this map
    games = []
    if not os.path.exists(path):
        return games
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["map"] == map_name:
                games.append((row["name"], int(row["won"]), float(row["score"])))
    if first_only:  # only the first game of every player (fair: nobody practised)
        seen = set()
        games = [g for g in games if not (g[0] in seen or seen.add(g[0]))]
    return games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humans", default="results/human_scores.csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--map", default="open")
    parser.add_argument("--out", default="results/human_vs_agents.png")
    parser.add_argument("--first-only", action="store_true", help="count only the first game of each name")
    args = parser.parse_args()

    agents = agent_scores(args.results)
    humans = read_humans(args.humans, args.map, False)  # the chart needs all games: first and best
    if len(humans) == 0:
        print("no human games on the", args.map, "map in", args.humans, "- play first with")
        print("  python human_play.py --map", args.map, "--name your_name")
        return

    # one value per person: the first game and the best game
    first, best = {}, {}
    for name, won, score in humans:
        first.setdefault(name, (won, score))
        if name not in best or score > best[name][1]:
            best[name] = (won, score)
    n_people = len(first)
    means = [sum(p[1] for p in d.values()) / len(d) for d in (first, best)]
    human_rows = [(f"humans, first game\n({n_people} people, mean {means[0]:.0f})", first),
                  (f"humans, best game\n({n_people} people, mean {means[1]:.0f})", best)]
    labels = list(agents) + [row[0] for row in human_rows]
    greedy_score = agents["greedy (hand written)"][0]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for i, label in enumerate(agents):
        scores = agents[label]
        mean = sum(scores) / len(scores)
        ax.barh(i, mean, color="#b9cbe0", height=0.6)
        ax.scatter(scores, [i] * len(scores), color="#1f4e79", zorder=3, s=30)
        ax.text(max(mean, 0) + 2, i + 0.38, f"{mean:.0f}", va="center", fontsize=10, color="#333333")

    ax.axvspan(-40, 130, ymin=0, ymax=1, color="none")
    for j, (label, people) in enumerate(human_rows):
        row = len(agents) + j
        ax.axhspan(row - 0.5, row + 0.5, color="#f3efe6", zorder=0)
        placed = []
        for name, (won, score) in sorted(people.items(), key=lambda p: p[1][1]):
            level = sum(1 for x in placed if abs(x - score) < 5)
            placed.append(score)
            y = row + (level - 1) * 0.2 if level < 3 else row + 0.4
            if won:
                ax.scatter([score], [y], color="#2e8b57", marker="*", s=330, zorder=4, edgecolor="white")
                ax.annotate(f"{name}: WON ({score:.0f})", (score, y), textcoords="offset points",
                            xytext=(0, -22), ha="center", fontsize=10, color="#2e8b57", fontweight="bold")
            else:
                ax.scatter([score], [y], color="#c0392b", zorder=3, s=55)
                if score > greedy_score:
                    left = sum(1 for x in placed[:-1] if x > greedy_score) % 2 == 0
                    ax.annotate(name, (score, y), textcoords="offset points",
                                xytext=(-3 if left else 3, 9), ha="right" if left else "left",
                                fontsize=9, color="#333333")
        mean = sum(p[1] for p in people.values()) / len(people)
        ax.plot([mean, mean], [row - 0.4, row + 0.4], color="black", linewidth=2, zorder=5)

    ax.axvline(MAX_SCORE, color="gray", linestyle="--", linewidth=1)
    ax.text(MAX_SCORE, 1.01, "perfect: 118", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color="gray")
    ax.text(greedy_score, 1.01, "greedy: 51", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color="#666666")
    ax.axvline(greedy_score, color="#888888", linestyle=":", linewidth=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(-32, 128)
    ax.invert_yaxis()
    ax.set_xlabel("score on the open map (fixed waves), higher is better")
    ax.set_title("Humans against the agents on the open map", fontsize=13, pad=24)
    ax.scatter([], [], color="#1f4e79", s=30, label="agent, one seed")
    ax.scatter([], [], color="#c0392b", s=55, label="person, lost")
    ax.scatter([], [], color="#2e8b57", marker="*", s=200, label="person, won")
    ax.plot([], [], color="black", linewidth=2, label="mean of people")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)

    # the numbers for the text of the report
    if args.first_only:
        seen = set()
        humans = [g for g in humans if not (g[0] in seen or seen.add(g[0]))]
    wins = sum(game[1] for game in humans)
    mean = sum(game[2] for game in humans) / len(humans)
    beat_greedy = sum(1 for game in humans if game[2] > agents["greedy (hand written)"][0])
    print(f"humans: {len(humans)} games, {wins} wins, mean score {mean:.1f}, "
          f"{beat_greedy} games above greedy ({agents['greedy (hand written)'][0]:.0f})")


if __name__ == "__main__":
    main()
