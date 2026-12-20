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


def read_humans(path, map_name):
    # [(name, won, score)] of the games on this map
    games = []
    if not os.path.exists(path):
        return games
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["map"] == map_name:
                games.append((row["name"], int(row["won"]), float(row["score"])))
    return games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humans", default="results/human_scores.csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--map", default="open")
    parser.add_argument("--out", default="results/human_vs_agents.png")
    args = parser.parse_args()

    agents = agent_scores(args.results)
    humans = read_humans(args.humans, args.map)
    if len(humans) == 0:
        print("no human games on the", args.map, "map in", args.humans, "- play first with")
        print("  python human_play.py --map", args.map, "--name your_name")
        return

    labels = list(agents) + ["humans (one dot per game)"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, label in enumerate(agents):
        scores = agents[label]
        mean = sum(scores) / len(scores)
        ax.barh(i, mean, color="#9bb7d4", height=0.6)
        ax.scatter(scores, [i] * len(scores), color="#1f4e79", zorder=3, s=25)
        ax.text(max(mean, 0) + 2, i + 0.38, f"{mean:.0f}", va="center", fontsize=9)

    row = len(agents)
    for j, (name, won, score) in enumerate(humans):
        color = "#2e8b57" if won else "#c0392b"
        ax.scatter([score], [row + (j % 3 - 1) * 0.15], color=color, zorder=3, s=45)
        ax.annotate(name, (score, row + (j % 3 - 1) * 0.15), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    ax.scatter([], [], color="#2e8b57", label="human won")
    ax.scatter([], [], color="#c0392b", label="human lost")
    ax.scatter([], [], color="#1f4e79", label="one agent seed")

    ax.axvline(MAX_SCORE, color="gray", linestyle="--", linewidth=1)
    ax.text(MAX_SCORE - 1, -0.7, "perfect: 118", ha="right", fontsize=8, color="gray")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("score on the open map (fixed waves)")
    ax.set_title("Humans against the agents on the open map")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)

    # the numbers for the text of the report
    wins = sum(game[1] for game in humans)
    mean = sum(game[2] for game in humans) / len(humans)
    beat_greedy = sum(1 for game in humans if game[2] > agents["greedy (hand written)"][0])
    print(f"humans: {len(humans)} games, {wins} wins, mean score {mean:.1f}, "
          f"{beat_greedy} games above greedy ({agents['greedy (hand written)'][0]:.0f})")


if __name__ == "__main__":
    main()
