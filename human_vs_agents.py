# People against the agents on the open map: one chart for the report.
#   python human_vs_agents.py
#   python human_vs_agents.py --humans results/human_scores.csv --out my_chart.png
#
# The agents come from the test results that already exist in results/, so nothing
# is trained or played again. The numbers of the people are the ones of our experiment
# (REPORTED). With --humans they are computed from a file written by human_play.py.
# The open map with the fixed waves is the same game every time (max score 118).

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# our experiment: 13 people, 27 games (the file with the single games is not in the repository)
REPORTED = {"people": 13, "games": 27, "first_mean": 33, "best_mean": 47,
            "above_greedy": [79, 85, 105], "win_scores": [105]}

BLUE, LIGHT, DARK, GRAY, PAPER = "#2247ad", "#9aa6c6", "#1c1f2b", "#6b7080", "#f8f6f1"


def read_json(path):
    with open(path) as f:
        return json.load(f)


def agent_scores(results_dir):
    # {name: mean score on the open map with the fixed waves}, the mean of 3 seeds
    evaluations = read_json(os.path.join(results_dir, "evaluations.json"))
    scores = {"Greedy rule": evaluations["greedy on open"]["score"]}
    for kind, label in [("approxq", "Linear Q-learning"), ("ppo", "PPO"), ("dqn", "DQN")]:
        paths = [os.path.join(results_dir, "experiments", f"{kind}_open_seed{seed}_test.json")
                 for seed in range(3)]
        scores[label] = sum(read_json(path)["score"] for path in paths) / 3
    names = [f"planner_ppo_random_long_seed{seed}_candidates10 on open" for seed in range(3)]
    scores["Planner on PPO"] = sum(evaluations[name]["score"] for name in names) / 3
    return scores


def read_people(path, greedy_score):
    # the same numbers as REPORTED, from the games on the open map in this file
    first, best, wins, games = {}, {}, [], 0
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["map"] != "open":
                continue
            name, score = row["name"], float(row["score"])
            games += 1
            first.setdefault(name, score)
            best[name] = max(score, best.get(name, score))
            if int(row["won"]):
                wins.append(score)
    if games == 0:
        raise SystemExit("no games on the open map in " + path)
    return {"people": len(first), "games": games,
            "first_mean": sum(first.values()) / len(first),
            "best_mean": sum(best.values()) / len(best),
            "above_greedy": sorted(s for s in best.values() if s > greedy_score),
            "win_scores": sorted(wins)}


def join(scores):
    texts = [f"{score:.0f}" for score in scores]
    if len(texts) < 2:
        return "".join(texts)
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def draw(people, agents, out):
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    fig = plt.figure(figsize=(12, 6), facecolor=PAPER)
    ax = fig.add_axes([0.16, 0.2, 0.46, 0.68], facecolor=PAPER)
    bars = {"People, first game": people["first_mean"], "People, best game": people["best_mean"]}
    bars.update(agents)
    colors = [BLUE, BLUE] + [LIGHT] * len(agents)
    ax.barh(list(bars), list(bars.values()), color=colors, height=0.7)
    for i, score in enumerate(bars.values()):
        ax.text(score + 2, i, f"{score:.0f}", va="center", fontsize=13, fontweight="bold", color=DARK)
    ax.invert_yaxis()
    ax.set_xlim(0, 130)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=13, labelcolor=DARK, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Mean score on the fixed map (perfect game: 118)", fontsize=13, color=GRAY, pad=12)

    wins = people["win_scores"]
    facts = [
        (f"{people['first_mean']:.0f}", "mean score of people in their first game",
         f"greedy rule: {agents['Greedy rule']:.0f}"),
        (f"{len(people['above_greedy'])} of {people['people']}",
         "people beat greedy in their best game", join(people["above_greedy"])),
        (f"{len(wins)} win" + ("" if len(wins) == 1 else "s"),
         f"in {people['games']} games" + (f", score {join(wins)}" if wins else ""),
         f"DQN {agents['DQN']:.0f}, planner {agents['Planner on PPO']:.0f}"),
    ]
    for i, (big, bold, small) in enumerate(facts):
        y = 0.87 - i * 0.235
        fig.text(0.67, y, big, fontsize=30, fontweight="bold", color=BLUE, va="center")
        fig.text(0.67, y - 0.075, bold, fontsize=13, fontweight="bold", color=DARK, va="center")
        fig.text(0.67, y - 0.118, small, fontsize=13, color=GRAY, va="center")

    text = f"{people['people']} people played the same fixed map."
    learned = [score for name, score in agents.items() if name != "Greedy rule"]
    if min(learned) > people["best_mean"]:
        text += " On average, every trained agent scored higher."
    fig.add_artist(FancyBboxPatch((0.04, 0.055), 0.92, 0.075, facecolor=BLUE, edgecolor="none",
                                  boxstyle="round,pad=0,rounding_size=0.008"))
    fig.text(0.06, 0.0925, text, fontsize=14, fontweight="bold", color="white", va="center")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=PAPER)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humans", default=None, help="a file of human_play.py (default: our experiment)")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/human_vs_agents.png")
    args = parser.parse_args()
    agents = agent_scores(args.results)
    people = REPORTED
    if args.humans is not None:
        people = read_people(args.humans, agents["Greedy rule"])
    draw(people, agents, args.out)


if __name__ == "__main__":
    main()
