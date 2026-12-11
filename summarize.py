# Summarizes the runs from run_experiments.py: a table with the mean and the spread
# over the seeds, and learning curve charts (line = mean, band = +- 1 std).
#   python summarize.py

import glob
import json
import os

from charts import mean_std, plot_chart

FOLDER = "results/experiments"

CHARTS = {
    "open_map.png": ["approxq_open", "dqn_open", "ppo_open"],
    "random_maps.png": ["approxq_random", "dqn_random", "dqn_random_long", "ppo_random",
                        "ppo_random_long"],
    "ablations.png": ["ppo_open", "ppo_open_no_path", "ppo_open_no_coverage", "dqn_open_small",
                      "dqn_open", "dqn_open_no_double"],
}
EXTRA_MAPS = ["unseen", "open"]


def find_runs():
    # experiment name -> list of run paths without the extension
    runs = {}
    for path in sorted(glob.glob(FOLDER + "/*_test.json")):
        base = os.path.basename(path)
        name = base[:base.rindex("_seed")]
        if name not in runs:
            runs[name] = []
        runs[name].append(path[:-len("_test.json")])
    return runs


def cell(values, percent):
    if len(values) == 0:
        return ""
    mean, std = mean_std(values)
    if percent:
        return f"{mean * 100:.0f}% ± {std * 100:.0f}"
    return f"{mean:.0f} ± {std:.0f}"


def print_table(runs):
    header = "| experiment | seeds | test wins | test score | waves |"
    for map_name in EXTRA_MAPS:
        header += f" wins on {map_name} |"
    print(header)
    line = ""
    for i in range(5 + len(EXTRA_MAPS)):
        line += "|---"
    print(line + "|")
    for name in runs:
        values = {"win_rate": [], "score": [], "waves": []}
        extra = {}
        for map_name in EXTRA_MAPS:
            extra[map_name] = []
        for run in runs[name]:
            with open(run + "_test.json") as f:
                result = json.load(f)
            for key in values:
                values[key].append(result[key])
            for map_name in EXTRA_MAPS:
                if "on " + map_name in result:
                    extra[map_name].append(result["on " + map_name]["win_rate"])
        line = (f"| {name} | {len(runs[name])} | {cell(values['win_rate'], True)} "
                f"| {cell(values['score'], False)} | {cell(values['waves'], False)} |")
        for map_name in EXTRA_MAPS:
            line += f" {cell(extra[map_name], True)} |"
        print(line)


def main():
    runs = find_runs()
    if len(runs) == 0:
        print("no finished runs yet, start them with: python run_experiments.py")
        return
    print_table(runs)
    print()
    for filename in CHARTS:
        plot_chart(filename, CHARTS[filename], runs)


if __name__ == "__main__":
    main()
