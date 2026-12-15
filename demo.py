# A menu for the demo: asks what to show, then starts play.py or human_play.py.
#   python demo.py
# Type the number of an option, or only Enter for the first one (the default).

import os
import subprocess
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
M = "models/experiments/"
PPO_MODEL = M + "ppo_random_long_seed0.pt"
DEMO_MAP = "4"  # random map number 4: greedy loses in the last wave, PPO wins

# every option is (text, value)
MODES = [("Class demo: greedy, then PPO on the same map", "compare"),
         ("Watch one agent", "watch"),
         ("Play it myself", "human"),
         ("Quit", "quit")]
AGENTS = [("PPO (policy based, deep)", "ppo"),
          ("Planner (PPO + look-ahead)", "planner"),
          ("DQN (value based, deep)", "dqn"),
          ("Approximate Q-learning (linear)", "approxq"),
          ("Greedy (hand written rule)", "greedy"),
          ("Random moves", "random")]
# all of them trained on random maps
MODELS = {"ppo": PPO_MODEL, "planner": PPO_MODEL, "dqn": M + "dqn_random_long_seed1.pt",
          "approxq": M + "approxq_random_seed0.json"}
MAPS = [("Random map (you choose its number)", "random"),
        ("Open map", "open"),
        ("Rocks map", "rocks"),
        ("Unseen map (the hardest)", "unseen")]
WAVES = [("Normal: the 8 fixed waves", False), ("Hard mode: random waves", True)]
YES_NO = [("Yes", True), ("No", False)]
SPEEDS = [("Normal", "20"), ("Fast", "60"), ("Slow", "10")]
THEMES = [("Siege (realistic)", "siege"), ("Siege at sunset", "siege_sunset"),
          ("Simple shapes", "simple"), ("Medieval pixel art", "medieval"),
          ("Classic pixel art", "classic"), ("Fantasy", "fantasy"), ("Museum", "museum")]


def ask(question, options):
    print("\n" + question)
    for i, (text, value) in enumerate(options, start=1):
        default = ""
        if i == 1:
            default = "  [Enter]"
        print(f"  {i}. {text}{default}")
    while True:
        answer = input("> ").strip()
        if answer == "":
            return options[0][1]
        if answer.isdecimal() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][1]
        print(f"Please type a number from 1 to {len(options)}.")


def ask_map_number():
    print(f"\nWhich random map? Any number, the same number is always the same map.  [Enter = {DEMO_MAP}]")
    while True:
        answer = input("> ").strip()
        if answer == "":
            return DEMO_MAP
        if answer.isdecimal():
            return str(int(answer))
        print("Please type a number, for example 4.")


def ask_game():
    # the questions about the map and the enemies, as command line options
    map_name = ask("Which map?", MAPS)
    options = ["--map", map_name]
    seed = DEMO_MAP
    if map_name == "random":
        seed = ask_map_number()
    if ask("Which enemies?", WAVES):
        options.append("--random-waves")
    return options + ["--seed", seed]


def watch_command(agent, options):
    command = ["play.py", "--agent", agent]
    if agent in MODELS:
        command += ["--model", MODELS[agent]]
    return command + options


def ask_commands(mode):
    # asks everything this mode needs, returns the commands to run one after the other
    if mode == "human":
        options = ask_game()
        if ask("Should PPO show you where it would build?", YES_NO[::-1]):
            options += ["--coach", PPO_MODEL]
        options += ["--theme", ask("Which look?", THEMES)]
        name = input("\nYour name?  [Enter = player]\n> ").strip() or "player"
        return [["human_play.py", "--name=" + name] + options]
    if mode == "compare":
        agents = ["greedy", "ppo"]
        options = ["--map", "random", "--seed", DEMO_MAP]
    else:
        agents = [ask("Which agent?", AGENTS)]
        options = ask_game()
    if agents != ["random"] and ask("Show what the agent thinks before every move?", YES_NO):
        options.append("--thoughts")
    options += ["--fps", ask("How fast?", SPEEDS), "--theme", ask("Which look?", THEMES)]
    return [watch_command(agent, options) for agent in agents]


def main():
    print("Tower defense RL")
    while True:
        mode = ask("What do you want to do?", MODES)
        if mode == "quit":
            return
        commands = ask_commands(mode)
        for i, command in enumerate(commands):
            if i > 0:
                input("\nPress Enter for the next agent on the same map. ")
            print("\nStarting: python " + " ".join(command), flush=True)
            if subprocess.run([sys.executable] + command, cwd=FOLDER).returncode != 0:
                print("The game stopped with an error, see the message above.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
