# Features for approximate Q-learning: Q(s, a) = sum of w_i * f_i(s, a).
#
# A placement is described by what it adds: how much readier the defense gets for
# the next wave, how many more tower shots an enemy gets, how much longer the route
# gets. "Start the wave" is described by how ready the board is now. So the agent
# learns the same choice a player makes: build more, or is the defense ready?
# Every action also says what the state looks like (how ready the defense is after it,
# the wave, the lives), with separate weights for building and for starting the wave.
# Without this a placement could not tell a good position from a lost one.
# (Gold is left out on purpose: an earlier version had it, and the agent learned
# that cheap walls are good just because they leave more gold.)

from agents.effects import placement_effects
from td import rules
from td.coverage import coverage_grid, exposure
from td.enemies import Enemy, wave_enemies
from td.legal import TOWER


FEATURE_NAMES = ["wall", "tower", "ready-gain", "shots-gain", "path-gain", "cell-coverage",
                 "build-ready", "build-shots", "build-wave", "build-lives",
                 "start", "start-ready", "start-shots", "start-wave", "start-lives"]


def readiness(shots, waves, wave):
    # a rough guess of how much of the next wave the towers can kill: every enemy
    # gets shots * delay hits (slow enemies stay longer in range). 1 = all of it.
    if wave >= len(waves):
        return 1.0
    kinds = wave_enemies(waves, wave)
    total = 0.0
    for kind in kinds:
        enemy = Enemy(kind, wave)
        damage = shots * enemy.delay * rules.TOWER_DAMAGE
        total += min(1.0, damage / enemy.hp)
    return total / len(kinds)


def all_features(env):
    # returns {action: {feature name: value}} for every legal action
    grid = coverage_grid(env.towers, env.height, env.width)
    shots_now = float(exposure(env.path, grid))
    ready_now = readiness(shots_now, env.waves, env.wave)

    wave = env.wave / len(env.waves)
    lives = env.lives / rules.START_LIVES
    ready_memo = {}  # many placements lead to the same number of shots

    features = {}
    features[env.start_action] = {
        "start": 1.0,
        "start-ready": ready_now,
        "start-shots": shots_now / 50.0,
        "start-wave": wave,
        "start-lives": lives,
    }
    for effect in placement_effects(env):
        kind_name = "wall"
        cost = rules.WALL_COST
        if effect.kind == TOWER:
            kind_name = "tower"
            cost = rules.TOWER_COST
        shots_after = shots_now + effect.exposure_gain
        if shots_after not in ready_memo:
            ready_memo[shots_after] = readiness(shots_after, env.waves, env.wave)
        ready_after = ready_memo[shots_after]
        features[effect.action] = {
            kind_name: 1.0,
            "ready-gain": (ready_after - ready_now) / cost,
            "shots-gain": effect.exposure_gain / cost / 10.0,
            "path-gain": effect.path_gain / 10.0,
            "cell-coverage": effect.cell_coverage / 4.0,
            "build-ready": ready_after,
            "build-shots": shots_after / 50.0,
            "build-wave": wave,
            "build-lives": lives,
        }
    return features
