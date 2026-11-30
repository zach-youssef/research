"""Constants shared by every stage (plan.md, "Method"). Standard library only, so every venv
(the experiment's, gthbaselines', the ale-py venv) can import it."""

import os

EXP_ID = "2026-11-30-jowa-8bit-tokenizer-fit"
SRC = os.path.dirname(os.path.realpath(__file__))
EXP_DIR = os.path.dirname(SRC)
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
RUNS = os.path.join(REPO, "runs", EXP_ID)
STUB_GAMES = os.path.join(SRC, "games")

MEM_CAP_GB = 6.0
N_FRAMES = 256          # per game per source
STRIDE = 8              # every 8th agent step
FRAMESKIP = 4
ATTRACT_STEPS = 64      # the no-input sequence of the pixel check
OFFSETS = tuple(range(-3, 4))
DEMO_FIRST, DEMO_LAST = 450, 2700
MAX_GAP = 2             # agent steps between a target step and the labelled sample taken for it
# Gradius and Thunder Force III: one capture of their demo loops, long enough for the last
# target's nearest-sample window (review round 1: 10800 frames ended at step 2699).
DEMO_FRAMES = FRAMESKIP * (DEMO_LAST + MAX_GAP + 1)
MACSMOKE_STEPS = (20, 60, 100, 150, 200, 300, 400, 500)
GATE_FRAMES = 64
NOISE_SEED = 1
BOOT_SEED = 0
BOOT_RESAMPLES = 10000
UPSTREAM_SEED = 0
TOK_BATCH = 64
TOK_THREADS = 4
GATE_MAX = 0.1          # load check: the first 64 harness Seaquest frames
NOISE_MIN = 0.5         # load check: uniform noise
RESIZE_MAX = 0          # guard: a full-frame-box harness export against A (Supervisor, 2026-11-30)
MAX_EPISODES = 40       # back-to-back seeded episodes (Atari) before a shortfall is reported

PRETRAIN = ["assault", "demon_attack", "phoenix", "seaquest", "space_invaders", "star_gunner"]
HELD_OUT = ["alien", "gravitar", "ms_pacman", "pong", "robotank", "yars_revenge"]
ATARI = PRETRAIN + HELD_OUT
# name: (harness id, platform, script, first sampled agent step)
SHOOTERS = {
    "zanac": ("zanac", "nes", "random-play", 64),
    "gradius": ("gradius", "nes", "attract", DEMO_FIRST),
    "gunhed": ("gunhed", "pce", "random-play", 64),
    "thunder_force_iii": ("thunder-force-iii", "genesis", "attract", DEMO_FIRST),
}
PLATFORMS = {"nes": ["zanac", "gradius"], "pce": ["gunhed"], "genesis": ["thunder_force_iii"]}
VARIANTS = ["a", "b_squash", "b_letterbox", "c"]

# Native screen (height, width) of each core's output for these games, measured while writing
# the code: an export at this size is the identity (area and bilinear agree exactly); the run
# re-checks that (`native_maxdiff_<game>`).
NATIVE = dict({g: (210, 160) for g in ATARI}, zanac=(224, 256), gradius=(224, 256),
              gunhed=(240, 256), thunder_force_iii=(224, 320))

from crops import CROPS  # noqa: E402,F401  (plan.md: the boxes live in src/crops.py)


def harness_id(game):
    return SHOOTERS[game][0] if game in SHOOTERS else "atari-" + game.replace("_", "-")


def start_step(game):
    return SHOOTERS[game][3] if game in SHOOTERS else STRIDE


def target_steps(game, n=N_FRAMES):
    """The agent steps sampled (plan.md, "Frames"): every 8th from the game's start, or for the
    demo-loop games n evenly spaced over steps 450-2,700."""
    if game in SHOOTERS and SHOOTERS[game][2] == "attract":
        if n == 1:
            return [DEMO_FIRST]
        return [DEMO_FIRST + round(i * (DEMO_LAST - DEMO_FIRST) / (n - 1)) for i in range(n)]
    s = start_step(game)
    return [s + STRIDE * i for i in range(n)]


def games():
    return ATARI + list(SHOOTERS)
