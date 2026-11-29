"""The experiment's fixed settings (plan.md, "Method"): arms, policy kwargs, paths, seeds.

Standard library only, so both venvs import it: the experiment's own (checks, memory guard,
aggregation) and gthbaselines' (torch and the harness: `gth evaluate`, the load gate).
Paths are relative to the research checkout's root, where every step runs, so the policy
kwargs recorded in run.json are relative too (docs/experiments.md, "The eval block").
"""

import json
import os

EXP_ID = "2026-11-29-jowa-mspacman-borrow"
EXP_DIR = "experiments/" + EXP_ID
RUNS = "runs/" + EXP_ID
JOWA_DIR = "runs/gthbaselines/JOWA"
WEIGHTS_DIR = RUNS + "/weights"  # a symlink run.sh makes to ~/.cache/jowa or $JOWA_WEIGHTS_DIR
DATA_DIR = RUNS + "/data"  # gth evaluate's data directory: ALE needs no BIOS, so it is empty
PROTOCOL_STEM = "jowa2025-v2-mspacman-full"
EVAL_KEY = "file:" + PROTOCOL_STEM
EVAL_DIR = EXP_DIR + "/eval/file-" + PROTOCOL_STEM
PROTOCOL_FILE = EXP_DIR + "/src/protocols/" + PROTOCOL_STEM + ".toml"
GAME = "atari-ms-pacman"
GATE_GAME = "atari-seaquest"
LIB_TREE = "bf4ea730eaed192a003e0810d78d6b98df9af13b"  # git rev-parse HEAD:lib/gthbaselines
HARNESS_COMMIT = "b2d8aa31e845b242c2f3493fe62c87abffe65eb0"  # lib/gthbaselines/check.sh's pin
JOWA_COMMIT = "8cb02c5e6768a948c566a9012ac8a4fc420c6970"

# Seeds (plan.md): the protocol's policy and env seed, the bootstrap's two generators, the
# load gate's noise frames.
POLICY_SEED = 0
ENV_SEED = 0
BOOT_SEED_MEAN = 0
BOOT_SEED_DIFF = 1
NOISE_SEED = 0
SEEDS = [0, 1]
RESAMPLES = 10000
CONFIDENCE = 0.95
EPISODES = 32
MEM_CAP_GB = 6.0
RECON_FRAMES = 64

ARMS = ["berzerk_full18", "berzerk_mask9", "mspacman_mask9", "random_full18"]
JOWA_ARMS = {  # arm: (task_game, mask_game); the plan's null mask is spelled "atari_full"
    "berzerk_full18": ("Berzerk", "atari_full"),
    "berzerk_mask9": ("Berzerk", "MsPacman"),
    "mspacman_mask9": ("MsPacman", "MsPacman"),
}
VARIANTS = {
    "berzerk_full18": "JOWA-150M pretrained, greedy (no planning), zero-shot; Berzerk's task "
    "embedding; all 18 ALE actions",
    "berzerk_mask9": "JOWA-150M pretrained, greedy (no planning), zero-shot; Berzerk's task "
    "embedding; MsPacman's 9-action mask",
    "mspacman_mask9": "JOWA-150M pretrained, greedy (no planning), zero-shot; MsPacman's own "
    "task embedding; MsPacman's 9-action mask",
    "random_full18": "atari-random-full18-v1: uniform over ALE's 18 actions",
}
JOWA_SPEC = "logged_jowa:LoggedJowaPolicy"
RANDOM_SPEC = "atari_random:AtariRandomPolicy"

# The rules' differences (plan.md, "Success criteria"): name -> (x, y), x - y.
DIFFS = {
    "diff_berzerk_mask9_vs_mspacman_mask9": ("berzerk_mask9", "mspacman_mask9"),
    "diff_berzerk_full18_vs_mspacman_mask9": ("berzerk_full18", "mspacman_mask9"),
    "diff_berzerk_mask9_vs_berzerk_full18": ("berzerk_mask9", "berzerk_full18"),
    "diff_berzerk_full18_vs_random_full18": ("berzerk_full18", "random_full18"),
    "diff_berzerk_mask9_vs_random_full18": ("berzerk_mask9", "random_full18"),
    "diff_mspacman_mask9_vs_random_full18": ("mspacman_mask9", "random_full18"),
}

# cheng2025jointly#C18 (context only, results.md "Notes"): MsPacman references.
C18_JOWA150M_FINETUNED_PLANNING = 2016.7
C18_RANDOM = 307.3
C18_DQN = 3085.6


def context_steps(jowa_dir=JOWA_DIR):
    """Upstream's buffer_size for Berzerk in eval/JOWA_150M_raw_scores.json at 8cb02c5, which
    the plan fixes for all three JOWA arms; raises if it is missing (the plan says stop)."""
    path = os.path.join(jowa_dir, "eval", "JOWA_150M_raw_scores.json")
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    entry = table.get("Berzerk")
    if not isinstance(entry, dict) or "buffer_size" not in entry:
        raise SystemExit("%s has no buffer_size for Berzerk; the plan says stop" % path)
    value = entry["buffer_size"]
    if isinstance(value, list):
        if len(value) != 1:
            raise SystemExit("%s: Berzerk's buffer_size is %r, not one value" % (path, value))
        value = value[0]
    if not isinstance(value, int):
        raise SystemExit("%s: Berzerk's buffer_size %r isn't an integer" % (path, value))
    return value


def jowa_kwargs(arm, size, device, ctx):
    """The policy kwargs of a JOWA arm; only task_game and mask_game differ between arms."""
    task_game, mask_game = JOWA_ARMS[arm]
    return {
        "jowa_dir": JOWA_DIR,
        "weights_dir": WEIGHTS_DIR,
        "size": size,
        "device": device,
        "precision": "float32",
        "threads": 1,
        "task_game": task_game,
        "mask_game": mask_game,
        "context_steps": ctx,
        "epsilon": 0.001,
        "q_dropout": "upstream",
        "planning": "greedy",
        "action_set": "atari_full",
    }


def arm_policy(arm, size, device, ctx):
    """(spec, kwargs) for `gth evaluate`."""
    if arm == "random_full18":
        return RANDOM_SPEC, {}
    return JOWA_SPEC, jowa_kwargs(arm, size, device, ctx)
