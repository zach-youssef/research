"""The shared genre model behind tier S: what kinds of things a vertical shmup puts on screen,
which affordances each kind has, and which perceptual descriptors go with it.

Descriptors are tied to affordances through the kind, so generic insights exist ("small, fast,
red or pink things heading down kill on contact"), but loosely: a share of each game's
clusters takes another kind's colours (``COLOUR_SWAP_P``), so a rule written on one game
transfers imperfectly to the next.
"""

from __future__ import annotations

COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white",
           "grey", "brown")
REGIONS = ("top", "middle", "bottom", "left", "right")

# Per kind: affordances, hit and score ranges, descriptor ranges (size in px, speed in px/s,
# heading in degrees clockwise from screen-up, so 180 is straight down), the mean instances on
# screen per second (``rate``, log-uniform), the per-instance, per-second chance of killing the
# player when the player isn't invulnerable (``danger``), and the chance it is listed among the
# clusters near a death (``near_p``).
KINDS = {
    "bullet": dict(deadly=True, shootable=False, pickup=False, hits=(1, 1), score=(0, 0),
                   colours=("red", "pink", "orange", "purple", "white"), size=(4, 10),
                   speed=(120, 280), heading=(180, 60), regions=("top", "middle"),
                   rate=(0.8, 3.0), danger=(0.0025, 0.005), near_p=0.5),
    "air": dict(deadly=True, shootable=True, pickup=False, hits=(1, 3), score=(100, 500),
                colours=("green", "grey", "blue", "white"), size=(16, 32), speed=(60, 160),
                heading=(180, 45), regions=("top", "left", "right"), rate=(0.4, 1.6),
                danger=(0.001, 0.003), near_p=0.3),
    "heavy": dict(deadly=True, shootable=True, pickup=False, hits=(8, 30), score=(2000, 10000),
                  colours=("grey", "brown", "blue"), size=(48, 96), speed=(10, 40),
                  heading=(180, 20), regions=("top",), rate=(0.05, 0.3),
                  danger=(0.004, 0.008), near_p=0.2),
    "ground": dict(deadly=False, shootable=True, pickup=False, hits=(1, 4), score=(200, 800),
                   colours=("brown", "green", "grey"), size=(16, 40), speed=(30, 40),
                   heading=(180, 5), regions=("top",), rate=(0.4, 1.6), danger=(0, 0),
                   near_p=0.3),
    "pickup": dict(deadly=False, shootable=False, pickup=True, hits=(1, 1), score=(0, 1000),
                   colours=("yellow", "green", "blue", "red"), size=(10, 16), speed=(20, 50),
                   heading=(180, 180), regions=("top", "middle"), rate=(0.05, 0.3),
                   danger=(0, 0), near_p=0.15),
    "hazard": dict(deadly=True, shootable=False, pickup=False, hits=(1, 1), score=(0, 0),
                   colours=("cyan", "white", "blue"), size=(32, 120), speed=(0, 30),
                   heading=(180, 90), regions=("top", "left", "right"), rate=(0.05, 0.3),
                   danger=(0.006, 0.012), near_p=0.15),
    "decoy": dict(deadly=False, shootable=False, pickup=False, hits=(1, 1), score=(0, 0),
                  colours=("orange", "yellow", "white", "grey"), size=(16, 64), speed=(0, 60),
                  heading=(180, 180), regions=("top", "middle", "bottom"), rate=(0.3, 2.0),
                  danger=(0, 0), near_p=0.5),
}
KIND_ORDER = ("bullet", "air", "heavy", "ground", "pickup", "hazard", "decoy")
KIND_MIX = (0.20, 0.25, 0.07, 0.15, 0.08, 0.05, 0.20)
# Kinds every game has at least one of, so each affordance has positives.
REQUIRED_KINDS = ("bullet", "air", "ground", "pickup", "decoy")

COLOUR_SWAP_P = 0.15      # a cluster takes another kind's palette (descriptor noise)
STAGE_FIRST_P = (0.6, 0.2, 0.12, 0.08)   # the stage a cluster first appears in (rare clusters)
