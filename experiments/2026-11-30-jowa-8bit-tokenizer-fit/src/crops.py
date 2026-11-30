"""Crop boxes for variants B-squash and B-letterbox (plan.md, "Variants").
Fixed when the code is reviewed at code-ready; never changed once the full run starts."""

# Crop boxes for variant B, (x, y, w, h) in native pixels (plan.md, "Variants"): the score,
# lives and status HUD and dead borders removed, the playfield kept. Chosen by eye on
# 2026-11-30 from the --sheets run's max-over-16-frames images (8-pixel grid), before any
# measured ratio of a full run; fixed at code-ready.
CROPS = {
    "assault": (0, 14, 160, 172),         # score above, lives and heat bar below the ground line
    "demon_attack": (0, 16, 160, 172),    # score above, lives below the ground
    "phoenix": (0, 16, 160, 168),         # score above, the floor band below
    "seaquest": (8, 26, 152, 136),        # score above; oxygen bar, lives and logo below
    "space_invaders": (0, 22, 160, 172),  # scores above, ground line below
    "star_gunner": (0, 30, 160, 156),     # score and lives above, floor band below
    "alien": (8, 0, 152, 172),            # score and lives below the maze
    "gravitar": (0, 30, 160, 160),        # score and fuel above
    "ms_pacman": (0, 0, 160, 172),        # lives, fruit and score below the maze
    "pong": (0, 34, 160, 160),            # scores and the walls' outer rows
    "robotank": (8, 20, 152, 108),        # the 3D view only: score above, radar and gauges below
    "yars_revenge": (0, 0, 160, 192),     # no HUD in play; the black rows below
    "zanac": (0, 32, 256, 192),           # the score and lives overlay at the top
    "gradius": (0, 0, 256, 200),          # power meter, score and lives below
    "gunhed": (0, 32, 256, 208),          # the score and lives overlay at the top
    "thunder_force_iii": (0, 32, 320, 192),  # the score and weapon panel at the top
}


SIZE = 84


def letterbox_size(h, w):
    """(height, width) of the scaled crop: its longer side 84, its aspect kept (square pixels)."""
    if w >= h:
        return max(1, round(SIZE * h / w)), SIZE
    return SIZE, max(1, round(SIZE * w / h))
