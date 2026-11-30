"""Crop boxes for variants B-squash and B-letterbox (plan.md, "Variants").
Fixed when the code is reviewed at code-ready; never changed once the full run starts."""

# Crop boxes for variant B, (x, y, w, h) in native pixels (plan.md, "Variants"): the HUD and
# borders removed, chosen from the smoke's contact sheets before the full run.
CROPS = {
    "assault": (8, 0, 152, 184),
    "demon_attack": (8, 14, 152, 172),
    "phoenix": (8, 18, 152, 167),
    "seaquest": (8, 44, 152, 140),
    "space_invaders": (0, 22, 160, 166),
    "star_gunner": (8, 30, 152, 152),
    "alien": (8, 0, 152, 172),
    "gravitar": (0, 20, 160, 175),
    "ms_pacman": (0, 0, 160, 172),
    "pong": (0, 34, 160, 160),
    "robotank": (8, 64, 152, 100),
    "yars_revenge": (8, 0, 152, 198),
    "zanac": (16, 24, 224, 200),
    "gradius": (8, 16, 240, 176),
    "gunhed": (16, 24, 224, 208),
    "thunder_force_iii": (0, 24, 320, 168),
}


SIZE = 84


def letterbox_size(h, w):
    """(height, width) of the scaled crop: its longer side 84, its aspect kept (square pixels)."""
    if w >= h:
        return max(1, round(SIZE * h / w)), SIZE
    return SIZE, max(1, round(SIZE * w / h))
