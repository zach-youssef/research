"""What X4c's ladder runner took from stage 1's Stage P module, mapped onto lib/gthrun.

Stage 2 measures no settings (Stage P stays in stage 1), so only the bookkeeping the arm runner
calls is left: freeing and peaks (gthrun.device), loader shutdown (gthrun.loader), and stage 1's
card margin. GB here is stage 1's GiB, as FREE_MARGIN was fixed in it (gthrun.memguard.GB is
1e9 and is used for the memory caps)."""

import torch

from gthrun.device import free_device, reset_peaks  # noqa: F401
from gthrun.loader import shutdown  # noqa: F401

GB = 1024 ** 3
FREE_MARGIN = 1.5 * GB  # the arm leaves 1.5 GiB of the card free, as R3's rung did


def setting_fields(s):
    return {k: s[k] for k in ("precision", "recompute", "dec_chunk", "compile", "workers", "pin_memory", "sa_detach")}


def card_total(device):
    return torch.cuda.get_device_properties(0).total_memory if device == "cuda" else float("inf")
