"""Tier S: the seeded synthetic game generator and attempt simulator (``generate``)."""

from .generate import FULL, SMOKE, SynthConfig, descriptors, generate_game, simulate_history

__all__ = ["FULL", "SMOKE", "SynthConfig", "descriptors", "generate_game", "simulate_history"]
