"""Runs one of the experiment's modules under ``python -I`` (which puts neither the script's
directory nor PYTHONPATH on sys.path): adds src/ and, when given, the checkout's lib/ (for
gthbaselines) to sys.path, then runs the module as __main__. Spawned workers inherit sys.path.

    python -I -B -X utf8 src/launch.py [--lib LIB] MODULE [ARGS...]
"""

import os
import runpy
import sys

here = os.path.dirname(os.path.realpath(__file__))
args = sys.argv[1:]
if args[:1] == ["--lib"]:
    sys.path.insert(0, os.path.realpath(args[1]))
    args = args[2:]
sys.path.insert(0, here)
sys.argv = args
runpy.run_module(args[0], run_name="__main__", alter_sys=True)
