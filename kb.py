#!/usr/bin/env python3
"""Knowledge-base tool: check, index, new, search, show (docs/knowledge-base.md, "Tools")."""

import os
import sys

# The package lives in tools/kb; put tools/ first so `kb` isn't this file.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))

from kb.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
