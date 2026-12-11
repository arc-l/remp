#!/usr/bin/env python
"""Run upstream environment.py unchanged, but with a configurable MCTS time budget.

environment.py hardcodes `MCTS(40, pool)` (PMMR-40). We patch mcts.search.MCTS so
that the budget comes from $MCTS_TIME (default 40) and then execute environment.py
as __main__ with the original CLI arguments (--method/--case/--log).
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import mcts.search as search  # noqa: E402

_budget = float(os.environ.get("MCTS_TIME", "40"))
_Orig = search.MCTS


class MCTS(_Orig):
    def __init__(self, time_limit, pool=None):
        super().__init__(_budget, pool)


search.MCTS = MCTS
print(f"[run_case] MCTS time budget per planning call: {_budget:.0f} s", flush=True)
sys.argv = ["environment.py"] + sys.argv[1:]
runpy.run_path("environment.py", run_name="__main__")
