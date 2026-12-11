#!/usr/bin/env python
"""Summarize a benchmark log written by environment.py --log (same columns as get_benchmark.py)."""
import sys
import pandas as pd

log = sys.argv[1]
cols = ["test_case", "method", "success", "steps", "planning_time", "robot_time"]
d = pd.read_csv(log, names=cols, header=None, skipinitialspace=True)
d["success"] = d["success"].astype(str).str.strip().map({"True": 1, "False": 0})
pd.set_option("display.width", 200)
print("[demo] per run:")
print(d.to_string(index=False))
print("\n[demo] per method (mean over runs; steps = number of actions, times in s):")
g = d.groupby("method").agg(runs=("success", "size"), success_rate=("success", "mean"),
                           actions=("steps", "mean"), planning_time=("planning_time", "mean"),
                           robot_time=("robot_time", "mean"))
print(g.round(3).to_string())
succ = d[d.success == 1].groupby("method")[["steps", "planning_time", "robot_time"]].mean()
if len(succ):
    print("\n[demo] per method, successful runs only:")
    print(succ.round(3).to_string())
