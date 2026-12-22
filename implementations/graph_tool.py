"""Research-graph maintenance tool (kept for compatibility; the work is done by research_controller.py).

RESEARCH_GRAPH.json is the source of truth. The commands of the original tool still work:

  python implementations/graph_tool.py render                 -> writes research/HYPOTHESES.md (and the other views)
  python implementations/graph_tool.py set H1 status supported results "text..." confidence "high"
  python implementations/graph_tool.py edge A2 A1 supports

`set` and `edge` now run through the operation graph (validate, propagate, select, render follow). Every other
operation (generate, expand, evaluate, combine, propagate, reopen, select, tree) is a command of
implementations/research_controller.py; see its docstring. The original 2026-12-21 tool is archived as
research/archive/graph_tool_v1.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_controller as rc  # noqa: E402

load, save, render = rc.load, rc.save, rc.render

if __name__ == "__main__":
    rc.main(sys.argv[1:] or ["render"])
