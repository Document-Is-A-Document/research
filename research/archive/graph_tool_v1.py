"""Research-graph maintenance tool. RESEARCH_GRAPH.json is the source of truth.

  python implementations/graph_tool.py render                 -> writes research/HYPOTHESES.md
  python implementations/graph_tool.py set H1 status supported results "text..." confidence "high"
  python implementations/graph_tool.py edge A2 A1 supports
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "research", "RESEARCH_GRAPH.json")
MD = os.path.join(ROOT, "research", "HYPOTHESES.md")
TRACKS = {"A": "Exact computational acceleration", "B": "Representational compression",
          "C": "Architectural reinvention", "D": "Parallel generation", "E": "Computation elimination",
          "F": "Intelligence distillation", "G": "Memory and knowledge", "H": "Unconventional inventions"}


def load():
    return json.load(open(G, encoding="utf-8"))


def save(g):
    json.dump(g, open(G, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def render(g):
    out = ["# HYPOTHESES", "",
           "Generated from `RESEARCH_GRAPH.json` by `implementations/graph_tool.py render`. Do not edit by hand.", "",
           f"{len(g['nodes'])} hypotheses, {len(g['edges'])} edges.", "",
           "## Status overview", "", "| ID | Status | Confidence | Question |", "|---|---|---|---|"]
    for n in g["nodes"]:
        out.append(f"| {n['id']} | {n['status']} | {n['confidence']} | {n['question']} |")
    for t, name in TRACKS.items():
        out += ["", f"## Track {t} — {name}", ""]
        for n in [x for x in g["nodes"] if x["track"] == t]:
            out += [f"### {n['id']} — {n['question']}", "",
                    f"- **Hypothesis:** {n['hypothesis']}", f"- **Mathematical formulation:** {n['math']}",
                    f"- **Assumptions:** {n['assumptions']}", f"- **Expected advantage:** {n['advantage']}",
                    f"- **Existing research:** {n['prior_art']}",
                    f"- **Predicted failure conditions:** {n['failure_conditions']}",
                    f"- **Experiment:** {n['experiment']}",
                    f"- **Results:** {n['results'] or '(none yet)'}",
                    f"- **Confidence:** {n['confidence']}", f"- **Status:** {n['status']}"]
            ed = [e for e in g["edges"] if e["from"] == n["id"] or e["to"] == n["id"]]
            if ed:
                out.append("- **Edges:** " + "; ".join(f"{e['from']} {e['type']} {e['to']}" for e in ed))
            out.append("")
    open(MD, "w", encoding="utf-8").write("\n".join(out))
    print(f"rendered {len(g['nodes'])} nodes -> {MD}")


if __name__ == "__main__":
    g = load(); cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    if cmd == "set":
        node = next(n for n in g["nodes"] if n["id"] == sys.argv[2])
        kv = sys.argv[3:]
        for k, v in zip(kv[::2], kv[1::2]):
            assert k in node, k
            node[k] = v
        save(g)
    elif cmd == "edge":
        g["edges"].append({"from": sys.argv[2], "to": sys.argv[3], "type": sys.argv[4]}); save(g)
    render(g)
