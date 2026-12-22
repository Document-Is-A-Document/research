#!/usr/bin/env python3
"""Research controller: a typed research graph processed by an executable graph of operations.

Artefacts (all under research/):
  RESEARCH_GRAPH.json     typed nodes and typed edges (the scientific content; source of truth)
  OPERATION_GRAPH.json    the operations below as nodes, the flow between them, their parameters, and a log of runs
  NEXT_EXPERIMENTS.md     written by `select`
  HYPOTHESES.md, UNEXPLAINED_ANOMALIES.md, VERIFIED_DISCOVERIES.md   written by `render`

Operations (each is a node of OPERATION_GRAPH.json; after an operation the controller runs the operations that
the operation graph lists under "then", so the processing chain is data, not code):

  generate ID type=hypothesis path=C title=... summary=... [p= impact= cost_hours= info_gain= allocation= ...]
  expand PARENT ID title=... summary=...        child candidate under a question / bottleneck / hypothesis (tree)
  evaluate ID outcome=supports|contradicts|mixed|inconclusive file=results/x.json note=... [status= stage= classification= decisive=1]
  combine A B ID interaction=... [prediction= incompatibilities= p= impact= cost_hours= info_gain=]
  propagate                                     push evidence along edges; recompute p_current / impact_current
  reopen ID reason=... [p=]                     put a refuted / deferred / closed node back among the candidates
  select [budget=HOURS] [top=N]                 rank open nodes with and without the graph terms; write NEXT_EXPERIMENTS.md
  render                                        regenerate the Markdown views
  validate                                      schema check (run first by every chain)
  set ID key value [key value ...]              legacy graph_tool command (edits fields; then validate + render)
  edge FROM TO TYPE                             add a typed edge (then propagate, select, render)
  tree [ID]                                     print the candidate tree under each question / bottleneck

Plain python3, standard library only. Tests: tests/test_research_controller.py (python3 -m pytest tests/test_research_controller.py).

Honesty rules built in: `evaluate` refuses an evidence file that does not exist and refuses to raise a stage without
one; priors (p, impact, information gain, cost) are judgments and are labelled as such wherever they are printed;
the exploration bonus is a UCB-style heuristic with no guarantee claimed.
"""
import copy
import datetime
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH = os.path.join(ROOT, "research")
GRAPH = os.path.join(RESEARCH, "RESEARCH_GRAPH.json")
OPGRAPH = os.path.join(RESEARCH, "OPERATION_GRAPH.json")
NEXT_MD = os.path.join(RESEARCH, "NEXT_EXPERIMENTS.md")
HYP_MD = os.path.join(RESEARCH, "HYPOTHESES.md")
ANOM_MD = os.path.join(RESEARCH, "UNEXPLAINED_ANOMALIES.md")
VERIFIED_MD = os.path.join(RESEARCH, "VERIFIED_DISCOVERIES.md")
LINEAGE = os.path.join(RESEARCH, "DISCOVERY_LINEAGE.json")

NODE_TYPES = ["question", "bottleneck", "hypothesis", "proposition", "algorithm", "implementation", "result",
              "counterexample", "negative_result", "verified_discovery", "anomaly", "combined_invention"]
EDGE_TYPES = ["derived_from", "depends_on", "supports", "contradicts", "generalises", "specialises", "competes_with",
              "can_combine_with", "shares_structure_with", "invalidates_assumption_of", "requires_verification"]
LEGACY_EDGE = {"combines_with": "can_combine_with", "alternative_to": "competes_with"}
PATHS = {"A": "Exact execution", "B": "Representational transformation", "C": "New architecture",
         "D": "Knowledge-computation decoupling", "none": "No single path (bounds, methods, cross-path)"}
CLASSES = ["speculative insight", "mathematical conjecture", "proven mathematical result", "experimental observation",
           "reproduced discovery", "verified engineering improvement", "potentially original invention",
           "demonstrated scalable breakthrough"]
STAGES = {0: "none", 1: "Mathematical formulation", 2: "Testable predictions", 3: "Minimal falsification experiment",
          4: "Working prototype", 5: "Competitive baseline comparison", 6: "Held-out evaluation",
          7: "Scaling experiments", 8: "Independent reproduction", 9: "Prior-art verification",
          10: "Practical integration"}
TRACKS = {"A": "Exact computational acceleration", "B": "Representational compression",
          "C": "Architectural reinvention", "D": "Parallel generation", "E": "Computation elimination",
          "F": "Intelligence distillation", "G": "Memory and knowledge", "H": "Unconventional inventions"}

# status classes used by propagate and select
POS = {"supported", "verified", "stands"}
PART = {"partially_supported", "stands_with_correction"}
NEG = {"refuted"}
VOID = {"withdrawn", "superseded", "failed", "invalid"}
CANDIDATE_STATUS = {"proposed", "open", "selected", "deferred", "inconclusive", "reopened", "partially_supported"}
CANDIDATE_TYPES = {"hypothesis", "algorithm", "combined_invention", "anomaly", "question"}
STATUSES = sorted(POS | PART | NEG | VOID | CANDIDATE_STATUS | {"running", "planned", "done", "unverified"})

# Defaults; OPERATION_GRAPH.json "parameters" overrides them, so they can be tuned without touching code.
DEFAULT_PARAMS = {
    "allocation_targets": {"unconventional": 0.30, "existing_generalisation": 0.20, "implementation_evaluation": 0.20,
                           "replication_falsification": 0.15, "prior_art_cross_discipline": 0.10,
                           "infrastructure": 0.05},
    "exploration_c": 0.5,
    "transitive_exponent": 0.5,
    "transitive_passes": 4,
    "pending_verification_damping": 0.5,
    "dependents_info_bonus": 0.10, "dependents_info_cap": 1.5,
    "verification_info_bonus": 0.20, "verification_info_cap": 1.6,
    "limit_removal_impact": 1.2,
    "p_clip": [0.01, 0.95], "impact_clip": [0.1, 10.0],
    "evidence_saturation": True,
    # factor applied to the TARGET's quantity, by edge type, role of the informing node and its status class
    "factors": {
        "depends_on":            {"needed":   {"quantity": "p", "pos": 1.1, "part": 1.0, "neg": 0.25, "void": 0.6}},
        "derived_from":          {"origin":   {"quantity": "p", "pos": 1.0, "part": 1.0, "neg": 0.5, "void": 0.6}},
        "supports":              {"source":   {"quantity": "p", "pos": 1.15, "part": 1.05, "neg": 1.0, "void": 1.0}},
        "contradicts":           {"source":   {"quantity": "p", "pos": 0.6, "part": 0.8, "neg": 1.0, "void": 1.0}},
        "generalises":           {"general":  {"quantity": "p", "pos": 1.2, "part": 1.1, "neg": 0.8, "void": 1.0},
                                  "special":  {"quantity": "p", "pos": 1.1, "part": 1.05, "neg": 0.6, "void": 1.0}},
        "shares_structure_with": {"peer":     {"quantity": "p", "pos": 1.1, "part": 1.05, "neg": 0.85, "void": 1.0}},
        "competes_with":         {"peer":     {"quantity": "impact", "pos": 0.8, "part": 0.9, "neg": 1.0, "void": 1.0}},
        "can_combine_with":      {"peer":     {"quantity": "impact", "pos": 1.25, "part": 1.1, "neg": 0.9, "void": 0.95}},
        "invalidates_assumption_of": {"source": {"quantity": "p", "pos": 0.5, "part": 0.75, "neg": 1.0, "void": 1.0}},
    },
}


# ----------------------------------------------------------------------------------------------- storage

def load(path=GRAPH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(g, path=GRAPH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(g, f, indent=1, ensure_ascii=False)
        f.write("\n")


def load_ops(path=OPGRAPH):
    if os.path.exists(path):
        return load(path)
    return {"meta": {}, "operations": {}, "parameters": {}, "runs": []}


def params(ops=None):
    p = copy.deepcopy(DEFAULT_PARAMS)
    for k, v in ((ops or {}).get("parameters") or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict) and k != "factors":
            p[k].update(v)
        else:
            p[k] = v
    return p


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def node_map(g):
    return {n["id"]: n for n in g["nodes"]}


def status_class(n):
    s = n.get("status", "")
    if s in POS:
        return "pos"
    if s in PART:
        return "part"
    if s in NEG:
        return "neg"
    if s in VOID:
        return "void"
    return "open"


def is_candidate(n):
    """Open candidates of `select`: hypotheses, algorithms, combined inventions, anomalies and questions whose
    status is open, and implementation nodes that are planned (verification experiments nobody runs yet)."""
    if not n.get("selection"):
        return False
    if n.get("type") == "implementation":
        return n.get("status") == "planned"
    return n.get("type") in CANDIDATE_TYPES and n.get("status") in CANDIDATE_STATUS


def is_test(n):
    """A node counts as a test for the exploration term if it carries at least one evidence entry that is a result
    (not merely the document in which the idea is stated), or is an experiment that is running or done."""
    if n.get("type") == "implementation":
        return n.get("status") in ("running", "done")
    return n.get("type") in ("hypothesis", "algorithm", "combined_invention") and \
        any(e.get("kind", "result") == "result" for e in n.get("evidence", []))


# ----------------------------------------------------------------------------------------------- validate

def validate(g):
    """Return a list of schema errors (empty = valid)."""
    err, ids = [], set()
    for n in g["nodes"]:
        i = n.get("id", "?")
        if i in ids:
            err.append(f"{i}: duplicate id")
        ids.add(i)
        for k in ("type", "path", "summary", "assumptions", "predictions", "evidence", "status", "classification", "stage"):
            if k not in n:
                err.append(f"{i}: missing field {k}")
        if n.get("type") not in NODE_TYPES:
            err.append(f"{i}: unknown type {n.get('type')}")
        if n.get("path") not in PATHS:
            err.append(f"{i}: unknown path {n.get('path')}")
        if n.get("status") not in STATUSES:
            err.append(f"{i}: unknown status {n.get('status')}")
        if n.get("classification") not in CLASSES + ["none"]:
            err.append(f"{i}: unknown classification {n.get('classification')}")
        if n.get("stage") not in STAGES:
            err.append(f"{i}: stage must be an integer 0-10")
        if not isinstance(n.get("evidence", []), list) or not isinstance(n.get("predictions", []), list):
            err.append(f"{i}: evidence and predictions must be lists")
        for e in n.get("evidence", []) if isinstance(n.get("evidence"), list) else []:
            if not isinstance(e, dict) or "file" not in e:
                err.append(f"{i}: every evidence entry needs a file reference")
        needs = (n.get("type") in CANDIDATE_TYPES - {"question", "algorithm"} and n.get("status") in CANDIDATE_STATUS) or \
                (n.get("type") == "implementation" and n.get("status") == "planned")
        if needs and not n.get("selection"):
            err.append(f"{i}: open {n.get('type')} needs selection (p, impact, cost_hours, info_gain)")
        s = n.get("selection")
        if s:
            if not 0 < s.get("p", -1) < 1:
                err.append(f"{i}: selection.p must be in (0,1)")
            if not 0 < s.get("impact", -1) <= 10:
                err.append(f"{i}: selection.impact must be in (0,10]")
            if not s.get("cost_hours", 0) > 0:
                err.append(f"{i}: selection.cost_hours must be > 0")
            if not 0 <= s.get("info_gain", -1) <= 1:
                err.append(f"{i}: selection.info_gain must be in [0,1]")
    for e in g["edges"]:
        if e.get("type") not in EDGE_TYPES:
            err.append(f"edge {e}: unknown type")
        for k in ("from", "to"):
            if e.get(k) not in ids:
                err.append(f"edge {e}: unknown node {e.get(k)}")
    return err


# ----------------------------------------------------------------------------------------------- propagate

def _informers(g):
    """For every node: list of (edge_type, role_of_other, other_id): who informs this node and in which role."""
    inf = {n["id"]: [] for n in g["nodes"]}
    for e in g["edges"]:
        a, b, t = e["from"], e["to"], e["type"]
        if t == "depends_on":                    # a needs b
            inf[a].append((t, "needed", b))
        elif t == "derived_from":                # a derived from b
            inf[a].append((t, "origin", b))
        elif t in ("supports", "contradicts", "invalidates_assumption_of"):   # a informs b
            inf[b].append((t, "source", a))
        elif t == "generalises":                 # a is the general statement, b the special one
            inf[b].append((t, "general", a))
            inf[a].append((t, "special", b))
        elif t == "specialises":                 # a is the special case of b
            inf[a].append(("generalises", "general", b))
            inf[b].append(("generalises", "special", a))
        elif t in ("shares_structure_with", "competes_with", "can_combine_with"):
            inf[a].append((t, "peer", b))
            inf[b].append((t, "peer", a))
    return inf


def propagate(g, par=None):
    """Recompute selection.p_current / impact_current / info_current for every node that has `selection`, from the
    priors and the CURRENT statuses of its neighbours (idempotent: nothing is compounded between calls).

    Direct terms: a neighbour whose status is established (supported / verified / stands), partial, refuted or void
    multiplies the target's probability or impact by the factor of DEFAULT_PARAMS["factors"]. A claim that still
    "requires_verification" by an unfinished node informs with its factor moved half-way to 1.
    Transitive term: if X depends on (or is derived from) an OPEN node whose probability moved by ratio r, X moves
    by r**0.5 (bounded number of passes, so cycles cannot diverge).
    Also returns reopen candidates: refuted / negative nodes one of whose assumptions is invalidated by a node
    that is now supported."""
    par = par or params()
    F = par["factors"]
    nodes = node_map(g)
    inf = _informers(g)
    lo, hi = par["p_clip"]
    ilo, ihi = par["impact_clip"]
    # claims with pending verification
    pending = {}
    for e in g["edges"]:
        if e["type"] == "requires_verification" and nodes[e["to"]].get("status") not in POS | PART | NEG | {"done"}:
            pending.setdefault(e["from"], []).append(e["to"])
    direct = {}
    for i, n in nodes.items():
        if not n.get("selection"):
            continue
        fac, tr = {"p": {"up": [], "down": []}, "impact": {"up": [], "down": []}}, []
        for t, role, o in inf[i]:
            sc = status_class(nodes[o])
            if sc == "open" or t not in F or role not in F[t]:
                continue
            rule = F[t][role]
            f = rule.get(sc, 1.0)
            if o in pending:
                f = 1.0 + (f - 1.0) * par["pending_verification_damping"]
            if f == 1.0:
                continue
            fac[rule["quantity"]]["up" if f > 1 else "down"].append(f)
            tr.append(f"{rule['quantity']} x{f:.2f}: {t} [{role}] {o} ({nodes[o].get('status')}"
                      + (", verification pending" if o in pending else "") + ")")
        tot = {}
        for q in ("p", "impact"):
            tot[q] = 1.0
            for side in ("up", "down"):
                fs = fac[q][side]
                if fs:
                    prod = math.prod(fs)
                    # several pieces of evidence in the same direction are usually correlated: n factors count
                    # as sqrt(n) independent ones
                    tot[q] *= prod ** (1 / math.sqrt(len(fs))) if par.get("evidence_saturation", True) else prod
        if tr and par.get("evidence_saturation", True) and max(len(fac[q][sd]) for q in fac for sd in fac[q]) > 1:
            tr.append(f"net of the direct terms after saturation: p x{tot['p']:.2f}, impact x{tot['impact']:.2f}")
        direct[i] = (tot["p"], tot["impact"], tr)
    # limit-removal bonus: an open node that would invalidate the assumption of a standing limit or bottleneck
    for e in g["edges"]:
        if e["type"] == "invalidates_assumption_of" and e["from"] in direct:
            a, b = nodes[e["from"]], nodes[e["to"]]
            if status_class(a) == "open" and b.get("type") in ("negative_result", "bottleneck", "counterexample") \
                    and status_class(b) in ("pos", "part", "open"):
                fp, fi, tr = direct[e["from"]]
                direct[e["from"]] = (fp, fi * par["limit_removal_impact"],
                                     tr + [f"impact x{par['limit_removal_impact']:.2f}: would remove the limit {b['id']}"])
    ratio = {i: direct[i][0] for i in direct}
    trans = {i: (1.0, []) for i in direct}
    for _ in range(int(par["transitive_passes"])):
        new = {}
        for i in direct:
            f, tr = 1.0, []
            for t, role, o in inf[i]:
                if t in ("depends_on", "derived_from") and o in ratio and status_class(nodes[o]) == "open":
                    r = ratio[o] ** par["transitive_exponent"]
                    if abs(r - 1.0) > 1e-9:
                        f *= r
                        tr.append(f"p x{r:.2f}: {t} {o}, whose own probability moved x{ratio[o]:.2f}")
            new[i] = (f, tr)
        trans = new
        ratio = {i: direct[i][0] * trans[i][0] for i in direct}
    changed = []
    for i, n in nodes.items():
        s = n.get("selection")
        if not s:
            continue
        fp, fi, tr = direct[i]
        tf, ttr = trans[i]
        p = min(hi, max(lo, s["p"] * fp * tf))
        im = min(ihi, max(ilo, s["impact"] * fi))
        old = (s.get("p_current"), s.get("impact_current"))
        s["p_current"], s["impact_current"], s["graph_terms"] = round(p, 4), round(im, 3), tr + ttr
        if old != (s["p_current"], s["impact_current"]):
            changed.append(i)
    reopen = []
    for e in g["edges"]:
        if e["type"] == "invalidates_assumption_of":
            a, b = nodes[e["from"]], nodes[e["to"]]
            if status_class(a) in ("pos", "part") and (b.get("status") in NEG | {"deferred"} or
                                                       b.get("type") == "negative_result"):
                reopen.append({"node": b["id"], "because": a["id"],
                               "reason": f"{a['id']} ({a.get('status')}) invalidates an assumption of {b['id']}"})
    g.setdefault("meta", {})["reopen_candidates"] = reopen
    return {"changed": changed, "reopen_candidates": reopen}


# ----------------------------------------------------------------------------------------------- select

def _tests_by_group(g):
    """Number of tests so far per path and per bottleneck: nodes that carry evidence, plus running implementations."""
    nodes = node_map(g)
    path, bott = {}, {}
    for n in g["nodes"]:
        if not is_test(n):
            continue
        path[n.get("path", "none")] = path.get(n.get("path", "none"), 0) + 1
        for b in n.get("bottleneck", []) or []:
            bott[b] = bott.get(b, 0) + 1
    return path, bott, nodes


def in_progress(g):
    """Candidates that a running implementation node is derived from (already being tested)."""
    nodes = node_map(g)
    run = {}
    for e in g["edges"]:
        if e["type"] == "derived_from" and nodes[e["from"]].get("type") == "implementation" \
                and nodes[e["from"]].get("status") == "running":
            run.setdefault(e["to"], []).append(e["from"])
    return run


def score(g, par=None):
    """Return rows for every candidate with the base score (no graph) and the graph score (+ exploration)."""
    par = par or params()
    propagate(g, par)
    path_n, bott_n, nodes = _tests_by_group(g)
    total = sum(path_n.values())
    running = in_progress(g)
    dependents, verifies = {}, {}
    for e in g["edges"]:
        if e["type"] == "depends_on" and status_class(nodes[e["from"]]) == "open":
            dependents[e["to"]] = dependents.get(e["to"], 0) + 1
        if e["type"] == "requires_verification":
            verifies[e["to"]] = verifies.get(e["to"], 0) + 1
    rows = []
    for n in g["nodes"]:
        if not is_candidate(n):
            continue
        s = n["selection"]
        base = s["p"] * s["impact"] * s["info_gain"] / s["cost_hours"]
        ig, terms = s["info_gain"], list(s.get("graph_terms", []))
        d = dependents.get(n["id"], 0)
        if d:
            f = min(par["dependents_info_cap"], 1 + par["dependents_info_bonus"] * d)
            ig *= f
            terms.append(f"info x{f:.2f}: {d} open node(s) depend on it")
        v = verifies.get(n["id"], 0)
        if v:
            f = min(par["verification_info_cap"], 1 + par["verification_info_bonus"] * v)
            ig *= f
            terms.append(f"info x{f:.2f}: {v} claim(s) wait for it as verification")
        ig = min(1.0, ig)
        graph = s["p_current"] * s["impact_current"] * ig / s["cost_hours"]
        groups = [math.sqrt(math.log(1 + total) / (1 + path_n.get(n.get("path", "none"), 0)))]
        for b in n.get("bottleneck", []) or []:
            groups.append(math.sqrt(math.log(1 + total) / (1 + bott_n.get(b, 0))))
        bonus = par["exploration_c"] * sum(groups) / len(groups)
        rows.append({"id": n["id"], "type": n["type"], "path": n.get("path", "none"),
                     "bottleneck": n.get("bottleneck", []) or [], "allocation": n.get("allocation", "unconventional"),
                     "title": n.get("title") or n.get("question") or n["summary"][:80],
                     "status": n["status"], "resource": n.get("resource", "cloud"),
                     "in_progress": running.get(n["id"], []), "cost_hours": s["cost_hours"],
                     "p": s["p"], "impact": s["impact"], "info_gain": s["info_gain"],
                     "p_current": s["p_current"], "impact_current": s["impact_current"], "info_current": round(ig, 3),
                     "base": 100 * base, "graph": 100 * graph, "bonus": bonus, "final": 100 * graph * (1 + bonus),
                     "terms": terms})
    for key, name in (("base", "rank_base"), ("final", "rank_graph")):
        for r, row in enumerate(sorted(rows, key=lambda x: (-x[key], x["id"])), 1):
            row[name] = r
    rows.sort(key=lambda x: x["rank_graph"])
    return rows


def allocate(g, rows, budget, par=None, spill=False):
    """Fill `budget` container-hours with the best-ranked free candidates under the allocation targets.
    Hours already committed to running implementation nodes count against each class's target. A class that is over
    its target gets nothing; hours that no under-target class can absorb stay unspent (unless spill=True), which is
    the signal to generate candidates in those classes rather than to add to the strongest branch."""
    par = par or params()
    targets = par["allocation_targets"]
    committed = {c: 0.0 for c in targets}
    for n in g["nodes"]:
        if n.get("type") == "implementation" and n.get("status") == "running":
            c = n.get("allocation", "implementation_evaluation")
            committed[c] = committed.get(c, 0.0) + float(n.get("cost_hours", 0) or 0)
    total = sum(committed.values()) + budget
    room = {c: max(0.0, targets.get(c, 0) * total - committed.get(c, 0.0)) for c in committed}
    free = [r for r in rows if not r["in_progress"] and r["resource"] == "cloud"]
    picks, left, taken = [], budget, set()
    for r in free:                                   # pass 1: inside the targets (one overshoot per class allowed)
        c = r["allocation"]
        fits = r["cost_hours"] <= room.get(c, 0.0) + 1e-9 or (room.get(c, 0.0) > 0 and c not in taken)
        if r["cost_hours"] <= left and fits:
            picks.append(dict(r, within_target=True))
            left -= r["cost_hours"]
            room[c] = max(0.0, room[c] - r["cost_hours"])
            taken.add(c)
    if spill:                                        # pass 2 (optional): spend what is left on the best remaining
        chosen = {p["id"] for p in picks}
        for r in free:
            if r["id"] not in chosen and r["cost_hours"] <= left:
                picks.append(dict(r, within_target=False))
                left -= r["cost_hours"]
    return {"picks": picks, "committed": committed, "targets": targets, "budget": budget, "unspent": left,
            "room_left": room, "free_by_class": {c: sum(1 for r in free if r["allocation"] == c) for c in targets},
            "share_now": {c: (committed[c] / sum(committed.values()) if sum(committed.values()) else 0.0)
                          for c in committed}}


def _fmt_rank_table(rows, top):
    out = ["| Rank with graph | Rank without | Change | Node | Type | Path | Allocation | Cost (h) | Score without graph | Score with graph (incl. exploration) | In progress |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows[:top]:
        ch = r["rank_base"] - r["rank_graph"]
        out.append(f"| {r['rank_graph']} | {r['rank_base']} | {'+' if ch > 0 else ''}{ch} | {r['id']} {r['title'][:70]} | {r['type']} | "
                   f"{r['path']} | {r['allocation']} | {r['cost_hours']:g} | {r['base']:.3f} | {r['final']:.3f} | "
                   f"{', '.join(r['in_progress']) or '-'} |")
    return out


def select(g, budget=96.0, top=25, par=None, write=True, quiet=False, spill=False):
    par = par or params(load_ops())
    rows = score(g, par)
    alloc = allocate(g, rows, budget, par, spill)
    nodes = node_map(g)
    base_order = sorted(rows, key=lambda x: x["rank_base"])
    lines = []
    P = lines.append
    P("RANKING WITHOUT GRAPH TERMS  (score = 100 x p x impact x information gain / cost in container-hours)")
    for r in base_order[:top]:
        P(f"  {r['rank_base']:>3}. {r['id']:<14} {r['base']:8.3f}   p={r['p']:.2f} impact={r['impact']:g} info={r['info_gain']:.2f} cost={r['cost_hours']:g}h")
    P("")
    P("RANKING WITH GRAPH TERMS  (propagated p and impact, dependency / verification information, exploration bonus)")
    for r in rows[:top]:
        ch = r["rank_base"] - r["rank_graph"]
        P(f"  {r['rank_graph']:>3}. {r['id']:<14} {r['final']:8.3f}   was {r['rank_base']:>3} ({'+' if ch > 0 else ''}{ch})  "
          f"p={r['p_current']:.2f} impact={r['impact_current']:g} info={r['info_current']:.2f} explore=+{100 * r['bonus']:.0f}%"
          + ("  [in progress: " + ",".join(r["in_progress"]) + "]" if r["in_progress"] else "")
          + ("  [needs: " + r["resource"] + "]" if r["resource"] != "cloud" else ""))
        for t in r["terms"]:
            P(f"         - {t}")
    moved = [r for r in rows if r["rank_base"] != r["rank_graph"]]
    P("")
    P(f"{len(moved)} of {len(rows)} candidates change rank when the graph terms are switched on.")
    P("")
    P(f"NEXT EXPERIMENTS for a budget of {budget:g} container-hours (free cloud candidates, allocation targets applied):")
    for p in alloc["picks"]:
        P(f"  {p['id']:<14} {p['cost_hours']:>5g} h  {p['allocation']:<28} {'within target' if p['within_target'] else 'spill-over (target full)'}  {p['title'][:70]}")
    P(f"  unspent: {alloc['unspent']:g} h. Room left under the targets: "
      + ", ".join(f"{c} {h:.0f} h ({alloc['free_by_class'][c]} free candidates)" for c, h in alloc["room_left"].items() if h > 0.5))
    if not quiet:
        print("\n".join(lines))
    if write:
        _write_next(g, rows, alloc, par, top, nodes)
    return {"rows": rows, "allocation": alloc, "text": lines}


def _write_next(g, rows, alloc, par, top, nodes):
    o = ["# NEXT EXPERIMENTS", "",
         f"Generated by `python3 implementations/research_controller.py select` on {now()} from `RESEARCH_GRAPH.json` "
         "(do not edit by hand; edit the graph and run `select` again).", "",
         "**What the numbers are.** p (probability of success), impact (0-10), information gain (0-1) and cost "
         "(container-hours) are PRIORS: judgments recorded in each node's `selection.basis`, not measurements. The "
         "ranking is a way of spending the next container-hours consistently with those judgments and with the "
         "graph; it proves nothing about any hypothesis. The exploration bonus is a UCB-style heuristic; no regret "
         "guarantee applies here (non-stationary, tiny sample, judged rewards).", "",
         "## 1. Selected next experiments", "",
         f"Budget asked for: {alloc['budget']:g} container-hours; unspent: {alloc['unspent']:g}. Only candidates that are "
         "free (no running experiment is derived from them) and runnable in a cloud container are eligible.", "",
         "| Pick | Node | Path | Allocation class | Cost (h) | Within target | Cheapest decisive experiment | Falsifier / what settles it |",
         "|---|---|---|---|---|---|---|---|"]
    for k, p in enumerate(alloc["picks"], 1):
        n = nodes[p["id"]]
        exp = n.get("experiment") or n.get("settling_experiment") or "-"
        fal = n.get("falsifier") or n.get("failure_conditions") or \
            ("settles the leading explanation: " + n["leading_explanation"] if n.get("leading_explanation") else "-")
        o.append(f"| {k} | **{p['id']}** {p['title']} | {p['path']} | {p['allocation']} | {p['cost_hours']:g} | "
                 f"{'yes' if p['within_target'] else 'no (spill-over)'} | {exp} | {fal} |")
    o += ["", "## 2. Allocation against the directive's targets (section IX)", "",
          "Hours committed = budgets of the implementation nodes whose status is `running` (budget to deadline, not "
          "measured use).", "",
          "| Class | Target | Committed hours | Share now | After the picks above |", "|---|---|---|---|---|"]
    tot = sum(alloc["committed"].values())
    after = dict(alloc["committed"])
    for p in alloc["picks"]:
        after[p["allocation"]] = after.get(p["allocation"], 0.0) + p["cost_hours"]
    tot_after = sum(after.values()) or 1.0
    for c, t in alloc["targets"].items():
        o.append(f"| {c} | {100 * t:.0f}% | {alloc['committed'].get(c, 0):.0f} | "
                 f"{100 * alloc['committed'].get(c, 0) / tot if tot else 0:.0f}% | {100 * after.get(c, 0) / tot_after:.0f}% |")
    under = [f"{c}: {h:.0f} h of room, {alloc['free_by_class'][c]} free cloud candidate(s)" for c, h in alloc["room_left"].items() if h > 0.5]
    o += ["", f"Unspent: {alloc['unspent']:g} h. " + ("Classes still under target after the picks: " + "; ".join(under) + ". "
          "A class that is over its target receives nothing; the unspent hours are a request to GENERATE candidates in "
          "the under-target classes (operations `generate` / `expand`), not to add to the largest class." if under else "")]
    o += ["", "## 3. Ranking with and without the graph terms", "",
          "Score without graph = 100 x p x impact x information gain / cost. Score with graph uses the propagated "
          "probability and impact (section 5), adds information for nodes that other open nodes depend on or that "
          "pending claims wait for, and multiplies by (1 + exploration bonus). A positive change means the graph "
          "moved the node up.", ""]
    o += _fmt_rank_table(rows, top)
    moved = [r for r in rows if r["rank_base"] != r["rank_graph"]]
    o += ["", f"{len(moved)} of {len(rows)} candidates change rank when the graph terms are switched on.", "",
          "## 4. Why each rank moved (graph terms per node)", ""]
    for r in rows[:top]:
        if r["terms"] or r["rank_base"] != r["rank_graph"]:
            o.append(f"- **{r['id']}** (rank {r['rank_base']} -> {r['rank_graph']}; p {r['p']:.2f} -> {r['p_current']:.2f}, "
                     f"impact {r['impact']:g} -> {r['impact_current']:g}, exploration +{100 * r['bonus']:.0f}%): "
                     + ("; ".join(r["terms"]) if r["terms"] else "no edge term; moved only by the exploration bonus or by others moving"))
    o += ["", "## 5. Candidates already being tested, and candidates that need the laptop", "",
          "| Node | Running experiment(s) | Rank with graph |", "|---|---|---|"]
    for r in rows:
        if r["in_progress"]:
            o.append(f"| {r['id']} {r['title'][:80]} | {', '.join(r['in_progress'])} | {r['rank_graph']} |")
    o += ["", "| Node (needs target hardware) | Rank with graph | Cost (h) |", "|---|---|---|"]
    for r in rows:
        if r["resource"] != "cloud":
            o.append(f"| {r['id']} {r['title'][:80]} | {r['rank_graph']} | {r['cost_hours']:g} |")
    o += ["", "## 6. Candidate trees per bottleneck (directive VI)", "",
          "Candidates = hypotheses, algorithms, combined inventions, anomalies and planned verification experiments whose "
          "`bottleneck` field names the row. 'With a result' counts nodes that cite at least one measurement (not merely "
          "the document that states the idea). The directive asks for five to twelve distinct candidates per major bottleneck.", "",
          "| Bottleneck / question | Candidates in the graph | With a result | Being tested | Refuted or withdrawn | Free and open |",
          "|---|---|---|---|---|---|"]
    running = in_progress(g)
    for b in [n for n in g["nodes"] if n["type"] in ("bottleneck", "question")]:
        kids = [n for n in g["nodes"] if b["id"] in (n.get("bottleneck") or [])
                and (n["type"] in CANDIDATE_TYPES or (n["type"] == "implementation" and n["status"] == "planned"))]
        if not kids:
            continue
        o.append(f"| {b['id']} {b.get('title', '')} | {len(kids)} | "
                 f"{sum(1 for k in kids if any(e.get('kind', 'result') == 'result' for e in k.get('evidence', [])))} | "
                 f"{sum(1 for k in kids if k['id'] in running)} | {sum(1 for k in kids if k['status'] in NEG | VOID)} | "
                 f"{sum(1 for k in kids if is_candidate(k) and k['id'] not in running)} |")
    rc = g.get("meta", {}).get("reopen_candidates") or []
    o += ["", "## 7. Reopen candidates raised by propagation", ""]
    o += [f"- {r['node']}: {r['reason']}" for r in rc] or ["None at present: no supported node invalidates an assumption of a refuted or negative node."]
    o += ["", "## 8. Parameters used", "", "```json", json.dumps({k: par[k] for k in par if k != "factors"}, indent=1),
          "```", "", "Edge factors: `OPERATION_GRAPH.json` -> `parameters.factors` (defaults in `research_controller.py`).", ""]
    with open(NEXT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(o))


# ----------------------------------------------------------------------------------------------- mutations

def _base_node(i, type_, path, title, summary, **kw):
    n = {"id": i, "type": type_, "path": path, "title": title, "summary": summary,
         "assumptions": kw.pop("assumptions", ""), "predictions": kw.pop("predictions", []),
         "evidence": kw.pop("evidence", []), "status": kw.pop("status", "proposed"),
         "classification": kw.pop("classification", "speculative insight"), "stage": int(kw.pop("stage", 0))}
    sel = {k: kw.pop(k) for k in ("p", "impact", "cost_hours", "info_gain") if k in kw}
    if sel:
        sel = {k: float(v) for k, v in sel.items()}
        if "success" in kw:
            sel["success"] = kw.pop("success")
        sel["basis"] = kw.pop("basis", "judgment of the session that created the node; not a measurement")
        n["selection"] = sel
    if isinstance(n["predictions"], str):
        n["predictions"] = [n["predictions"]]
    n.update(kw)
    n.setdefault("history", []).append({"at": now(), "op": "generate"})
    return n


def add_edge(g, a, b, t):
    t = LEGACY_EDGE.get(t, t)
    if t not in EDGE_TYPES:
        raise ValueError(f"unknown edge type {t}")
    ids = node_map(g)
    if a not in ids or b not in ids:
        raise ValueError(f"unknown node in edge {a} -> {b}")
    e = {"from": a, "to": b, "type": t}
    if e not in g["edges"]:
        g["edges"].append(e)
    return e


def generate(g, i, type_="hypothesis", path="none", title="", summary="", edges=(), **kw):
    if i in node_map(g):
        raise ValueError(f"node {i} exists")
    n = _base_node(i, type_, path, title, summary, **kw)
    g["nodes"].append(n)
    for a, b, t in edges:
        add_edge(g, a, b, t)
    return n


def expand(g, parent, i, title="", summary="", **kw):
    """Tree-of-thoughts step: a new candidate under `parent`. Under a question or bottleneck it is 'derived_from'
    the parent and competes with its siblings; under a hypothesis it 'specialises' it."""
    nodes = node_map(g)
    p = nodes[parent]
    kw.setdefault("path", p.get("path", "none"))
    if p["type"] in ("question", "bottleneck"):
        kw.setdefault("bottleneck", [parent])
        rel = "derived_from"
    else:
        kw.setdefault("bottleneck", list(p.get("bottleneck", []) or []))
        rel = "specialises"
    n = generate(g, i, kw.pop("type_", "hypothesis"), kw.pop("path"), title, summary, parent=parent, **kw)
    add_edge(g, i, parent, rel)
    return n


def combine(g, a, b, i, interaction, prediction="", incompatibilities="", **kw):
    """Cross-branch invention: a combined_invention node derived from two nodes, with the expected interaction
    stated. Individual factors are never multiplied here: the prediction must be given, and it stays a prediction."""
    nodes = node_map(g)
    A, B = nodes[a], nodes[b]
    if not interaction:
        raise ValueError("combine needs the expected interaction")
    sa, sb = A.get("selection", {}), B.get("selection", {})
    kw.setdefault("p", round(0.8 * min(sa.get("p", 0.3), sb.get("p", 0.3)), 3))
    kw.setdefault("impact", min(10.0, max(sa.get("impact", 3), sb.get("impact", 3)) + 1))
    kw.setdefault("cost_hours", sa.get("cost_hours", 24) + sb.get("cost_hours", 24))
    kw.setdefault("info_gain", max(sa.get("info_gain", 0.5), sb.get("info_gain", 0.5)))
    path = kw.pop("path", None) or (A.get("path") if A.get("path") == B.get("path") else "none")
    bott = sorted(set((A.get("bottleneck") or []) + (B.get("bottleneck") or [])))
    n = generate(g, i, "combined_invention", path, kw.pop("title", f"{a} x {b}"),
                 kw.pop("summary", f"Combination of {a} and {b}: {interaction}"),
                 components=[a, b], expected_interaction=interaction, incompatibilities=incompatibilities,
                 predictions=[prediction] if prediction else [], bottleneck=kw.pop("bottleneck", bott), **kw)
    add_edge(g, i, a, "derived_from")
    add_edge(g, i, b, "derived_from")
    if not any(e["type"] == "can_combine_with" and {e["from"], e["to"]} == {a, b} for e in g["edges"]):
        add_edge(g, a, b, "can_combine_with")
    return n


def evaluate(g, i, outcome, file, note="", status=None, stage=None, classification=None, decisive=False,
             ref="", root=ROOT):
    """Record a result on a node and update status / stage / classification. The evidence file must exist."""
    n = node_map(g)[i]
    if outcome not in ("supports", "contradicts", "mixed", "inconclusive"):
        raise ValueError("outcome must be supports | contradicts | mixed | inconclusive")
    if not file or not os.path.exists(os.path.join(root, file)):
        raise ValueError(f"evidence file not found: {file} (a result cannot be recorded without its file)")
    n["evidence"].append({"file": file, "ref": ref, "outcome": outcome, "note": note, "at": now()})
    old = n["status"]
    if status:
        n["status"] = status
    elif outcome == "supports":
        n["status"] = "supported" if decisive else "partially_supported"
    elif outcome == "contradicts":
        n["status"] = "refuted" if decisive else ("partially_supported" if old in POS | PART else "inconclusive")
    elif outcome in ("mixed", "inconclusive") and old not in POS | NEG:
        n["status"] = "partially_supported" if outcome == "mixed" else "inconclusive"
    if n["status"] not in STATUSES:
        raise ValueError(f"unknown status {n['status']}")
    if stage is not None:
        if int(stage) not in STAGES:
            raise ValueError("stage must be 0-10")
        n["stage"] = int(stage)
    if classification:
        if classification not in CLASSES + ["none"]:
            raise ValueError(f"classification must be one of {CLASSES}")
        n["classification"] = classification
    n.setdefault("history", []).append({"at": now(), "op": "evaluate", "outcome": outcome, "file": file,
                                        "status": [old, n["status"]]})
    return n


def reopen(g, i, reason, p=None):
    n = node_map(g)[i]
    if n["status"] in CANDIDATE_STATUS:
        raise ValueError(f"{i} is already open ({n['status']})")
    if not reason:
        raise ValueError("reopen needs the reason (what new evidence changed the prospects)")
    old = n["status"]
    n["status"] = "reopened"
    s = n.setdefault("selection", {"p": 0.1, "impact": 3.0, "cost_hours": 24.0, "info_gain": 0.5,
                                   "basis": "default set by reopen; revise"})
    if p is not None:
        s["p"] = float(p)
    n.setdefault("history", []).append({"at": now(), "op": "reopen", "from_status": old, "reason": reason})
    return n


# ----------------------------------------------------------------------------------------------- render

def _edges_of(g, i):
    return [e for e in g["edges"] if e["from"] == i or e["to"] == i]


def _ev(n):
    return "; ".join((e.get("ref") + ": " if e.get("ref") else "") + "`" + e["file"] + "`"
                     + (" (" + e["note"] + ")" if e.get("note") else "") for e in n.get("evidence", [])) or "(none)"


def render(g, quiet=False):
    """HYPOTHESES.md (all nodes, legacy layout for the original 40), UNEXPLAINED_ANOMALIES.md (anomaly nodes) and
    VERIFIED_DISCOVERIES.md (from DISCOVERY_LINEAGE.json, if present)."""
    nodes = g["nodes"]
    cnt = {}
    for n in nodes:
        cnt[n["type"]] = cnt.get(n["type"], 0) + 1
    out = ["# HYPOTHESES", "",
           "Generated from `RESEARCH_GRAPH.json` by `implementations/research_controller.py render`. Do not edit by hand.", "",
           f"{len(nodes)} nodes ({', '.join(f'{v} {k}' for k, v in sorted(cnt.items()))}), {len(g['edges'])} typed edges. "
           "Paths: A exact execution, B representational transformation, C new architecture, D knowledge-computation "
           "decoupling. Classification and stage follow RESEARCH_DIRECTIVE.md section XV; a stage is the highest one "
           "for which the node cites evidence, and `selection` values are priors (judgments), not measurements.", "",
           "## Status overview", "", "| ID | Type | Path | Status | Classification | Stage | Title |", "|---|---|---|---|---|---|---|"]
    for n in nodes:
        out.append(f"| {n['id']} | {n['type']} | {n['path']} | {n['status']} | {n['classification']} | {n['stage']} | "
                   f"{n.get('question') or n.get('title') or ''} |")

    def block(n):
        b = [f"### {n['id']} — {n.get('question') or n.get('title') or ''}", "",
             f"- **Type / path:** {n['type']} / {n['path']} ({PATHS[n['path']]})" + (f"; legacy track {n['track']}" if n.get("track") else "")
             + (f"; bottleneck {', '.join(n['bottleneck'])}" if n.get("bottleneck") else ""),
             f"- **{'Hypothesis' if n.get('hypothesis') == n['summary'] else 'Summary'}:** {n['summary']}"]
        if n.get("hypothesis") and n["hypothesis"] != n["summary"]:
            b.append(f"- **Hypothesis:** {n['hypothesis']}")
        if n.get("math"):
            b.append(f"- **Mathematical formulation:** {n['math']}")
        b.append(f"- **Assumptions:** {n['assumptions'] or '(none stated)'}")
        if n.get("predictions") and not n.get("advantage"):      # v1 nodes print their advantage / failure lines below
            b.append("- **Predictions:** " + " | ".join(n["predictions"]))
        for k, lab in (("advantage", "Expected advantage"), ("prior_art", "Existing research"),
                       ("failure_conditions", "Predicted failure conditions"), ("falsifier", "Falsifier"),
                       ("experiment", "Experiment"), ("expected_interaction", "Expected interaction"),
                       ("incompatibilities", "Possible incompatibilities"), ("observed", "Observed"),
                       ("leading_explanation", "Leading explanation"), ("settling_experiment", "Experiment that would settle it"),
                       ("reopen_if", "Reopen if")):
            if n.get(k):
                b.append(f"- **{lab}:** {n[k]}")
        if "results" in n:
            b.append(f"- **Results:** {n['results'] or '(none yet)'}")
        if n.get("audit_note"):
            b.append(f"- **Audit status (M20):** {n['audit_note']}")
        b.append(f"- **Evidence:** {_ev(n)}")
        if n.get("confidence"):
            b.append(f"- **Confidence:** {n['confidence']}")
        b.append(f"- **Status:** {n['status']}; **classification:** {n['classification']}; **stage reached:** {n['stage']} ({STAGES[n['stage']]})"
                 + (f" — {n['stage_note']}" if n.get("stage_note") else ""))
        s = n.get("selection")
        if s:
            b.append(f"- **Selection priors (judgment):** p = {s['p']:g}, impact = {s['impact']:g}/10, cost = {s['cost_hours']:g} container-hours, "
                     f"information gain = {s['info_gain']:g}; allocation class {n.get('allocation', '-')}"
                     + (f"; after propagation p = {s['p_current']:g}, impact = {s['impact_current']:g}" if "p_current" in s else "")
                     + (f". Basis: {s['basis']}" if s.get("basis") else ""))
        ed = _edges_of(g, n["id"])
        if ed:
            b.append("- **Edges:** " + "; ".join(f"{e['from']} {e['type']} {e['to']}" for e in ed))
        b.append("")
        return b

    legacy = [n for n in nodes if n.get("track") and n["type"] in ("hypothesis", "proposition")]
    for t, name in TRACKS.items():
        out += ["", f"## Track {t} — {name}", ""]
        for n in [x for x in legacy if x["track"] == t]:
            out += block(n)
    rest = [n for n in nodes if n not in legacy]
    for ty in NODE_TYPES:
        sel = [n for n in rest if n["type"] == ty]
        if sel:
            out += ["", f"## Nodes of type {ty}", ""]
            for n in sel:
                out += block(n)
    with open(HYP_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    an = [n for n in nodes if n["type"] == "anomaly"]
    if an:
        a = ["# UNEXPLAINED ANOMALIES", "",
             "Generated from the anomaly nodes of `RESEARCH_GRAPH.json` by `implementations/research_controller.py render`. "
             "Do not edit by hand. Every number is quoted from the file named beside it; nothing here is a new "
             "measurement or a new claim. An anomaly stays here until the experiment in its last line has been run "
             "and recorded with `evaluate`.", "",
             "| ID | Anomaly | Status | Leading explanation tested? |", "|---|---|---|---|"]
        for n in an:
            a.append(f"| {n['id']} | {n.get('title', '')} | {n['status']} | {n.get('explanation_tested', 'no')} |")
        for n in an:
            a += ["", f"## {n['id']} — {n.get('title', '')}", "",
                  f"- **What was observed:** {n.get('observed', n['summary'])}",
                  f"- **Where:** {_ev(n)}",
                  f"- **Leading explanation:** {n.get('leading_explanation', '(none)')}",
                  f"- **Competing explanations:** {n.get('competing_explanations', '(none recorded)')}",
                  f"- **Experiment that would settle it:** {n.get('settling_experiment', '(none)')}",
                  f"- **Why it matters:** {n.get('why_it_matters', '-')}",
                  "- **Graph edges:** " + ("; ".join(f"{e['from']} {e['type']} {e['to']}" for e in _edges_of(g, n["id"])) or "(none)")]
        with open(ANOM_MD, "w", encoding="utf-8") as f:
            f.write("\n".join(a) + "\n")
    if os.path.exists(LINEAGE):
        _render_verified(load(LINEAGE))
    if not quiet:
        print(f"rendered {len(nodes)} nodes -> {HYP_MD}" + (f"; {len(an)} anomalies -> {ANOM_MD}" if an else ""))


def _render_verified(L):
    v = ["# VERIFIED DISCOVERIES", "",
         "Generated from `DISCOVERY_LINEAGE.json` by `implementations/research_controller.py render`. Do not edit by "
         "hand. This file re-classifies the rows D1-D17 of `DISCOVERIES.md` with the eight classes of "
         "RESEARCH_DIRECTIVE.md section XV and the audit status of MATHEMATICAL_RESULTS.md M20. It contains no new "
         "measurement and upgrades no claim: where `DISCOVERIES.md` and M20 disagree, M20 and `CURRENT_STATE.md` are "
         "followed and the disagreement is listed in `results/worker_c1_notes.md`.", "",
         "**Breakthrough level currently claimed: none** (CURRENT_STATE.md). No row is classified \"potentially "
         "original invention\" or \"demonstrated scalable breakthrough\". Every timing in the evidence is a cloud CPU "
         "container, not the target laptop, except the hardware constants M0.", "",
         "Usefulness and novelty are reported separately, as the directive requires.", "",
         "| # | Classification (directive XV) | Stage reached | Audit status (M20) | Useful? | Novel? |", "|---|---|---|---|---|---|"]
    for d in L["discoveries"]:
        v.append(f"| {d['id']} | {d['classification']} | {d['stage']} | {d['audit_status']} | {d['usefulness']} | {d['novelty']} |")
    for d in L["discoveries"]:
        v += ["", f"## {d['id']} — {d['title']}", "",
              f"- **Statement that stands:** {d['statement']}",
              f"- **Classification:** {d['classification']}. {d.get('classification_reason', '')}",
              f"- **Stage reached:** {d['stage']} ({STAGES[d['stage']]}). {d.get('stage_note', '')}",
              f"- **Audit status (M20):** {d['audit_status']}. {d.get('audit_detail', '')}",
              f"- **Usefulness:** {d['usefulness']}. {d.get('usefulness_detail', '')}",
              f"- **Novelty:** {d['novelty']}. {d.get('novelty_detail', '')}",
              f"- **Derived from:** {', '.join(d.get('derived_from', [])) or '-'}",
              f"- **Experiments:** {', '.join(d.get('experiments', [])) or '-'}",
              "- **Evidence files:** " + (", ".join("`" + f + "`" for f in d.get("evidence_files", [])) or "-"),
              "- **Commits:** " + ("; ".join(f"{c} ({', '.join(w)})" for c, w in _by_commit(d.get("commits", []))) or "-"),
              f"- **Graph nodes:** {', '.join(d.get('graph_nodes', [])) or '-'}"]
        if d.get("frozen"):
            v.append(f"- **Frozen implementation:** `{d['frozen']}` (README with environment and commands, MANIFEST with SHA-256)")
        if d.get("withdrawn"):
            v.append(f"- **Withdrawn or superseded parts:** {d['withdrawn']}")
    with open(VERIFIED_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(v) + "\n")


def _by_commit(commits):
    out = {}
    for c in commits:
        out.setdefault(c["commit"] + " " + c["date_utc"], []).append(c["what"])
    return list(out.items())


def tree(g, root=None):
    running = in_progress(g)
    out = []
    for b in g["nodes"]:
        if b["type"] not in ("bottleneck", "question") or (root and b["id"] != root):
            continue
        out.append(f"{b['id']} [{b['type']}] {b.get('title', '')}")
        for n in g["nodes"]:
            if b["id"] in (n.get("bottleneck") or []) and n["type"] in CANDIDATE_TYPES:
                out.append(f"   - {n['id']:<12} {n['status']:<20} {'RUNNING ' + ','.join(running[n['id']]) if n['id'] in running else ''} {n.get('title') or n.get('question') or ''}")
    return out


# ----------------------------------------------------------------------------------------------- operation graph

def run(op, g, ops, args=None, log=True, **kw):
    """Execute operation `op`, then the operations the operation graph lists under its "then" (each once per chain).
    Every execution is appended to OPERATION_GRAPH.json "runs" with what it read, wrote and returned."""
    args = args or {}
    par = params(ops)
    chain, done, results = [op], [], {}
    while chain:
        o = chain.pop(0)
        if o in done:
            continue
        spec = ops.get("operations", {}).get(o, {})
        if o == "validate":
            errs = validate(g)
            results[o] = {"errors": errs}
            if errs:
                raise SystemExit("graph is not valid:\n  " + "\n  ".join(errs))
        elif o == "propagate":
            r = propagate(g, par)
            results[o] = {"nodes_whose_current_values_changed": len(r["changed"]), "reopen_candidates": r["reopen_candidates"]}
        elif o == "select":
            r = select(g, budget=float(args.get("budget", par.get("default_budget_hours", 96))),
                       top=int(args.get("top", 25)), par=par, quiet=kw.get("quiet", False),
                       spill=str(args.get("spill", "0")) in ("1", "true", "yes"))
            results[o] = {"picks": [p["id"] for p in r["allocation"]["picks"]],
                          "top_with_graph": [x["id"] for x in r["rows"][:10]],
                          "top_without_graph": [x["id"] for x in sorted(r["rows"], key=lambda x: x["rank_base"])[:10]]}
        elif o == "render":
            render(g, quiet=kw.get("quiet", False))
            results[o] = {}
        elif o in ("generate", "expand", "evaluate", "combine", "reopen", "set", "edge"):
            results[o] = kw["do"]()
        else:
            raise SystemExit(f"unknown operation {o}")
        done.append(o)
        if log:
            ops.setdefault("runs", []).append({"at": now(), "operation": o, "triggered_by": op if o != op else "user",
                                               "arguments": {k: v for k, v in args.items()} if o == op else {},
                                               "reads": spec.get("reads", []), "writes": spec.get("writes", []),
                                               "result": results[o]})
        chain += [t for t in spec.get("then", []) if t not in done]
    ops["runs"] = ops.get("runs", [])[-200:]
    return results


def _kv(argv):
    d = {}
    for a in argv:
        k, v = a.split("=", 1)
        d[k] = v
    for k in ("p", "impact", "cost_hours", "info_gain"):
        if k in d:
            d[k] = float(d[k])
    for k in ("stage",):
        if k in d:
            d[k] = int(d[k])
    for k in ("bottleneck", "predictions"):
        if k in d:
            d[k] = [x for x in d[k].split("|") if x]
    return d


def main(argv):
    cmd = argv[0] if argv else "render"
    g, ops = load(), load_ops()
    if cmd == "tree":
        print("\n".join(tree(g, argv[1] if len(argv) > 1 else None)))
        return
    if cmd in ("validate", "propagate", "select", "render"):
        run(cmd, g, ops, _kv(argv[1:]))
    elif cmd == "generate":
        kw = _kv(argv[2:])
        run(cmd, g, ops, dict(kw, id=argv[1]), do=lambda: {"node": generate(g, argv[1], kw.pop("type", "hypothesis"), kw.pop("path", "none"), kw.pop("title", ""), kw.pop("summary", ""), **kw)["id"]})
    elif cmd == "expand":
        kw = _kv(argv[3:])
        run(cmd, g, ops, dict(kw, parent=argv[1], id=argv[2]), do=lambda: {"node": expand(g, argv[1], argv[2], kw.pop("title", ""), kw.pop("summary", ""), **kw)["id"]})
    elif cmd == "combine":
        kw = _kv(argv[4:])
        run(cmd, g, ops, dict(kw, a=argv[1], b=argv[2], id=argv[3]), do=lambda: {"node": combine(g, argv[1], argv[2], argv[3], kw.pop("interaction", ""), **kw)["id"]})
    elif cmd == "evaluate":
        kw = _kv(argv[2:])
        kw["decisive"] = str(kw.get("decisive", "0")) in ("1", "true", "yes")
        run(cmd, g, ops, dict(kw, id=argv[1]), do=lambda: {"node": argv[1], "status": evaluate(g, argv[1], kw.pop("outcome"), kw.pop("file"), **kw)["status"]})
    elif cmd == "reopen":
        kw = _kv(argv[2:])
        run(cmd, g, ops, dict(kw, id=argv[1]), do=lambda: {"node": reopen(g, argv[1], kw.get("reason", ""), kw.get("p"))["id"]})
    elif cmd == "set":
        node = node_map(g)[argv[1]]
        kv = argv[2:]

        def do():
            for k, v in zip(kv[::2], kv[1::2]):
                node[k] = int(v) if k == "stage" else v
            return {"node": argv[1], "fields": kv[::2]}
        run(cmd, g, ops, {"id": argv[1], "fields": kv[::2]}, do=do)
    elif cmd == "edge":
        run(cmd, g, ops, {"from": argv[1], "to": argv[2], "type": argv[3]}, do=lambda: add_edge(g, argv[1], argv[2], argv[3]))
    else:
        raise SystemExit(__doc__)
    save(g)
    save(ops, OPGRAPH)


if __name__ == "__main__":
    main(sys.argv[1:])
