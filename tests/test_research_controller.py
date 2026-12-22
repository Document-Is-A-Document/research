"""Tests for implementations/research_controller.py: propagate and select on small synthetic graphs, the mutating
operations, the operation-graph chain, and the migrated research graph itself.
Plain python3 + pytest (no torch / numba):  python3 -m pytest tests/test_research_controller.py -q
"""
import copy
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import research_controller as rc  # noqa: E402


def node(i, type_="hypothesis", status="proposed", path="C", p=None, impact=4.0, cost=10.0, info=0.5, **kw):
    n = {"id": i, "type": type_, "path": path, "title": i, "summary": i, "assumptions": "", "predictions": [],
         "evidence": [], "status": status, "classification": "speculative insight", "stage": 0}
    if p is not None:
        n["selection"] = {"p": p, "impact": impact, "cost_hours": cost, "info_gain": info}
    n.update(kw)
    return n


def graph(nodes, edges):
    return {"meta": {}, "nodes": nodes, "edges": [{"from": a, "to": b, "type": t} for a, b, t in edges]}


def sel(g, i):
    return rc.node_map(g)[i]["selection"]


PAR = rc.params()


# ------------------------------------------------------------------------------------------ propagate

def test_refuted_dependency_lowers_probability_and_open_one_does_not():
    g = graph([node("X", p=0.5), node("Y", p=0.5)], [("X", "Y", "depends_on")])
    rc.propagate(g, PAR)
    assert sel(g, "X")["p_current"] == 0.5                       # Y is open: no evidence to push
    rc.node_map(g)["Y"]["status"] = "refuted"
    rc.propagate(g, PAR)
    assert sel(g, "X")["p_current"] == pytest.approx(0.5 * 0.25)
    assert any("depends_on" in t and "refuted" in t for t in sel(g, "X")["graph_terms"])
    rc.node_map(g)["Y"]["status"] = "supported"
    rc.propagate(g, PAR)
    assert sel(g, "X")["p_current"] == pytest.approx(0.5 * 1.1)


def test_direction_of_depends_on():
    """Y does not depend on X: refuting X must not touch Y."""
    g = graph([node("X", status="refuted", p=0.5), node("Y", p=0.5)], [("X", "Y", "depends_on")])
    rc.propagate(g, PAR)
    assert sel(g, "Y")["p_current"] == 0.5


def test_refutation_propagates_transitively_with_decay():
    g = graph([node("Z", p=0.4), node("X", p=0.5), node("Y", status="refuted")],
              [("Z", "X", "depends_on"), ("X", "Y", "depends_on")])
    rc.propagate(g, PAR)
    assert sel(g, "X")["p_current"] == pytest.approx(0.125)
    assert sel(g, "Z")["p_current"] == pytest.approx(0.4 * 0.25 ** 0.5, abs=1e-4)   # half the log-move of X
    assert 0.125 / 0.5 < sel(g, "Z")["p_current"] / 0.4 < 1


def test_verified_node_raises_what_can_combine_with_it():
    g = graph([node("A", p=0.3, impact=4.0), node("B", type_="algorithm", status="verified")],
              [("A", "B", "can_combine_with")])
    rc.propagate(g, PAR)
    assert sel(g, "A")["impact_current"] == pytest.approx(4.0 * 1.25)
    assert sel(g, "A")["p_current"] == 0.3                        # combination changes value, not probability
    g2 = graph([node("A", p=0.3, impact=4.0), node("B", type_="algorithm", status="verified")],
               [("B", "A", "can_combine_with")])                  # symmetric edge
    rc.propagate(g2, PAR)
    assert sel(g2, "A")["impact_current"] == pytest.approx(5.0)


def test_support_and_contradiction_from_results():
    g = graph([node("H", p=0.4), node("R1", type_="result", status="stands"),
               node("R2", type_="negative_result", status="stands"), node("R3", type_="result", status="withdrawn")],
              [("R1", "H", "supports"), ("R2", "H", "contradicts"), ("R3", "H", "supports")])
    rc.propagate(g, PAR)
    assert sel(g, "H")["p_current"] == pytest.approx(0.4 * 1.15 * 0.6)    # the withdrawn result pushes nothing


def test_correlated_evidence_saturates():
    g = graph([node("H", p=0.2)] + [node(f"R{k}", type_="result", status="stands") for k in range(4)],
              [(f"R{k}", "H", "supports") for k in range(4)])
    rc.propagate(g, PAR)
    assert sel(g, "H")["p_current"] == pytest.approx(0.2 * (1.15 ** 4) ** 0.5, abs=1e-4)   # 4 results count as 2
    par = dict(PAR, evidence_saturation=False)
    rc.propagate(g, par)
    assert sel(g, "H")["p_current"] == pytest.approx(0.2 * 1.15 ** 4, abs=1e-4)


def test_claim_with_pending_verification_informs_at_half_strength():
    g = graph([node("H", p=0.4), node("R", type_="result", status="stands"),
               node("V", type_="implementation", status="running")],
              [("R", "H", "supports"), ("R", "V", "requires_verification")])
    rc.propagate(g, PAR)
    assert sel(g, "H")["p_current"] == pytest.approx(0.4 * 1.075)
    rc.node_map(g)["V"]["status"] = "done"
    rc.propagate(g, PAR)
    assert sel(g, "H")["p_current"] == pytest.approx(0.4 * 1.15)


def test_generalisation_edges_both_ways():
    g = graph([node("G", p=0.5), node("S", status="refuted")], [("G", "S", "generalises")])
    rc.propagate(g, PAR)
    assert sel(g, "G")["p_current"] == pytest.approx(0.5 * 0.6)    # a refuted special case hurts the general claim
    g = graph([node("S", p=0.5), node("G", status="refuted")], [("S", "G", "specialises")])
    rc.propagate(g, PAR)
    assert sel(g, "S")["p_current"] == pytest.approx(0.5 * 0.8)    # a refuted general claim hurts less


def test_propagate_is_idempotent_and_bounded_on_cycles():
    g = graph([node("X", p=0.5), node("Y", p=0.5), node("Z", status="refuted")],
              [("X", "Y", "depends_on"), ("Y", "X", "depends_on"), ("X", "Z", "depends_on")])
    rc.propagate(g, PAR)
    first = copy.deepcopy(g)
    for _ in range(3):
        rc.propagate(g, PAR)
    assert g["nodes"] == first["nodes"]
    lo = PAR["p_clip"][0]
    assert lo <= sel(g, "X")["p_current"] < 0.5 and lo <= sel(g, "Y")["p_current"] < 0.5
    assert sel(g, "X")["p"] == 0.5                                  # priors are never overwritten


def test_reopen_candidate_when_an_assumption_is_invalidated():
    g = graph([node("NEW", status="supported"), node("OLD", status="refuted")],
              [("NEW", "OLD", "invalidates_assumption_of")])
    out = rc.propagate(g, PAR)
    assert [r["node"] for r in out["reopen_candidates"]] == ["OLD"]
    rc.node_map(g)["NEW"]["status"] = "proposed"
    assert rc.propagate(g, PAR)["reopen_candidates"] == []


def test_open_node_that_would_remove_a_standing_limit_gains_impact():
    g = graph([node("N", p=0.3, impact=5.0), node("L", type_="negative_result", status="stands")],
              [("N", "L", "invalidates_assumption_of")])
    rc.propagate(g, PAR)
    assert sel(g, "N")["impact_current"] == pytest.approx(5.0 * 1.2)


# ------------------------------------------------------------------------------------------ select

def test_graph_terms_change_the_ranking():
    """Two candidates with the same base score: the one that depends on a refuted node falls, the one that can
    combine with a verified mechanism rises. Without graph terms they tie."""
    g = graph([node("A", p=0.4), node("B", p=0.4), node("DEAD", status="refuted"),
               node("WORKS", type_="algorithm", status="verified")],
              [("A", "DEAD", "depends_on"), ("B", "WORKS", "can_combine_with")])
    rows = {r["id"]: r for r in rc.score(g, PAR)}
    assert rows["A"]["base"] == pytest.approx(rows["B"]["base"])
    assert rows["B"]["rank_graph"] == 1 and rows["A"]["rank_graph"] == 2
    assert rows["A"]["graph"] == pytest.approx(rows["A"]["base"] * 0.25)
    assert rows["B"]["graph"] == pytest.approx(rows["B"]["base"] * 1.25)
    out = rc.select(g, budget=100, par=PAR, write=False, quiet=True)
    text = "\n".join(out["text"])
    assert "RANKING WITHOUT GRAPH TERMS" in text and "RANKING WITH GRAPH TERMS" in text


def test_base_score_is_expected_value_over_cost():
    g = graph([node("A", p=0.5, impact=4.0, cost=10.0, info=0.5)], [])
    r = rc.score(g, PAR)[0]
    assert r["base"] == pytest.approx(100 * 0.5 * 4.0 * 0.5 / 10.0)


def test_exploration_bonus_prefers_the_path_with_fewer_tests():
    ev = [{"file": "x", "kind": "result"}]
    g = graph([node("A", p=0.4, path="C"), node("B", p=0.4, path="D")]
              + [node(f"T{k}", path="C", status="supported", evidence=ev) for k in range(6)], [])
    rows = {r["id"]: r for r in rc.score(g, PAR)}
    assert rows["A"]["base"] == pytest.approx(rows["B"]["base"]) and rows["A"]["graph"] == pytest.approx(rows["B"]["graph"])
    assert rows["B"]["bonus"] > rows["A"]["bonus"] > 0
    assert rows["B"]["rank_graph"] == 1
    # an idea merely stated in a document is not a test
    g2 = graph([node("A", p=0.4, path="C")] + [node("S", path="C", evidence=[{"file": "x", "kind": "source"}])], [])
    assert rc._tests_by_group(g2)[0] == {}


def test_bottleneck_with_few_tests_gets_a_larger_bonus():
    ev = [{"file": "x", "kind": "result"}]
    g = graph([node("A", p=0.4, bottleneck=["B1"]), node("B", p=0.4, bottleneck=["B2"]),
               node("B1", type_="bottleneck", status="open"), node("B2", type_="bottleneck", status="open")]
              + [node(f"T{k}", status="supported", evidence=ev, bottleneck=["B1"]) for k in range(5)], [])
    rows = {r["id"]: r for r in rc.score(g, PAR)}
    assert rows["B"]["bonus"] > rows["A"]["bonus"]


def test_dependents_and_waiting_claims_add_information():
    g = graph([node("A", p=0.4, info=0.5), node("B", p=0.4, info=0.5), node("C1", p=0.2), node("C2", p=0.2)],
              [("C1", "A", "depends_on"), ("C2", "A", "depends_on")])
    rows = {r["id"]: r for r in rc.score(g, PAR)}
    assert rows["A"]["info_current"] == pytest.approx(0.5 * 1.2) and rows["B"]["info_current"] == 0.5
    g = graph([node("V", type_="implementation", status="planned", p=0.5, info=0.5),
               node("R", type_="result", status="stands")], [("R", "V", "requires_verification")])
    assert rc.score(g, PAR)[0]["info_current"] == pytest.approx(0.5 * 1.2)


def test_allocation_targets_running_work_and_eligibility():
    nodes = [node("U1", p=0.9, cost=10, allocation="unconventional"),            # best score, class already over target
             node("R1", p=0.3, cost=10, allocation="replication_falsification"),
             node("P1", p=0.2, cost=10, allocation="prior_art_cross_discipline"),
             node("BUSY", p=0.9, cost=10, allocation="replication_falsification"),  # already being tested
             node("LAP", p=0.9, cost=10, allocation="implementation_evaluation", resource="laptop"),
             node("RUN-U", type_="implementation", status="running", cost_hours=100, allocation="unconventional"),
             node("RUN-B", type_="implementation", status="running", cost_hours=5, allocation="replication_falsification")]
    g = graph(nodes, [("RUN-B", "BUSY", "derived_from")])
    out = rc.select(g, budget=30, par=PAR, write=False, quiet=True)
    picks = [p["id"] for p in out["allocation"]["picks"]]
    assert picks == ["R1", "P1"]                       # U1 ranks first but its class holds 100 of 135 h (target 30%)
    assert out["allocation"]["unspent"] == 10
    assert out["allocation"]["committed"]["unconventional"] == 100
    assert out["rows"][0]["id"] in ("U1", "BUSY", "LAP")
    spill = rc.select(g, budget=30, par=PAR, write=False, quiet=True, spill=True)
    assert [p["id"] for p in spill["allocation"]["picks"]] == ["R1", "P1", "U1"]
    assert spill["allocation"]["picks"][-1]["within_target"] is False


def test_only_open_nodes_are_candidates():
    g = graph([node("A", p=0.4), node("B", status="refuted", p=0.4), node("C", status="supported", p=0.4),
               node("D", status="partially_supported", p=0.4), node("I", type_="implementation", status="running", p=0.4),
               node("J", type_="implementation", status="planned", p=0.4)], [])
    assert sorted(r["id"] for r in rc.score(g, PAR)) == ["A", "D", "J"]


# ------------------------------------------------------------------------------------------ operations

def test_evaluate_needs_an_existing_evidence_file_and_updates_status(tmp_path):
    g = graph([node("H", p=0.4)], [])
    with pytest.raises(ValueError):
        rc.evaluate(g, "H", "supports", "results/does_not_exist.json", root=str(tmp_path))
    (tmp_path / "r.json").write_text("{}")
    rc.evaluate(g, "H", "supports", "r.json", note="first run", root=str(tmp_path))
    h = rc.node_map(g)["H"]
    assert h["status"] == "partially_supported" and h["evidence"][0]["file"] == "r.json"
    rc.evaluate(g, "H", "contradicts", "r.json", decisive=True, stage=3, classification="experimental observation",
                root=str(tmp_path))
    assert h["status"] == "refuted" and h["stage"] == 3 and h["classification"] == "experimental observation"
    with pytest.raises(ValueError):
        rc.evaluate(g, "H", "supports", "r.json", classification="breakthrough", root=str(tmp_path))


def test_reopen_combine_expand_generate():
    g = graph([node("A", p=0.4, impact=5.0, cost=10), node("B", p=0.2, impact=3.0, cost=20, path="D"),
               node("OLD", status="refuted"), node("BN", type_="bottleneck", status="open")], [])
    with pytest.raises(ValueError):
        rc.reopen(g, "A", "already open")
    rc.reopen(g, "OLD", "new evidence", p=0.2)
    assert rc.node_map(g)["OLD"]["status"] == "reopened" and rc.is_candidate(rc.node_map(g)["OLD"])
    with pytest.raises(ValueError):
        rc.combine(g, "A", "B", "AB", interaction="")
    c = rc.combine(g, "A", "B", "AB", interaction="B removes A's bottleneck", prediction="to be measured")
    assert c["type"] == "combined_invention" and c["components"] == ["A", "B"] and c["path"] == "none"
    assert c["selection"]["p"] == pytest.approx(0.8 * 0.2) and c["selection"]["cost_hours"] == 30
    kinds = {(e["from"], e["to"], e["type"]) for e in g["edges"]}
    assert {("AB", "A", "derived_from"), ("AB", "B", "derived_from"), ("A", "B", "can_combine_with")} <= kinds
    k = rc.expand(g, "BN", "K1", "child", "a candidate for the bottleneck", p=0.3, impact=4, cost_hours=5, info_gain=0.5)
    assert k["bottleneck"] == ["BN"] and ("K1", "BN", "derived_from") in {(e["from"], e["to"], e["type"]) for e in g["edges"]}
    k2 = rc.expand(g, "A", "A-1", "special case", "narrower", p=0.3, impact=4, cost_hours=5, info_gain=0.5)
    assert k2["path"] == "C" and ("A-1", "A", "specialises") in {(e["from"], e["to"], e["type"]) for e in g["edges"]}
    with pytest.raises(ValueError):
        rc.generate(g, "A")
    assert rc.validate(g) == []


def test_validate_reports_schema_errors():
    g = graph([node("A", p=0.4), node("A"), node("B", type_="idea"), node("C", p=1.5), node("D")],
              [("A", "NOPE", "depends_on"), ("A", "B", "likes")])
    g["nodes"][4]["evidence"] = [{"note": "no file"}]
    errs = "\n".join(rc.validate(g))
    for needle in ("duplicate id", "unknown type idea", "selection.p must be in (0,1)", "unknown node NOPE",
                   "unknown type", "needs a file reference", "needs selection"):
        assert needle in errs


def test_operation_graph_drives_the_chain(tmp_path, monkeypatch):
    """evaluate -> validate -> propagate -> select -> render is read from the operation graph, and every step is logged."""
    for name in ("NEXT_MD", "HYP_MD", "ANOM_MD", "VERIFIED_MD"):
        monkeypatch.setattr(rc, name, str(tmp_path / (name + ".md")))
    monkeypatch.setattr(rc, "LINEAGE", str(tmp_path / "none.json"))
    (tmp_path / "r.json").write_text("{}")
    g = graph([node("X", p=0.5), node("Y", p=0.5)], [("X", "Y", "depends_on")])
    ops = {"operations": {"evaluate": {"then": ["validate", "propagate"], "reads": ["g"], "writes": ["g"]},
                          "validate": {"then": []}, "propagate": {"then": ["select"]},
                          "select": {"then": ["render"]}, "render": {"then": []}}, "parameters": {}, "runs": []}
    rc.run("evaluate", g, ops, {"id": "Y"}, quiet=True,
           do=lambda: rc.evaluate(g, "Y", "contradicts", "r.json", decisive=True, root=str(tmp_path))["status"])
    assert [r["operation"] for r in ops["runs"]] == ["evaluate", "validate", "propagate", "select", "render"]
    assert ops["runs"][0]["triggered_by"] == "user" and ops["runs"][2]["triggered_by"] == "evaluate"
    assert sel(g, "X")["p_current"] == pytest.approx(0.125)        # the refutation reached the dependent node
    assert os.path.exists(rc.NEXT_MD) and "X" in open(rc.NEXT_MD).read()
    ops2 = {"operations": {"evaluate": {"then": []}}, "parameters": {}, "runs": []}   # a different graph, a different chain
    rc.run("evaluate", g, ops2, {"id": "X"}, quiet=True,
           do=lambda: rc.evaluate(g, "X", "supports", "r.json", root=str(tmp_path))["status"])
    assert [r["operation"] for r in ops2["runs"]] == ["evaluate"]


def test_parameters_in_the_operation_graph_override_defaults():
    par = rc.params({"parameters": {"exploration_c": 0.0, "allocation_targets": {"unconventional": 0.5}}})
    assert par["exploration_c"] == 0.0 and par["allocation_targets"]["unconventional"] == 0.5
    assert par["allocation_targets"]["infrastructure"] == 0.05
    g = graph([node("A", p=0.4)], [])
    assert rc.score(g, par)[0]["bonus"] == 0.0


# ------------------------------------------------------------------------------------------ the real graph

@pytest.fixture(scope="module")
def real():
    return rc.load()


def test_migrated_graph_is_valid_and_typed(real):
    assert rc.validate(real) == []
    types = {n["type"] for n in real["nodes"]}
    assert types == set(rc.NODE_TYPES)                     # every node type of the directive is in use
    assert {e["type"] for e in real["edges"]} == set(rc.EDGE_TYPES)
    for n in real["nodes"]:
        for e in n["evidence"]:
            assert os.path.exists(os.path.join(ROOT, e["file"])), (n["id"], e["file"])


def test_every_v1_node_keeps_its_content(real):
    v1 = json.load(open(os.path.join(ROOT, "research", "archive", "RESEARCH_GRAPH_v1.json"), encoding="utf-8"))
    cur = rc.node_map(real)
    assert len(v1["nodes"]) == 40
    for old in v1["nodes"]:
        new = cur[old["id"]]
        for k, v in old.items():
            if k == "status":
                continue                                   # statuses may move through evaluate / reopen
            assert new[k] == v, (old["id"], k)
    old_edges = {(e["from"], e["to"], rc.LEGACY_EDGE.get(e["type"], e["type"])) for e in v1["edges"]}
    assert old_edges <= {(e["from"], e["to"], e["type"]) for e in real["edges"]}


def test_required_nodes_are_present(real):
    cur = rc.node_map(real)
    for i in ["BN1", "BN2", "BN3"] + [f"N{k}" for k in range(1, 10)] + [f"AN{k}" for k in range(1, 7)]:
        assert i in cur, i
    assert all(cur[b]["type"] == "bottleneck" for b in ("BN1", "BN2", "BN3"))
    workers = {n.get("worker") for n in real["nodes"] if n["type"] == "implementation"}
    assert {"p0", "p5", "q1", "n1", "n7", "a1"} <= workers
    assert cur["R-M18I"]["status"] == "withdrawn" and cur["R-M16-SPEED"]["status"] == "withdrawn"
    assert cur["R-M17-SPEED"]["status"] == "superseded"
    assert not [n["id"] for n in real["nodes"] if n["classification"] in ("potentially original invention",
                                                                           "demonstrated scalable breakthrough")]


def test_graph_relationships_move_the_real_ranking(real):
    g = copy.deepcopy(real)
    rows = rc.score(g, rc.params(rc.load_ops()))
    assert len(rows) > 30
    assert sum(1 for r in rows if r["rank_base"] != r["rank_graph"]) >= 5
    by = {r["id"]: r for r in rows}
    assert by["H2"]["p_current"] < by["H2"]["p"]           # H2 depends on the refuted H6
    assert by["N2"]["impact_current"] > by["N2"]["impact"]  # N2 would remove the limit of M18(c)


def test_frozen_discoveries_are_intact():
    """discoveries/<name>/ holds byte-identical frozen copies: every file must still match its manifest."""
    import freeze_discovery as fd
    assert os.path.isdir(fd.DISC)
    assert fd.verify() == []
    for name in ("two_level_shortlist_head", "lossless_suffix_speculation", "exact_fast_engine"):
        man = json.load(open(os.path.join(fd.DISC, name, "MANIFEST.json"), encoding="utf-8"))
        assert man["files"] and os.path.exists(os.path.join(fd.DISC, name, "README.md"))


def test_registry_and_lineage_refer_to_existing_things(real):
    ids = {n["id"] for n in real["nodes"]}
    reg = json.load(open(os.path.join(ROOT, "research", "EXPERIMENT_REGISTRY.json"), encoding="utf-8"))
    seen = {e["id"] for e in reg["experiments"]}
    assert {f"EXP-0{k}" for k in range(1, 8)} <= seen and {f"w{k}" for k in range(1, 10)} <= seen
    assert {f"p{k}" for k in range(0, 11)} | {"q1", "q2", "q5", "q6", "q9", "n1", "n2", "n3", "n4", "n6", "n7", "r1", "r2", "a1", "c1"} <= seen
    for e in reg["experiments"]:
        assert e["status"] in reg["meta"]["status_values"]
        assert set(e["nodes"]) <= ids, e["id"]
        for f in e.get("scripts", []) + e.get("result_files", []):
            assert os.path.exists(os.path.join(ROOT, f)), (e["id"], f)
        if e["status"] == "running" and e.get("round", 1) >= 2:
            assert e["outcome"] is None        # nothing is reported from a branch the parent has not checked
    lin = json.load(open(os.path.join(ROOT, "research", "DISCOVERY_LINEAGE.json"), encoding="utf-8"))
    assert [d["id"] for d in lin["discoveries"]] == [f"D{k}" for k in range(1, 18)]
    for d in lin["discoveries"]:
        assert set(d["graph_nodes"]) <= ids and d["commits"], d["id"]
        assert d["classification"].split(" (")[0] in rc.CLASSES + ["none"]
        assert d["classification"] not in ("potentially original invention", "demonstrated scalable breakthrough")
        for f in d["evidence_files"]:
            assert os.path.exists(os.path.join(ROOT, f)), (d["id"], f)
