"""v9 automatic rule generation. Freeze the trigger at proposal time.
Avoid near-duplicate proposals within one generation. Group outcomes live in interventions.py.
"""
import semantic as S

PARAMS = {"max_active": 6, "max_jaccard": 0.8}


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def frozen_scope(info: dict, an: dict, runtime: list, rel_stats) -> dict:
    sc = info["scope"]
    phi = []
    for rid in sc.get("phi_rids") or []:
        p, w, c = rid.split("|")
        if p in runtime and rid in (an.get("relations") or {}):
            phi.append([p, w, c])
    if info["layer"] == "upper":
        trig, exc = "*", sorted(S.SPECIAL - set(sc["W"]))
    else:
        trig, exc = list(sc["W"]), []
    return {"layer": info["layer"], "name": info["name"], "definition": info["definition"], "T": sc["T"],
            "W": sc["W"], "W_out": sc["W_out"], "tcount": sc["tcount"], "phi": phi, "W_trig": trig, "except": exc,
            "parent": info.get("parent"),
            "phi_stats": {f"{p}|{w}|{c}": rel_stats(f"{p}|{w}|{c}") for p, w, c in phi}}


def candidates(lay, state):
    # A prior proposer unit targeting g does not preclude trying its automatic rule.
    tried = {e["target"] for e in state["edits"] if e.get("auto")}
    order = [(-len(v["scope"]["T"]), v["layer"] != "upper", g)
             for g, v in lay.items() if v["layer"] in ("upper", "mid") and g not in tried]
    return [g for _, _, g in sorted(order)]


def schedule(state: dict, lay: dict, an: dict, runtime: list, rnd: int, qfun, rel_stats,
             params: dict = PARAMS) -> list:
    """At most max_active new automatic rules per round."""
    rels = state.setdefault("relations", {})
    testing = []
    new = []
    for g in candidates(lay, state):
        if len(testing) >= params["max_active"]:
            break
        info = lay[g]
        retest = g in rels
        sc = rels[g]["scope"] if retest else frozen_scope(info, an, runtime, rel_stats)
        clash = False
        for h in testing:
            hs = rels[h].get("scope") or {}
            if h == info.get("parent") or g == lay.get(h, {}).get("parent") or str(h).startswith(g + "/") \
                    or (hs.get("W_trig") == sc["W_trig"]
                                           and jaccard(hs.get("T") or [], sc["T"]) > params["max_jaccard"]):
                clash = True
                break
        if clash:
            continue
        q = qfun(g, info)
        if not q:
            continue
        sc["q"] = q
        e = {"eid": f"SR{len(state['edits']) + 1:03d}", "round": rnd, "kind": "situ", "target": g, "tool": None,
             "text": q, "why": f"situational rule of causal class {g} ({info['layer']})", "auto": True,
             "vehicle": "situational_rule", "status": "active", "rounds": [], "wtypes": sc["W_trig"],
             "except_wtypes": list(sc["except"]),
             "phi": [{"pred": p, "wtype": w, "stats": {k: v for k, v in (sc["phi_stats"].get(f"{p}|{w}|{c}") or {}).items()
                                                      if k in ("fail_true", "fail_false")},
                      "success": (sc["phi_stats"].get(f"{p}|{w}|{c}") or {}).get("success") or ""}
                     for p, w, c in sc["phi"]]}
        state["edits"].append(e)
        if retest:
            rels[g]["status"] = "observed"
            rels[g].setdefault("edits", []).append(e["eid"])
        else:
            rels[g] = {"rid": g, "status": "testing", "rounds": [], "history": [], "edits": [e["eid"]], "scope": sc,
                       "layer": info["layer"]}
        testing.append(g)
        new.append(e)
    return new


