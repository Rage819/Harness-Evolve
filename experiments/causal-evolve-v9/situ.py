"""[v8.3 FINAL4 2026-12-11: an edit carrying "causal" (the explicit relation of its class node, attached by
loop.py) is rendered by causal_rel.render_plugin instead of the q_g sentence.]
[v8 2026-12-11] Plugin rules of a situational rule (mainline/method.md §3.4.1 / §3.5). Deterministic, no LLM.

A situational-rule edit {eid, kind "situ", target class id, text q_g, wtypes "*" | [w, ...], except_wtypes [...],
phi [{"pred", "wtype", "stats", "success"}]} becomes plugin rules that all share rid = eid (one class fires once per
run, the plugin's fired set holds rids):
  phi empty  -> pred "@always" (middleware ALWAYS): fire at the first write of a matching write type; '*' = one rule
                with except_wtypes, a list = one rule per write type;
  phi given  -> one rule per member predicate (pred, wtype) exactly as a v7 check rule (instantiated hint + training
                stats); '*' member rules carry the edit's except_wtypes.
The class's check sentence q_g goes into every rule's "extra" (the plugin's note shows it after the line).
"""
from __future__ import annotations

ALWAYS = "@always"


def plugin_rules(e: dict, clean) -> list:
    if e.get("causal") and (e["causal"].get("relation") or {}).get("situation"):
        # [v8.3 FINAL4] the class's stored causal relation (causal_rel.render_plugin: situation -> wrong action ->
        # consequence (evidence); correct action (evidence); randomised result once tested), <= 700 characters
        import causal_rel as CR
        q = clean(CR.render_plugin(e["causal"]))[:CR.PLUGIN_MAX]
    else:
        q = clean(e.get("text") or "")[:300]
    exc = sorted({str(x) for x in e.get("except_wtypes") or []})
    out = []
    phi = e.get("phi") or []
    ws0 = e.get("wtypes")
    if phi:
        for f0 in phi:
            # a member relation of general form ('*') in a mid class fires only at the class's write types W_g
            fs = [{**f0, "wtype": w} for w in sorted(set(ws0))] if f0["wtype"] == "*" and isinstance(ws0, list) \
                else [f0]
            for f in fs:
                st = {k: v for k, v in (f.get("stats") or {}).items() if k in ("fail_true", "fail_false")}
                succ = clean(f.get("success") or "") if not str(f["pred"]).startswith("lacks:") else ""
                r = {"rid": e["eid"], "pred": f["pred"], "wtype": f["wtype"], "stats": st,
                     "extra": (succ[:200] + " " + q).strip()}
                if f["wtype"] == "*" and exc:
                    r["except_wtypes"] = exc
                out.append(r)
        return out
    ws = e.get("wtypes")
    if ws == "*":
        r = {"rid": e["eid"], "pred": ALWAYS, "wtype": "*", "stats": {}, "extra": q}
        if exc:
            r["except_wtypes"] = exc
        return [r]
    return [{"rid": e["eid"], "pred": ALWAYS, "wtype": w, "stats": {}, "extra": q} for w in sorted(set(ws or []))]
