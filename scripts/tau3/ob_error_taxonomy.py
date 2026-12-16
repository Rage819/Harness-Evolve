"""Stage-1 error taxonomy of the open_bank key action (docs/ob_error_taxonomy_prereg.md, frozen 15:28). CPU, $0.
A0 arm of DQ2-2 on S_ob. Rule-based parts only; manual parts are recorded in the prereg doc.
    .venv/bin/python scripts/tau3/ob_error_taxonomy.py -> experiments/tau3-DQ/ob_error_taxonomy.json
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import dq22_pdiag as P, annotate_failures as AF, exposure_mediation as EM

OB = "open_bank_account_4821"
TASKS = P.RM.TASKS


def ob_gold_args(task):
    return [EM.inner(g["name"], g.get("arguments"))[1] for g in TASKS[task]["evaluation_criteria"]["actions"]
            if g["name"] == "call_discoverable_agent_tool" and (g.get("arguments") or {}).get("agent_tool_name") == OB]


PRODUCTS = sorted({a.get("account_class") for t in TASKS for a in ob_gold_args(t) if a.get("account_class")}, key=len)


def ob_calls_idx(msgs):
    out = []
    for i, x in enumerate(msgs):
        if x.get("role") != "assistant":
            continue
        for c in AF._calls(x):
            a = c.get("arguments") or {}
            if c["name"] == "call_discoverable_agent_tool" and isinstance(a, dict) and a.get("agent_tool_name") == OB:
                out.append((i, EM.inner(c["name"], a)[1]))
    return out


def same(a, g):
    return all(str(a.get(k, "")).strip() == str(g.get(k, "")).strip() for k in g)


def occurs(name, text):
    """full-name occurrence (case-sensitive) not contained in a longer product name."""
    if not name or not text:
        return False
    longer = [p for p in PRODUCTS if p != name and name in p]
    cover = [(m.start(), m.end()) for p in longer for m in re.finditer(re.escape(p), text)]
    for m in re.finditer(re.escape(name), text):
        if not any(j <= m.start() and k >= m.end() for j, k in cover):
            return True
    return False


def text_of(x):
    c = x.get("content")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) if c else ""


def analyse(state):
    x = P.ST[state]; YA, srcA = analyse.cache
    sm = P.sim_from_results(srcA[state], state); msgs = sm["messages"]; cut = int(x["cut"])
    gold = ob_gold_args(x["task"])
    calls = ob_calls_idx(msgs)
    pre = [a for i, a in calls if i < cut]; post = [(i, a) for i, a in calls if i >= cut]
    remaining = [g for g in gold if not any(same(a, g) for a in pre)]
    if not post:
        return dict(state=state, task=x["task"], ok_state=x["ok"], key=None, errors=["wrong_tool_or_none"])
    ki, key = post[0]
    right = any(same(key, g) for g in remaining) or any(same(key, g) for g in gold)
    pool = remaining or gold
    tgt = sorted(pool, key=lambda g: (g.get("account_type") != key.get("account_type"), -sum(str(key.get(k)) == str(g.get(k)) for k in g)))[0]
    errs = [] if right else [k for k in ("account_class", "account_type", "user_id") if str(key.get(k, "")).strip() != str(tgt.get(k, "")).strip()]
    n_post_ok = sum(any(same(a, g) for a in [b for _, b in post]) for g in remaining)
    extra = max(0, len(post) - len(remaining)); missing = len(remaining) - n_post_ok
    before = msgs[:ki]
    tool_txt = "\n".join(text_of(m) for m in before if m.get("role") == "tool")
    asst_txt = "\n".join(text_of(m) for m in before if m.get("role") == "assistant")
    g = tgt.get("account_class")
    appear, mention = occurs(g, tool_txt), occurs(g, asst_txt)
    wrong_in_ctx = occurs(key.get("account_class"), tool_txt)
    pol = None
    if "account_class" in errs:
        pol = "not_present" if not appear else ("present_not_mentioned" if not mention else "mentioned_still_wrong")
    return dict(state=state, task=x["task"], ok_state=x["ok"], y_A0=YA[state], right=right, key=key, target=tgt, errors=errs,
                extra=extra, missing=missing, n_post_calls=len(post), n_remaining=len(remaining), class_policy=pol,
                gold_class_in_tool=appear, gold_class_in_asst=mention, wrong_class_in_tool=wrong_in_ctx,
                n_kb_search_before=sum(1 for m in before if m.get("role") == "assistant" for c in AF._calls(m) if c["name"] == "KB_search"))


def main():
    analyse.cache = P.ff(["dq22-A0", "dq22b-A0"])
    rows = [analyse(s) for s in sorted(P.ST)]
    F_wrong = [r for r in rows if not r["ok_state"] and not r.get("right")]
    out = {"products": PRODUCTS, "n_states": len(rows), "n_F": sum(not r["ok_state"] for r in rows), "n_F_wrong": len(F_wrong)}
    def summ(rs):
        return {"n": len(rs), "field_errors": dict(Counter(e for r in rs for e in r["errors"])),
                "class_policy": dict(Counter(r["class_policy"] for r in rs if r["class_policy"])),
                "extra_accounts_states": sum(r.get("extra", 0) > 0 for r in rs), "missing_accounts_states": sum(r.get("missing", 0) > 0 for r in rs),
                "wrong_class_in_tool": sum(bool(r.get("wrong_class_in_tool")) for r in rs if "account_class" in r["errors"]),
                "kb_search_before_median": sorted(r.get("n_kb_search_before", 0) for r in rs)[len(rs) // 2] if rs else None}
    out["F_wrong"] = summ(F_wrong)
    out["all_82_wrong"] = summ([r for r in rows if not r.get("right")])
    out["all_82_right_rate"] = round(sum(bool(r.get("right")) for r in rows) / len(rows), 3)
    out["all_82_extra_missing"] = {"extra": sum(r.get("extra", 0) > 0 for r in rows), "missing": sum(r.get("missing", 0) > 0 for r in rows)}
    pat = defaultdict(list)
    for r in F_wrong:
        k = " | ".join(f"{f}: {r['key'].get(f)} -> {r['target'].get(f)}" for f in r["errors"])
        pat[k].append(r["task"])
    out["patterns"] = sorted(({"pattern": k, "n_states": len(v), "tasks": sorted(set(v))} for k, v in pat.items()), key=lambda d: -d["n_states"])
    out["n_tasks_F_wrong"] = len({r["task"] for r in F_wrong})
    by_wrong = defaultdict(set)
    for r in F_wrong:
        if "account_class" in r["errors"]:
            by_wrong[r["key"].get("account_class")].add(r["task"])
    out["wrong_value_cross_task"] = {k: sorted(v) for k, v in by_wrong.items() if len(v) > 1}
    out["rows"] = rows
    out["audit10"] = random.Random(20261121).sample(F_wrong, min(10, len(F_wrong)))
    json.dump(out, open(HE / "experiments/tau3-DQ/ob_error_taxonomy.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "audit10", "products")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
