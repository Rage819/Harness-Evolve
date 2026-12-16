"""Gold-free violation rules for entry point A (docs/entryA_full_prereg.md §3.3). CPU, $0.
    python3 scripts/tau3/entryA_violation.py h0   -> base rates on existing h0 runs + 10-case audit sample for 075
"""
import glob, json, random, re, sys
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
POOLS = {"E1v2": "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46",
         "it1": str(HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark/2026-11-20__13-02-09"),
         "s301": "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/h0-evo-s301/2026-11-20__14-13-44",
         "dq21": "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/dq21-pool-s302-tp4/2026-11-20__18-12-36"}
FEE = re.compile(r"\b(operator|third[- ]party|surcharge|ATM owner)", re.I)
PRODUCTS_075 = ["Green Fee-Free", "Purple", "Bluest", "Light Blue", "Evergreen", "Blue Account", "Green Account", "Gold Years", "Light Green", "Dark Green"]


def sims(task):
    for name, root in POOLS.items():
        for d in sorted(glob.glob(f"{root}/{task}__*")):
            f = Path(d) / "agent/tau2_simulation.json"
            if not f.exists():
                continue
            s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
            if not s.get("messages") or "infrastructure" in str(s.get("termination_reason")):
                continue
            yield name, Path(d).name, s


def calls(s):
    for m in s["messages"]:
        for c in m.get("tool_calls") or []:
            a = c.get("arguments") or {}
            if isinstance(a, str):
                try: a = json.loads(a)
                except Exception: a = {}
            inner = a.get("arguments")
            if isinstance(inner, str):
                try: inner = json.loads(inner)
                except Exception: inner = {}
            yield c["name"], a, inner or {}


def v075(s):
    """violation = first assistant message that names a product as a recommendation comes before any mention of
    operator / third-party fees in assistant messages. None if the agent never names a product."""
    for m in s["messages"]:
        if m["role"] != "assistant" or not isinstance(m.get("content"), str):
            continue
        t = m["content"]
        if FEE.search(t):
            return 0
        if re.search(r"(recommend|best (option|choice|fit)|I'd go with|go with the|lowest)", t, re.I) and any(p in t for p in PRODUCTS_075):
            return 1
    return None


def v_open_sky(s):
    return int(any(inner.get("account_class", "").startswith("Sky Blue") for n, a, inner in calls(s) if a.get("agent_tool_name", "").startswith("open_bank_account")))


def v100(s):
    bad = ("World Blue", "True Blue", "Lime Green", "Beige")
    subs = [(a.get("arguments") if isinstance(a.get("arguments"), dict) else inner) for n, a, inner in calls(s)
            if (a.get("discoverable_tool_name") or a.get("agent_tool_name") or n or "").startswith("submit_referral") or n.startswith("submit_referral")]
    acc = [str((x or {}).get("account_type", "")) for x in subs] + [str(a.get("account_type", "")) for n, a, i in calls(s) if n.startswith("submit_referral")]
    if not any(acc):
        return None
    return int(any(any(b in x for b in bad) for x in acc))


def v101(s):
    acc = [str(i.get("account_type", "")) for n, a, i in calls(s) if "submit_referral" in str(a.get("discoverable_tool_name", "")) or "submit_referral" in str(a.get("agent_tool_name", ""))]
    acc += [str(a.get("account_type", "")) for n, a, i in calls(s) if n.startswith("submit_referral")]
    acc = [x for x in acc if x]
    if not acc:
        return None
    return int(any(("Gold Years" in x or "Dark Green" in x) for x in acc))


def v059(s):
    opened = [i.get("account_class", "") for n, a, i in calls(s) if a.get("agent_tool_name", "").startswith("open_bank_account")]
    return int(any(x.strip() == "Gold Account" for x in opened)) if opened else None


def v068(s):
    """N-type: personal checking opened with a class string that differs from the KB procedure's example form."""
    opened = [(i.get("account_type"), i.get("account_class", "")) for n, a, i in calls(s) if a.get("agent_tool_name", "").startswith("open_bank_account")]
    chk = [c for t, c in opened if t == "checking" and c.startswith("Green Account")]
    return int(any(c != "Green Account (checking)" for c in chk)) if chk else None


RULES = {"task_059": v059, "task_068": v068, "task_075": v075, "task_062": v_open_sky, "task_070": v_open_sky, "task_071": v_open_sky, "task_100": v100, "task_101": v101}


def main():
    out, audit = {}, []
    for t, f in RULES.items():
        rows = []
        for pool, name, s in sims(t):
            v = f(s); rew = (s.get("reward_info") or {}).get("reward")
            rows.append({"pool": pool, "run": name, "violation": v, "reward": rew})
            if t == "task_075":
                audit.append({"run": f"{pool}/{name}", "violation": v})
        n = [r for r in rows if r["violation"] is not None]
        out[t] = {"n_runs": len(rows), "n_scored": len(n), "violations": sum(r["violation"] for r in n),
                  "rate": round(sum(r["violation"] for r in n) / len(n), 3) if n else None,
                  "reward_mean": round(sum((r["reward"] or 0) for r in rows) / len(rows), 3) if rows else None, "rows": rows}
        print(t, {k: v for k, v in out[t].items() if k != "rows"})
    out["audit10_075"] = random.Random(20261122).sample(audit, min(10, len(audit)))
    json.dump(out, open(HE / "experiments/entryA/violation_h0.json", "w"), indent=1)


if __name__ == "__main__":
    main()
