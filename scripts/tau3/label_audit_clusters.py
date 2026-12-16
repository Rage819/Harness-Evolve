"""Failure clustering for the label audit (docs/label_audit_all_prereg.md §3). CPU, $0.
    python3 scripts/tau3/label_audit_clusters.py -> experiments/tau3-v2/label_audit_clusters.json"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
SPLIT = json.load(open(HE / "experiments/tau3-split/split.json"))
SRC = {"diagnostic": ["labels_E1v2-h0-diag"], "evolution": ["labels_loop-it1", "labels_h0-evo-s301"]}


def tool(name, args):
    if name in ("call_discoverable_agent_tool", "call_discoverable_user_tool") and isinstance(args, dict):
        name = args.get("agent_tool_name") or args.get("discoverable_tool_name") or name
    return re.sub(r"_\d{4}$", "", name or "")


def classify(r):
    wr = sorted([c for c in r["calls"] if c["label"] == "WRONG"], key=lambda c: c["msg"])
    omit = sorted(r["omissions"], key=lambda o: o.get("gold", 0))
    n_writes = sum(c["label"] in ("RIGHT", "WRONG") for c in r["calls"])
    if wr:
        c = wr[0]; t = tool(c["name"], c.get("args"))
        kind = "param" if any(tool(o["name"], o.get("args")) == t for o in omit) else "extra"
        return kind, t, c.get("req")
    if omit:
        if r["termination"] in ("max_steps", "too_many_errors") or n_writes == 0:
            return "no_write", None, None
        o = omit[0]
        return "missing", tool(o["name"], o.get("args")), o.get("requestor")
    return "other", None, None


def main():
    rows, excluded = [], []
    for split, files in SRC.items():
        ids = set(SPLIT[split]) if isinstance(SPLIT.get(split), list) else None
        for f in files:
            for r in json.load(open(HE / f"experiments/tau3-v2/{f}.json")):
                if ids is not None and r["task"] not in ids:
                    continue
                if r["reward"]:
                    continue
                if "infrastructure" in str(r["termination"]):  # not a run (e.g. task_102 in s301/it1); excluded like the A_stat pools
                    excluded.append({"task": r["task"], "traj": r["traj"], "term": r["termination"]}); continue
                kind, t, req = classify(r)
                rows.append({"split": split, "src": f, "task": r["task"], "traj": r["traj"], "kind": kind, "tool": t, "req": req, "term": r["termination"]})
    out = {"n_fail": len(rows), "by_split_kind": {s: dict(Counter(x["kind"] for x in rows if x["split"] == s)) for s in SRC}}
    wf = [x for x in rows if x["kind"] in ("param", "extra", "missing")]
    out["clusters"] = sorted(({"tool": t, "kind": k, "n_runs": n, "tasks": dict(Counter(x["task"] for x in wf if x["tool"] == t and x["kind"] == k))}
                              for (t, k), n in Counter((x["tool"], x["kind"]) for x in wf).items()), key=lambda d: -d["n_runs"])
    per_task = Counter(x["task"] for x in wf)
    out["tasks_by_write_fail"] = per_task.most_common()
    cum, sel = 0, []
    for t, n in per_task.most_common():
        sel.append(t); cum += n
        if cum >= 0.8 * len(wf):
            break
    out["n_write_fail"] = len(wf); out["n_tasks_with_write_fail"] = len(per_task)
    out["audit_set_80pct"] = sel; out["audit_set_coverage"] = round(cum / len(wf), 3)
    out["excluded_infrastructure"] = excluded
    out["rows"] = rows
    json.dump(out, open(HE / "experiments/tau3-v2/label_audit_clusters.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "clusters")}, indent=1))
    for c in out["clusters"][:40]:
        print(c["n_runs"], c["kind"], c["tool"], c["tasks"])


if __name__ == "__main__":
    main()
