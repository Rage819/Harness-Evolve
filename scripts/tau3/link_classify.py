"""Link-framework operability check (docs/link_framework_check_prereg.md): put each predicted-fix unit of the real loop
on its first failed link L0..L5. Reuses scripts/tau3/exposure_mediation.py (rows per run); s301 (raw not migrated) is
rebuilt from its label file. First reproduces the stored flip classification.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import exposure_mediation as EM  # noqa: E402

FINAL = json.load(open(HE / "experiments/tau3-v2/label_audit/final.json"))["final"]
GOLD_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks")
NOTE = "[KB_search note] No new documents"


def s301_rows():
    rows = []
    for r in json.load(open(EM.LAB / "labels_h0-evo-s301.json")):
        if "infrastructure" in str(r.get("termination") or "") or r["task"] == "task_102":
            continue
        writes = sorted((c["msg"], EM.key(c["name"], c.get("args")), c["label"] == "RIGHT") for c in r["calls"]
                        if c.get("req", "assistant") in EM.WREQ and c["name"] not in EM.EXCL and c["label"] in ("RIGHT", "WRONG"))
        rows.append(dict(traj=r["traj"], task=r["task"], ok=int((r.get("reward") or 0) >= 1), reward=r.get("reward"),
                         kb=True, note=False, src="db", nwrites=len(writes), fw=writes[0][1] if writes else "NONE",
                         fw_right=(writes[0][2] if writes else None), any_wrong=any(not w[2] for w in writes),
                         wrong_keys=sorted({w[1] for w in writes if not w[2]})))
    return rows


def build():
    EM.ARMS = {"h0": ["loop-it1/2026-11-20__13-02-09"], "h1": ["loop-it2/2026-11-20__17-01-01"], "h2": ["loop-it3/2026-11-20__20-25-13"]}
    T = EM.build()
    T["h0"] += s301_rows()
    return T


def run_dir(arm, traj):
    run = EM.ARMS[arm][0]
    return EM.R / run / traj


def spans(traj_dir):
    out = []

    def walk(x):
        if isinstance(x, dict):
            if "start_time" in x and "inputs" in x and "outputs" in x:
                out.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(json.load(open(traj_dir / "agent/nexau_in_memory_tracer.json")))
    return out


def chg1_comply(traj_dir):
    """None if the note never fired; else True iff the LLM turn right after the first firing calls no KB_search."""
    sp = spans(traj_dir)
    tools = sorted((s for s in sp if str(s.get("name", "")).startswith("Tool:")), key=lambda s: s["start_time"])
    llm = sorted((s for s in sp if "chat.completions" in str(s.get("name", ""))), key=lambda s: s["start_time"])
    fired = [s for s in tools if s["name"] == "Tool: KB_search" and NOTE in json.dumps(s.get("outputs"), ensure_ascii=False)]
    if not fired:
        return None
    t0 = fired[0]["end_time"]
    nxt = [c for c in llm if c["start_time"] >= t0]
    if not nxt:
        return True   # no further LLM turn at all
    lo = nxt[0]["end_time"]; hi = nxt[1]["end_time"] if len(nxt) > 1 else float("inf")
    turn = [s for s in tools if lo <= s["start_time"] < hi]
    return not any(s["name"] == "Tool: KB_search" for s in turn)


def gold_keys(task):
    g = {}
    for a in json.load(open(GOLD_DIR / f"{task}.json"))["evaluation_criteria"]["actions"]:
        n, args = EM.inner(a["name"], a.get("arguments"))
        g.setdefault(n.split(":")[-1], set()).update(args.keys())
    return g


def assistant_calls(traj_dir):  # ACTION-basis tasks have no call labels: take the assistant's tool calls from tau2
    for m in EM.sim_of(traj_dir)["messages"]:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                if tc["name"] not in EM.EXCL and tc["name"] != "KB_search":
                    yield tc["name"], tc.get("arguments")


def chg4_comply(task, traj, labels, traj_dir=None):
    """None if no assistant write call to a gold tool; else True iff no such call has argument keys outside gold's.
    Implementation fix (after the first run, criterion unchanged): ACTION-basis tasks (no call labels) use the tau2
    messages; there every assistant call to a gold-listed non-read tool is judged."""
    g = gold_keys(task); judged = 0; extra = []
    lab_calls = labels.get(traj, {}).get("calls", [])
    if lab_calls:
        calls = [(c["name"], c.get("args")) for c in lab_calls
                 if c.get("req", "assistant") == "assistant" and c["label"] in ("RIGHT", "WRONG") and c["name"] not in EM.EXCL]
    else:
        calls = [(n, a) for n, a in assistant_calls(traj_dir)
                 if not EM.inner(n, a)[0].split(":")[-1].startswith(EM.READ_PFX)]
    for name, cargs in calls:
        n, args = EM.inner(name, cargs)
        tn = n.split(":")[-1]
        if tn not in g:
            continue
        judged += 1
        ex = sorted(set(args) - g[tn])
        if ex:
            extra.append((tn, ex))
    return (None if not judged else not extra), extra


def classify_unit(cid, task, arm, T, labels):
    rows = [r for r in T[arm] if r["task"] == task]
    sup = {r["fw"] for r in T["h0"] if r["task"] == task}
    lab = FINAL[task]["label"] if task in FINAL else "未审"
    u = dict(edit=cid, task=task, arm=arm, label=lab, n_runs=len(rows), steps={})
    first = "L0" if lab == "效度存疑" else None
    u["steps"]["L0"] = {"有效": "pass", "效度存疑": "fail", "未审": "未定"}[lab]
    # L1
    if cid == "chg-1":
        exp = [r for r in rows if r["note"]]
        u["steps"]["L1"] = "pass" if exp else "fail"
    else:
        exp = rows
        u["steps"]["L1"] = "pass(仅字面)"
    if not exp:
        first = first or "L1"
        u["first_fail"] = first; return u
    # L2
    if cid == "chg-1":
        comp = [chg1_comply(run_dir(arm, r["traj"])) for r in exp]
        u["L2_detail"] = comp
        ok = [r for r, c in zip(exp, comp) if c]
        u["steps"]["L2"] = "pass" if ok else "fail"
    elif cid == "chg-4":
        comp = [chg4_comply(task, r["traj"], labels[arm], run_dir(arm, r["traj"])) for r in exp]
        u["L2_detail"] = [dict(comply=c, extra=e) for c, e in comp]
        judged = [c for c, _ in comp if c is not None]
        ok = [r for r, (c, _) in zip(exp, comp) if c]
        u["steps"]["L2"] = "未定(无可判写调用)" if not judged else ("pass" if ok else "fail")
        if not judged:
            ok = exp
    else:
        u["steps"]["L2"] = "未测"; ok = exp
    if u["steps"]["L2"] == "fail":
        first = first or "L2"
        u["first_fail"] = first; return u
    # L3
    moved = [r for r in ok if r["nwrites"] > 0 and r["fw"] not in sup]
    u["L3_detail"] = [dict(traj=r["traj"], nwrites=r["nwrites"], fw=r["fw"][:120], in_h0=r["fw"] in sup, right=r["fw_right"], ok=r["ok"]) for r in ok]
    if not moved:
        u["steps"]["L3"] = "fail(N:assistant无写)" if all(r["nwrites"] == 0 for r in ok) else "fail(E-0)"
        first = first or "L3"; u["first_fail"] = first; return u
    u["steps"]["L3"] = "pass"
    right = [r for r in moved if r["fw_right"]]
    if not right:
        u["steps"]["L4"] = "fail"; first = first or "L4"; u["first_fail"] = first; return u
    u["steps"]["L4"] = "pass"
    if any(r["ok"] for r in right):
        u["steps"]["L5"] = "pass"; u["first_fail"] = first or "到达结局"
    else:
        u["steps"]["L5"] = "fail"; u["first_fail"] = first or "L5"
    return u


def main():
    T = build()
    # reproduction of the stored flip classification
    stored = {(f["edit"], f["kind"], f["task"]): f["cls"] for f in json.load(open(HE / "experiments/he-tau3-e2e-loop/exposure_mediation.json"))["flips"]}
    repro = {}
    for (cid, kind, task, arm) in EM.FLIPS + EM.UNATTR:
        repro[(cid, kind, task)] = EM.classify(cid, kind, task, arm, T)["cls"]
    mism = {f"{k}": (stored.get(k), v) for k, v in repro.items() if stored.get(k) != v}
    labels = {}
    for arm, run in EM.ARMS.items():
        labels[arm] = {r["traj"]: r for r in json.load(open(EM.LAB / f"labels_{run[0].split('/')[0]}.json"))}
    units = [classify_unit(cid, t, EM.EDIT_ARM[cid], T, labels) for cid in ("chg-1", "chg-2", "chg-4") for t in EM.PRED[cid]]
    res = dict(reproduction=dict(n=len(repro), mismatches=mism, h0_runs=len(T["h0"]), h1_runs=len(T["h1"]), h2_runs=len(T["h2"])),
               first_fail_counts=dict(Counter(u["first_fail"] for u in units)), units=units)
    o = HE / "experiments/problem-layer/link_classify.json"
    json.dump(res, open(o, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res["reproduction"], ensure_ascii=False))
    print(json.dumps(res["first_fail_counts"], ensure_ascii=False))
    for u in units:
        print(u["edit"], u["task"], u["label"], u["first_fail"], json.dumps(u["steps"], ensure_ascii=False),
              json.dumps(u.get("L2_detail"), ensure_ascii=False)[:160])


if __name__ == "__main__":
    main()
