"""Candidate new problem 1 (docs/conjunctive_reward_prereg.md): independent error roots per failed run, and hidden
progress (fewer roots, same pass rate) per edit comparison vs an A/A control. $0, DB-effect labels only."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import exposure_mediation as EM  # noqa: E402
import link_classify as LC  # noqa: E402

F = LC.FINAL
UNW = ("call_discoverable_agent_tool", "give_discoverable_user_tool", "call_discoverable_user_tool")


def tool(n, a):
    if n in UNW:
        a = a or {}
        if isinstance(a, str):
            try: a = json.loads(a)
            except Exception: a = {}
        return a.get("agent_tool_name") or a.get("discoverable_tool_name") or n
    return n


def gold_actions(task):
    return json.load(open(LC.GOLD_DIR / f"{task}.json"))["evaluation_criteria"]["actions"]


def roots(r):
    if (r.get("reward") or 0) >= 1:
        return [], []
    G = gold_actions(r["task"])
    om = [(o.get("gold"), tool(o.get("name"), o.get("args"))) for o in r.get("omissions", [])]
    wrong = sorted({tool(c["name"], c.get("args")) for c in r["calls"] if c["label"] == "WRONG"})
    items = [("om", g, t) for g, t in om] + [("wr", None, t) for t in wrong]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)
    # R1: WRONG tool + omission of same inner tool
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if i < j and {a[0], b[0]} == {"om", "wr"} and a[2] == b[2]:
                union(i, j)
    # R2: early end (max_steps or transfer) -> omissions after the max achieved gold index share one root
    early = "max_steps" in str(r.get("termination") or "") or any(c["name"] == "transfer_to_human_agents" for c in r["calls"])
    if early:
        omitted = {g for g, _ in om}
        achieved = [i for i in range(len(G)) if i not in omitted]
        hi = max(achieved) if achieved else -1
        tail = [k for k, it in enumerate(items) if it[0] == "om" and it[1] is not None and it[1] > hi]
        for k in tail[1:]:
            union(k, tail[0])
    groups = defaultdict(list)
    for k, it in enumerate(items):
        groups[find(k)].append(it)
    return list(groups.values()), items


def load(runs):
    out = []
    for run in runs:
        for r in json.load(open(EM.LAB / f"labels_{run}.json")):
            if r["task"] == "task_102" or "infrastructure" in str(r.get("termination") or ""):
                continue
            if "DB" not in (r.get("basis") or []) or F.get(r["task"], {}).get("label") != "有效":
                continue
            g, it = roots(r)
            out.append(dict(run=run, traj=r["traj"], task=r["task"], ok=int((r.get("reward") or 0) >= 1), n_roots=len(g),
                            n_items=len(it), groups=g, term=r.get("termination")))
    return out


def per_task(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["task"]].append(r)
    return {t: dict(e=sum(x["n_roots"] for x in v) / len(v), p=sum(x["ok"] for x in v) / len(v), n=len(v)) for t, v in d.items()}


def compare(base, edit):
    B, E = per_task(base), per_task(edit)
    res = dict(hidden_progress=[], hidden_regress=[], visible=[], n_tasks=0)
    for t in sorted(set(B) & set(E)):
        if B[t]["p"] >= 1:   # need >=1 failure on the base side
            continue
        res["n_tasks"] += 1
        de, dp = E[t]["e"] - B[t]["e"], E[t]["p"] - B[t]["p"]
        row = dict(task=t, base=B[t], edit=E[t])
        if dp != 0:
            res["visible"].append(row)
        if de <= -1 and dp <= 0:
            res["hidden_progress"].append(row)
        if de >= 1 and dp >= 0:
            res["hidden_regress"].append(row)
    return res


def main():
    h0 = load(["loop-it1", "h0-evo-s301"]); it1 = [r for r in h0 if r["run"] == "loop-it1"]; s301 = [r for r in h0 if r["run"] == "h0-evo-s301"]
    h1 = load(["loop-it2"]); h2 = load(["loop-it3"])
    fails = [r for r in h0 if not r["ok"]]
    dist_items = Counter(min(r["n_items"], 3) for r in fails); dist_roots = Counter(min(r["n_roots"], 3) for r in fails)
    q1 = sum(r["n_roots"] >= 2 for r in fails) / len(fails)
    rng = random.Random(20261122); audit = rng.sample(fails, 10)
    ev = json.load(open(HE / "experiments/he-tau3-e2e-loop/runs/iteration_002/input/change_evaluation.json"))["change_evaluations"] + \
        json.load(open(HE / "experiments/he-tau3-e2e-loop/runs/iteration_003/input/change_evaluation.json"))["change_evaluations"]
    credited = {t for c in ev for t in (c.get("actually_fixed") or [])}
    C = {"A/A it1→s301": compare(it1, s301), "h1 vs h0": compare(h0, h1), "h2 vs h1": compare(h1, h2)}
    summ = {k: dict(n_tasks=v["n_tasks"], hidden_progress=[x["task"] for x in v["hidden_progress"]], hidden_regress=[x["task"] for x in v["hidden_regress"]],
                    visible=[x["task"] for x in v["visible"]]) for k, v in C.items()}
    aa = len(C["A/A it1→s301"]["hidden_progress"])
    q2 = any(len(C[k]["hidden_progress"]) >= 2 and len(C[k]["hidden_progress"]) > aa for k in ("h1 vs h0", "h2 vs h1"))
    q3 = sorted({t for k in ("h1 vs h0", "h2 vs h1") for t in summ[k]["hidden_progress"]} & credited)
    res = dict(n_failed=len(fails), items_dist=[dist_items[i] for i in (1, 2, 3)], roots_dist=[dist_roots[i] for i in (1, 2, 3)],
               Q1=dict(share_ge2=round(q1, 3), holds=q1 >= .5), Q2=dict(holds=q2, aa_hidden=aa), Q3=dict(credited_hidden=q3, holds=not q3),
               comparisons=summ, detail={k: v for k, v in C.items()},
               audit=[dict(traj=r["traj"], term=r["term"], groups=r["groups"]) for r in audit])
    json.dump(res, open(HE / "experiments/problem-layer/conjunctive_reward.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: res[k] for k in ("n_failed", "items_dist", "roots_dist", "Q1", "Q2", "Q3", "comparisons")}, ensure_ascii=False, indent=1))
    for k, v in C.items():
        for x in v["hidden_progress"] + v["hidden_regress"]:
            print(k, x["task"], "base", x["base"], "edit", x["edit"])
    print("--- audit ---")
    for a in res["audit"]:
        print(a["traj"], a["term"]); [print("    ", g) for g in a["groups"]]


if __name__ == "__main__":
    main()
