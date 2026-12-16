"""Where do the right values of args_wrong writes come from? (plan session item A, 11-19; deterministic, $0)

  python args_source.py   -> experiments/tau3-v2/args_source.json      (needs write_error_census.json)

Objects: every first-of-key args_wrong write in a failed E1v2-h0 trajectory (census rule). Gold = the pending gold
agent action with the same tool key that agrees on the most compared leaves. Compared keys = gold compare_args (all
keys if none); nested JSON-string arguments are parsed and flattened to leaf paths. A differing leaf = gold value !=
agent value (missing counts).
For the gold value and for the agent's value, where it appears in the conversation BEFORE the write message:
  U  a customer message;   T  a tool result other than KB_search;   K  a KB_search result (retrieved KB text);
  K* not retrieved before the write but present in the KB corpus (698 docs);   N  none of these.
Matching: strings -> lowercase, keep [a-z0-9] only, substring; numbers -> numeric equality with numbers in the text;
booleans / None / strings shorter than 3 normalised chars -> "untraceable" (reported apart).
Summary per leaf and per task: primary source = first of U, T, K, K*, N that holds; "in context" = U or T or K.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import v2_runtime as R  # noqa: E402

HE = HERE.parents[1]
ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
CENSUS = HE / "experiments/tau3-v2/write_error_census.json"
OUT = HE / "experiments/tau3-v2/args_source.json"
GOLD = {t["id"]: (t.get("evaluation_criteria") or {}).get("actions") or [] for t in json.load(open(KB_DIR / "tasks.json"))}
_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def nums(text):
    out = set()
    for m in _NUM.findall(text or ""):
        try:
            out.add(round(float(m.replace("$", "").replace(",", "")), 6))
        except ValueError:
            pass
    return out


def flat(v, p=""):
    v = AF._canon(v)
    if isinstance(v, dict):
        for k, x in v.items():
            yield from flat(x, f"{p}.{k}" if p else k)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from flat(x, f"{p}[{i}]")
    else:
        yield p, v


class Text:
    def __init__(self, parts):
        self.raw = "\n".join(parts)
        self.n = norm(self.raw)
        self.nums = nums(self.raw)

    def has(self, v):
        if isinstance(v, bool) or v is None:
            return None
        if isinstance(v, (int, float)):
            return round(float(v), 6) in self.nums
        s = norm(v)
        if len(s) < 3:
            return None
        if re.fullmatch(r"-?\d+(\.\d+)?", str(v).replace(",", "").replace("$", "")):
            return round(float(str(v).replace(",", "").replace("$", "")), 6) in self.nums or s in self.n
        return s in self.n


_KB = []


def kb_corpus():
    if not _KB:
        parts = []
        for p in sorted((KB_DIR / "documents").glob("*.json")):
            d = json.load(open(p))
            parts.append((d.get("title") or "") + "\n" + (d.get("content") or ""))
        _KB.append(Text(parts))
    return _KB[0]


def contexts(s, upto):
    U, T, K, calls = [], [], [], {}
    for m in s["messages"][:upto]:
        role = m.get("role")
        if role == "user" and m.get("content"):
            U.append(m["content"])
        if role in ("assistant", "user"):
            for tc in m.get("tool_calls") or []:
                calls[tc.get("id")] = tc.get("name")
        if role == "tool":
            c = m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
            (K if calls.get(m.get("id")) == "KB_search" else T).append(c or "")
    return {"U": Text(U), "T": Text(T), "K": Text(K)}


def where(v, ctx):
    hits = {k: ctx[k].has(v) for k in "UTK"}
    if all(h is None for h in hits.values()):
        return "untraceable", []
    found = [k for k in "UTK" if hits[k]]
    if found:
        return found[0], found
    return ("K*", []) if kb_corpus().has(v) else ("N", [])


def leaves(call, keys):
    a = AF._canon(call.get("arguments") or {})
    sel = {k: a.get(k) for k in keys} if keys is not None else a
    return dict(flat(sel))


def main():
    cen = json.load(open(CENSUS))["rows"]
    items, writes = [], []
    for r in cen:
        if r["ok"]:
            continue
        s = json.load(open(ORIG / r["traj"] / "agent/tau2_simulation.json"))
        g_agent = [g for g in GOLD[r["task"]] if g.get("requestor", "assistant") == "assistant"]
        for w in r["writes"]:
            if not (w["first_of_key"] and w["cat"] == "args_wrong"):
                continue
            m = s["messages"][w["msg"]]
            call = next(({"name": tc["name"], "arguments": tc.get("arguments") or {}} for tc in m.get("tool_calls") or []
                         if R.tool_key(tc["name"], tc.get("arguments") or {}) == w["tool"]), None)
            done = [{"name": tc["name"], "arguments": tc.get("arguments") or {}} for x in s["messages"][:w["msg"]]
                    for tc in x.get("tool_calls") or [] if tc.get("requestor", x.get("role")) == "assistant"]
            pend = [g for g in g_agent if not any(AF.matches_gold(c, [g]) for c in done)
                    and R.tool_key(g["name"], g.get("arguments") or {}) == w["tool"]]
            best = None
            for g in pend:
                gl = leaves(g, g.get("compare_args"))
                cl = leaves(call, g.get("compare_args"))
                diff = [p for p in gl if gl[p] != cl.get(p)]
                if best is None or len(diff) < len(best[1]):
                    best = (g, diff, gl, cl)
            g, diff, gl, cl = best
            extra = [p for p in leaves(call, None) if p not in gl] if g.get("compare_args") is None else []
            writes.append({"traj": r["traj"], "task": r["task"], "msg": w["msg"], "tool": w["tool"],
                           "type": "value_diff" if diff else ("extra_keys_only" if extra else "other"),
                           "diff": diff, "extra": extra})
            ctx = contexts(s, w["msg"])
            for p in diff:
                if p == "summary" and g["name"] == "transfer_to_human_agents":
                    items.append({"traj": r["traj"], "task": r["task"], "msg": w["msg"], "tool": w["tool"], "path": p,
                                  "gold": gl[p], "agent": cl.get(p), "gold_src": "free_text", "gold_src_all": [],
                                  "agent_src": "free_text", "agent_src_all": []})
                    continue
                gs, gall = where(gl[p], ctx)
                av = cl.get(p, "<missing>")
                as_, aall = ("missing", []) if p not in cl else where(av, ctx)
                items.append({"traj": r["traj"], "task": r["task"], "msg": w["msg"], "tool": w["tool"], "path": p,
                              "gold": gl[p], "agent": av, "gold_src": gs, "gold_src_all": gall,
                              "agent_src": as_, "agent_src_all": aall})
    by_task = defaultdict(Counter)
    for x in items:
        by_task[x["task"]][x["gold_src"]] += 1
    in_ctx = sum(x["gold_src"] in ("U", "T", "K") for x in items)
    traceable = [x for x in items if x["gold_src"] not in ("untraceable", "free_text")]
    out = {"n_writes": len(writes), "write_types": dict(Counter(w["type"] for w in writes)),
           "extra_keys_only_tools": dict(Counter(w["tool"] for w in writes if w["type"] == "extra_keys_only")),
           "extra_keys_only_tasks": len({w["task"] for w in writes if w["type"] == "extra_keys_only"}),
           "n_wrong_leaves": len(items),
           "n_tasks": len(by_task),
           "gold_src_per_leaf": dict(Counter(x["gold_src"] for x in items)),
           "agent_src_per_leaf": dict(Counter(x["agent_src"] for x in items)),
           "gold_in_context_UTK": [in_ctx, len(traceable)],
           "gold_src_x_agent_src": dict(Counter(f"{x['gold_src']}->{x['agent_src']}" for x in items).most_common()),
           "tasks_majority_src": dict(Counter(c.most_common(1)[0][0] for c in by_task.values())),
           "tasks_with_any_in_context": sum(1 for c in by_task.values() if c["U"] + c["T"] + c["K"]),
           "paths": dict(Counter(f"{x['tool'].split(':')[-1]}.{x['path']}" for x in items).most_common(25))}
    OUT.write_text(json.dumps({"summary": out, "items": items, "writes": writes}, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
