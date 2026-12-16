"""args_wrong source analysis on the DB definition (plan session 11-19 night; deterministic, $0; tau2-bench venv).

  python args_source_db.py   -> experiments/tau3-v2/args_source_db.json

Objects: first-of-key args_wrong writes whose DB effect differs from the gold (db_effect_labels.json, W) = 32 writes.
Per differing leaf (args_source.leaves / best pending gold):
  db_relevant  replacing just this leaf in the agent's call by the gold value changes the DB result of the call
               (env replayed to the state as in db_effect_label.py)
Source of the gold value / the agent value before the write (fixed rules after the 10-sample review):
  U / T / K / N / K* as in args_source.py, plus
  OPT   string value whose every occurrence in that text is inside an enumeration of options ("A, B, or C",
        "A | B", JSON enum lists) -> counted as "only listed as an option", not as specified
  small numbers (|x| < 100, integer) only count when the occurrence has context: a $ or % sign, or the leaf's key
  name (or its words) within 60 characters before it.
Branches (per db-relevant leaf):
  select   id / number-like gold value present in a tool result (T), agent value also from a tool result or user
  policy   category value: gold only in KB / options, agent value from the user or another option
  compute  numeric gold value found nowhere (N)
  other
"""
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import args_source as A  # noqa: E402
import db_effect_label as L  # noqa: E402
import v2_runtime as R  # noqa: E402

OUT = A.HE / "experiments/tau3-v2/args_source_db.json"
LIST_RX = re.compile(r"(?:[\w\- ]{1,30}(?:,|\||/)\s*){1,}(?:or\s+|and\s+)?[\w\- ]{1,30}")


def occurrences(raw, v):
    out = []
    for m in re.finditer(re.escape(str(v)), raw, re.I):
        out.append((m.start(), m.end()))
    return out


def is_option(raw, s, e):
    win = raw[max(0, s - 60):e + 60]
    rel = win.find(raw[s:e])
    # an enumeration: the value is joined to neighbours by comma / pipe / slash / "or"
    left, right = win[:rel], win[rel + (e - s):]
    return bool(re.search(r"(,|\||/|\bor)\s*[\"']?$", left.rstrip()[-6:] + " ")) or bool(
        re.match(r"^[\"']?\s*(,|\||/|\bor\b)", right)) or "enum" in win.lower()


def has_ctx(raw, s, e, key):
    pre = raw[max(0, s - 60):s].lower()
    post = raw[e:e + 2]
    words = [w for w in re.split(r"[_\W]+", key.lower()) if len(w) > 2]
    return "$" in raw[max(0, s - 2):s] or post.startswith("%") or any(w in pre for w in words)


def where2(v, ctx, key):
    if isinstance(v, bool) or v is None:
        return "untraceable", []
    found = []
    for k in "UTK":
        raw = ctx[k].raw
        if isinstance(v, (int, float)) or re.fullmatch(r"-?\d+(\.\d+)?", str(v)):
            x = float(v)
            if not ctx[k].has(v):
                continue
            if abs(x) < 100 and x == int(x):
                pats = [f"{int(x)}", f"{x:.2f}", f"{x:.1f}"]
                ok = any(has_ctx(raw, s, e, key) for p in pats for s, e in occurrences(raw, p)
                         if not (raw[s - 1:s].isdigit() or raw[e:e + 1].isdigit()))
                if ok:
                    found.append(k)
            else:
                found.append(k)
        else:
            if not ctx[k].has(v):
                continue
            occ = occurrences(raw, v)
            if occ and all(is_option(raw, s, e) for s, e in occ):
                found.append(k + "_opt")
            else:
                found.append(k)
    spec = [f for f in found if not f.endswith("_opt")]
    if spec:
        return spec[0], found
    if found:
        return "OPT", found
    return ("K*", []) if A.kb_corpus().has(v) else ("N", [])


def branch(g, gs, as_):
    num = bool(re.search(r"\d", str(g)))
    if num:
        if gs == "N":
            return "compute"
        if gs == "T":
            return "select"
        return "other_num"
    if as_ == "U":
        return "policy_over_user"
    return "policy_choice"


def main():
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    db = {(r["sim"], r["msg"]): r for r in json.load(open(L.OUT))["rows"] if "db" in r}
    cen = json.load(open(A.CENSUS))["rows"]
    items = []
    for r in cen:
        if r["ok"]:
            continue
        s = None
        for w in r["writes"]:
            if not (w["first_of_key"] and w["cat"] == "args_wrong"):
                continue
            d = db.get((r["traj"], w["msg"]))
            if not d or d["db"] != "W":
                continue
            s = s or json.load(open(A.ORIG / r["traj"] / "agent/tau2_simulation.json"))
            m = s["messages"][w["msg"]]
            call = next({"name": tc["name"], "arguments": tc.get("arguments") or {}} for tc in m.get("tool_calls") or []
                        if R.tool_key(tc["name"], tc.get("arguments") or {}) == w["tool"])
            g_agent = [g for g in A.GOLD[r["task"]] if g.get("requestor", "assistant") == "assistant"]
            done = [{"name": tc["name"], "arguments": tc.get("arguments") or {}} for x in s["messages"][:w["msg"]]
                    for tc in x.get("tool_calls") or [] if tc.get("requestor", x.get("role")) == "assistant"]
            pend = [g for g in g_agent if not any(AF.matches_gold(c, [g]) for c in done)
                    and R.tool_key(g["name"], g.get("arguments") or {}) == w["tool"]]
            best = None
            for g in pend:
                gl, cl = A.leaves(g, g.get("compare_args")), A.leaves(call, g.get("compare_args"))
                diff = [p for p in gl if gl[p] != cl.get(p)]
                if best is None or len(diff) < len(best[1]):
                    best = (g, diff, gl, cl)
            g, diff, gl, cl = best
            # env at the state
            sim = SimulationRun.model_validate(s)
            ist = Task.model_validate(tasks[r["task"]]).initial_state
            env0 = env_c(retrieval_variant="bm25")
            env0.set_state(initialization_data=ist.initialization_data if ist else None,
                           initialization_actions=ist.initialization_actions if ist else None,
                           message_history=list(sim.messages[:w["msg"]]), strict=False)
            h_agent, _ = L.run_call(env0, call["name"], call["arguments"])
            ctx = A.contexts(s, w["msg"])
            for p in diff:
                # replace this one leaf by the gold value
                args = copy.deepcopy(AF._canon(call["arguments"]))
                path = p.split(".")
                tgt = args
                for k in path[:-1]:
                    tgt = tgt.setdefault(k, {})
                tgt[path[-1]] = gl[p]
                if isinstance(call["arguments"].get("arguments"), str):
                    args["arguments"] = json.dumps(args.get("arguments"))
                h_fix, _ = L.run_call(env0, call["name"], args)
                key = path[-1]
                if key == "summary" and g["name"] == "transfer_to_human_agents":
                    gs, as_ = "free_text", "free_text"
                else:
                    gs, _ = where2(gl[p], ctx, key)
                    as_, _ = ("missing", []) if p not in cl else where2(cl[p], ctx, key)
                items.append({"traj": r["traj"], "task": r["task"], "msg": w["msg"], "tool": w["tool"], "path": p,
                              "gold": gl[p], "agent": cl.get(p, "<missing>"), "db_relevant": h_fix != h_agent,
                              "gold_src": gs, "agent_src": as_, "branch": branch(gl[p], gs, as_)})
            print(r["traj"], w["tool"].split(":")[-1], len(diff), flush=True)
    rel = [x for x in items if x["db_relevant"]]
    out = {"n_writes": len({(x["traj"], x["msg"]) for x in items}), "n_leaves": len(items), "n_db_relevant": len(rel),
           "irrelevant_paths": dict(Counter(x["path"].split(".")[-1] for x in items if not x["db_relevant"])),
           "gold_src_relevant": dict(Counter(x["gold_src"] for x in rel)),
           "agent_src_relevant": dict(Counter(x["agent_src"] for x in rel)),
           "branch_leaves": dict(Counter(x["branch"] for x in rel)),
           "branch_traj": {b: len({x["traj"] for x in rel if x["branch"] == b}) for b in {x["branch"] for x in rel}},
           "branch_tasks": {b: len({x["task"] for x in rel if x["branch"] == b}) for b in {x["branch"] for x in rel}},
           "relevant_paths": dict(Counter(f"{x['tool'].split(':')[-1]}.{x['path'].split('.')[-1]}:{x['branch']}"
                                          for x in rel).most_common())}
    OUT.write_text(json.dumps({"summary": out, "items": items}, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
