"""DQ v2 E+ (docs/tau3_DQ_prereg_draft.md): argument-replacement oracle at a commit point. Evaluation-only (uses gold).

When the agent issues a triggering write call, compute the gold actions not yet realized in the CURRENT database
(same rule as oracle_build.remaining), pick the remaining gold action with the same (inner) tool whose arguments overlap
most with the agent's, and replace the call's arguments with it before tau2 executes the call. No match -> the call
runs unchanged ("not replaced"). Every decision is logged (TAU3_ARG_REPLACE_LOG, jsonl).

Config (env TAU3_ARG_REPLACE, json): {"inner_tool": "open_bank_account_4821"}  or  {"first_gated_write": true}
  E+m: add "p": <prob>, optional "salt" (default "E+m|20261120"); see coin().
Used by bridge.py (live: database read from the toolkit behind the agent's tools) and by arg_replace_precheck.py
(offline: database rebuilt by replaying the recorded calls).
"""
import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tau3_labels as L  # noqa: E402
import v2_runtime as R  # noqa: E402

_GOLD = {}


def config():
    c = os.environ.get("TAU3_ARG_REPLACE")
    return json.loads(c) if c else None


def dump_db(db, tag="agent"):
    out = {}
    for tname, tbl in db.model_dump().items():
        if isinstance(tbl, dict) and "data" in tbl:
            rows = tbl["data"] or {}
        elif isinstance(tbl, dict):
            rows = tbl
        else:
            continue
        for k, v in rows.items():
            out[(tag, tname, k)] = json.dumps(v, sort_keys=True, default=str)
    return out


def gold_info(task, env_c):
    """Gold replay from the task's initial state WITHOUT its message_history (branch tasks carry the prefix there;
    replaying it would double-apply prefix writes, see fork_rescore.py)."""
    key = task["id"].split("__")[0]
    if key in _GOLD:
        return _GOLD[key]
    t = copy.deepcopy(task)
    t["initial_state"] = dict(t.get("initial_state") or {})
    t["initial_state"].pop("message_history", None)
    gold = (t.get("evaluation_criteria") or {}).get("actions") or []
    genv = L._env(t, env_c)
    touch, after = [], []
    for g in gold:
        b = L.dbdump(genv)
        L._apply(genv, g["name"], g.get("arguments") or {}, g.get("requestor", "assistant"))
        a = L.dbdump(genv)
        touch.append(L.diff(b, a))
        after.append(a)
    _GOLD[key] = (gold, touch, after)
    return _GOLD[key]


def remaining(P, gold, touch, after):
    rem = []
    for i, g in enumerate(gold):
        if not touch[i]:
            continue
        if not all(P.get(r) in {after[j].get(r) for j in range(i, len(gold))} for r in touch[i]):
            rem.append(g)
    return rem


def inner_args(name, args):
    if name in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        a = args.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except Exception:
                a = {}
        return a if isinstance(a, dict) else {}
    return args


def triggers(cfg, name, args, n_writes_before):
    if not cfg:
        return False
    if cfg.get("inner_tool"):
        # only the executing call, never unlock_discoverable_agent_tool / give_discoverable_user_tool for that tool
        return name in ("call_discoverable_agent_tool", "call_discoverable_user_tool") and \
            R.inner_tool(name, args) == cfg["inner_tool"]
    if cfg.get("first_gated_write"):
        return R.is_write(name, args) and n_writes_before == 0
    return False


def coin(cfg, key):
    """DQ v2 revision 1, E+m: replace only with probability p per state / run, decided by a fixed hash so it is
    reproducible: sha256("{key}|E+m|20261120") mapped to [0, 1) < p. No "p" in cfg -> always replace (plain E+).
    key: the branch task id (one state) or "{task_id}|{seed}" for a full run (bridge.py)."""
    if cfg.get("p") is None:
        return True
    import hashlib
    h = hashlib.sha256(f"{key}|{cfg.get('salt', 'E+m|20261120')}".encode()).hexdigest()
    return int(h, 16) / 16 ** 64 < float(cfg["p"])


def decide(name, args, P, task, env_c):
    """-> (new_args or None, record). new_args None means: run the call unchanged."""
    gold, touch, after = gold_info(task, env_c)
    rem = remaining(P, gold, touch, after)
    tool = R.inner_tool(name, args) or name
    mine = inner_args(name, args)
    cands = [g for g in rem if g.get("requestor", "assistant") == "assistant" and g["name"] == name
             and (R.inner_tool(g["name"], g.get("arguments") or {}) or g["name"]) == tool]
    rec = {"tool": tool, "n_remaining": len(rem), "n_candidates": len(cands), "orig": mine}
    if not cands:
        rec["replaced"] = False
        return None, rec
    def overlap(g):
        ga = inner_args(g["name"], g.get("arguments") or {})
        return sum(1 for k, v in ga.items() if mine.get(k) == v)
    best = max(cands, key=overlap)
    gold_inner = inner_args(best["name"], best.get("arguments") or {})
    # merge: gold fields override, fields the gold action does not specify keep the agent's value
    # (e.g. the suggested "arguments" of give_discoverable_user_tool, which the gold leaves out)
    new_inner = dict(mine)
    new_inner.update(gold_inner)
    rec["new"] = new_inner
    rec["replaced"] = True
    rec["changed"] = any(json.dumps(mine.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
                         for k, v in gold_inner.items())
    rec["changed_fields"] = sorted(k for k, v in gold_inner.items()
                                   if json.dumps(mine.get(k), sort_keys=True) != json.dumps(v, sort_keys=True))
    if name in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        new_args = dict(args)
        new_args["arguments"] = json.dumps(new_inner)
    else:
        new_args = dict(new_inner)
    return new_args, rec


def log(rec):
    p = os.environ.get("TAU3_ARG_REPLACE_LOG")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


# ---------------- DQ v2 E+w / E0 (hint at the commit point; evaluation only) ----------------
KB_DOCS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents")
_DOCS = []
HINT_HEAD = ("[Not executed yet] Before this action runs, here are knowledge-base passages relevant to it:\n\n")
HINT_TAIL = "\n\n(If you still want to do it, send the same call again.)"
HINT_CHARS = 1600


def _docs():
    if not _DOCS:
        for f in sorted(KB_DOCS.glob("*.json")):
            d = json.load(open(f))
            _DOCS.append(d)
    return _DOCS


_FOLLOW = (":", " —", " -", " at a glance", " specifications", " features", " (", " summary", " complete guide")
_PRI = ("specifications and requirements", "at a glance", "summary", "getting started", "complete guide", "who can open",
        "features")


def _class_docs(cls):
    """KB documents about exactly this product: the title (minus a leading 'Getting Started with') starts with the
    product name (with or without ' Account') followed by a delimiter, so 'Blue Account' does not match 'Light Blue'
    and 'Silver Plus' does not match 'Silver Plus Saver'. Specification / overview documents first."""
    c = str(cls or "").lower().strip()
    if not c:
        return []
    names = {c, c[:-8] if c.endswith(" account") else c + " account"}
    out = []
    for d in _docs():
        t = d["title"].lower()
        t = t[len("getting started with "):] if t.startswith("getting started with ") else t
        for n in names:
            if t.startswith(n) and (t == n or t[len(n):].startswith(_FOLLOW)):
                out.append(d)
                break
    def rank(d):
        t = d["title"].lower()
        return min([k for k, w in enumerate(_PRI) if w in t] or [len(_PRI)])
    return sorted(out, key=rank)


def _class_passages(cls, n_chars=HINT_CHARS):
    hits = _class_docs(cls)
    txt = "\n---\n".join(f"{d['title']}\n{d['content']}" for d in hits[:3])
    return txt[:n_chars]


def hint(cfg, name, args, P, task, env_c):
    """-> (text or None, record). mode "hint": passages for the product of the matching remaining gold action;
    mode "placebo": same frame and length, passages for a different product (deterministic per task)."""
    gold, touch, after = gold_info(task, env_c)
    rem = remaining(P, gold, touch, after)
    tool = R.inner_tool(name, args) or name
    mine = inner_args(name, args)
    cands = [g for g in rem if g.get("requestor", "assistant") == "assistant" and g["name"] == name
             and (R.inner_tool(g["name"], g.get("arguments") or {}) or g["name"]) == tool]
    rec = {"tool": tool, "mode": cfg.get("mode"), "n_candidates": len(cands)}
    if not cands:
        rec["hinted"] = False
        return None, rec
    best = max(cands, key=lambda g: sum(1 for k, v in inner_args(g["name"], g.get("arguments") or {}).items() if mine.get(k) == v))
    gcls = inner_args(best["name"], best.get("arguments") or {}).get("account_class")
    real = _class_passages(gcls)
    if cfg.get("mode") == "placebo":
        # placebo topics: products / topics that are NOT bank accounts, so the text cannot point to another account
        classes = sorted({d["title"].split(":")[0].strip() for d in _docs() if ":" in d["title"] and "_accounts_" not in d["id"]})
        others = [c for c in classes if gcls and c.lower() not in str(gcls).lower() and str(gcls).lower() not in c.lower()
                  and c.lower() != str(mine.get("account_class", "")).lower()]
        import hashlib
        k = int(hashlib.sha256(task["id"].split("__")[0].encode()).hexdigest(), 16) % max(1, len(others))
        body = _class_passages(others[k], n_chars=len(real) or HINT_CHARS) if others else ""
        rec["placebo_class"] = others[k] if others else None
    else:
        body = real
    rec.update(gold_class=gcls, hinted=bool(body), chars=len(body))
    if not body:
        return None, rec
    return HINT_HEAD + body + HINT_TAIL, rec
