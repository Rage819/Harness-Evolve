"""GPU acceptance of the v2 batch-1 builder (docs/tau3_edit_space_v2_draft.md, "编码分阶段 / 工作量重估").
One PBS job (MODE=branch, three arms on one vLLM), run after nsfix, never alongside it.

  python v2_accept.py prep      # build workspaces + branch-task / seed files under experiments/tau3-v2/accept
  python v2_accept.py check     # after the job: the three acceptance tests

Arms (faithful native-seeded branches, k = 1):
  Z  never-firing rule (wrapper + middleware loaded): the first executor request must equal the original request
     byte for byte (as scripts/tau3/nseed_check.py).
  I  before_model inject, fire once, no predicate: the first request must be original + exactly one appended user
     message starting with the harness-note header; everything before it byte-identical.
  G  old write_gate as a v2 rule, on A0 states whose original next action is a write: each gated write gets the block
     message as its tool result, and a resend of the same call executes (from the traces / tau2 records).
  K  P1's note rule with k = 1 (fires on the first KB_search result after a customer message): the note text is in
     that tool result (positive-control prereg, P1 acceptance).
  V  P5's derive rule (experiments/tau3-pc/edit_P5.json) on A0 states whose original next action is a write with a
     P5 field: every derive call returns parsable output for >= 1 sample, a pass leaves no trace in the tool result,
     a block carries the block header (positive-control prereg, P5 acceptance).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HE = HERE.parents[1]
sys.path.insert(0, str(HERE))
import native_seed as N  # noqa: E402
import v2_runtime as R  # noqa: E402

OUT = HE / "experiments/tau3-v2/accept"
NS = HE / "experiments/tau3-nativeseed"
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
NAME = os.environ.get("V2ACC_NAME", "v2acc")
ZI_TASKS = ["task_059__aa9f237d__w1__k0", "task_034__bdf636e3__A__k0", "task_056__8fca5843__A__k0",
            "task_034__bdf636e3__B__k0"]   # the nseed smoke set minus its two > 1 h branches
NOTE_TEXT = "Acceptance test note: no action needed."

EDITS = {
    "Z": {"form": "rule", "implementation": {
        "trigger": {"on": "before_tool_call", "tool": "KB_search", "args_match": {"query": "^NEVER_MATCHES_v2acc$"}},
        "action": {"type": "note", "message": "never"}, "delivery": "tool_result"}},
    "I": {"form": "rule", "implementation": {
        "trigger": {"on": "before_model", "fire": "once"},
        "action": {"type": "inject", "text": NOTE_TEXT}, "delivery": "harness_note"}},
    "G": {"form": "write_gate", "implementation": {
        "message": "[Not executed yet] This is the first {inner_tool} call in this conversation. Before it takes effect, "
                   "check it against the customer's request and the bank policy. If it is correct, send the same call "
                   "again to execute it."}},
}


P5_EDIT = json.load(open(HE / "experiments/tau3-pc/edit_P5.json"))
EDITS["V"] = P5_EDIT
EDITS["P"] = json.load(open(HE / "experiments/tau3-pc/edit_P1.json"))   # the real P1 rule (k = 35)
PC_RUN = HE / "experiments/tau3-pc/run"
EDITS["K"] = {"form": "rule", "implementation": {
    "trigger": {"on": "after_tool_result", "tool": "KB_search", "fire": "once",
                "state": [{"n_calls_since_user": {"tool": "KB_search", "op": ">=", "k": 1}}]},
    "action": {"type": "note", "message": NOTE_TEXT}, "delivery": "tool_result"}}


def _orig_sim(traj):
    p = N.ORIG / traj / "agent/tau2_simulation.json"
    return json.load(open(p)) if p.exists() else None


def pick_g(bt, n=3, fields=None):
    """A0 states whose original next agent action is a write (with one of `fields`, if given); shortest first."""
    cand = []
    for t in bt:
        h = len(t["initial_state"]["message_history"])
        key = "__".join(t["id"].split("__")[:2])
        s = _orig_sim(key)
        if s is None:
            continue
        nxt = next((m for m in s["messages"][h:] if m.get("role") == "assistant"), None)
        tcs = (nxt or {}).get("tool_calls") or []
        if tcs and R.is_write(tcs[0]["name"], tcs[0].get("arguments") or {}) and (
                not fields or any(f in R.call_fields(tcs[0]["name"], tcs[0].get("arguments") or {}) for f in fields)):
            cand.append((len(s["messages"]) - h, t["id"]))
    return [i for _, i in sorted(cand)[:n]]


def prep(_a):
    OUT.mkdir(parents=True, exist_ok=True)
    for arm, e in EDITS.items():
        (OUT / f"edit_{arm}.json").write_text(json.dumps(e, indent=1))
        subprocess.run([sys.executable, str(HERE / "make_v2_ws.py"), "build", str(OUT / f"edit_{arm}.json"),
                        str(OUT / f"ws_{arm}"), "--force"], check=True, stdout=subprocess.DEVNULL)
    sm_bt = {t["id"]: t for t in json.load(open(NS / "smoke/bt_SM.json"))}
    sm_seeds = json.load(open(NS / "smoke/seeds.json"))
    a0_bt = json.load(open(NS / "run/bt_A0.json"))
    a0_seeds = json.load(open(NS / "run/seeds_A0.json"))
    g_ids = pick_g(a0_bt)
    v_ids = pick_g(a0_bt, 3, P5_EDIT["implementation"]["action"]["fields"])
    # K (k = 1) and P (real P1) on P1 trigger states: the next original action is a KB_search (the first acceptance
    # run picked states where no KB_search followed, so K could not fire); three shortest prefixes, replicate k0
    p1 = [t for t in json.load(open(PC_RUN / "bt_P1.json")) if t["id"].endswith("__k0")]
    p1 = sorted(p1, key=lambda t: len(json.dumps(t["initial_state"]["message_history"])))[:3]
    p1_seeds = json.load(open(PC_RUN / "seeds_P1.json"))
    for arm in "KP":
        (OUT / f"bt_{arm}.json").write_text(json.dumps(p1))
        (OUT / f"seeds_{arm}.json").write_text(json.dumps({t["id"]: p1_seeds[t["id"]] for t in p1}))
    for arm in "ZI":
        (OUT / f"bt_{arm}.json").write_text(json.dumps([sm_bt[i] for i in ZI_TASKS]))
        (OUT / f"seeds_{arm}.json").write_text(json.dumps({i: sm_seeds[i] for i in ZI_TASKS}))
    a0 = {t["id"]: t for t in a0_bt}
    (OUT / "bt_G.json").write_text(json.dumps([a0[i] for i in g_ids]))
    (OUT / "seeds_G.json").write_text(json.dumps({i: a0_seeds[i] for i in g_ids}))
    (OUT / "bt_V.json").write_text(json.dumps([a0[i] for i in v_ids]))
    (OUT / "seeds_V.json").write_text(json.dumps({i: a0_seeds[i] for i in v_ids}))
    arms = " ".join(f"{a}:{(OUT / f'ws_{a}').relative_to(HE)}" for a in (os.environ.get("ACC_ARMS") or "ZIGKVP"))
    print("G states:", g_ids, "V states:", v_ids)
    print("qsub -N tau3_v2acc -l select=1:ngpus=2 -l walltime=4:00:00 -v \"PROFILE=qwen38-27b-bf16-tp2,MODE=branch,"
          f"NAME={NAME},ARMS={arms},BT_PREFIX={OUT}/bt,NSEED_Z={OUT}/seeds_Z.json,NSEED_I={OUT}/seeds_I.json,"
          f"NSEED_G={OUT}/seeds_G.json,NSEED_K={OUT}/seeds_K.json,NSEED_V={OUT}/seeds_V.json,NSEED_P={OUT}/seeds_P.json,CONC=2\" pbs/tau3_vllm.pbs")


def _requests(d):
    t = json.load(open(Path(d) / "agent/nexau_in_memory_tracer.json"))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    return [s["inputs"] for s in S]


def _orig_requests(tid):
    t = json.load(open(N.ORIG / "__".join(tid.split("__")[:2]) / "agent/nexau_in_memory_tracer.json"))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    return [s["inputs"] for s in S]


def _dirs(arm):
    for d in sorted(glob.glob(str(RUNS / f"{NAME}-{arm}/*/task_*"))):
        yield "__".join(Path(d).name.split("__")[:-1]), d


def _requests_out(d):
    """Tool calls the executor produced, one list per LLM call (trace outputs)."""
    t = json.load(open(Path(d) / "agent/nexau_in_memory_tracer.json"))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    out = []
    for s in S:
        tcs = (s.get("outputs") or {}).get("tool_calls") or []
        out.append([c for c in tcs if isinstance(c, dict)])
    return out


def _body(req):
    return [m for m in req["messages"] if m.get("role") != "system"]


def check(_a):
    res = {}
    for arm in "ZI":
        seeds = json.load(open(OUT / f"seeds_{arm}.json"))
        rows = []
        for tid, d in _dirs(arm):
            if not (Path(d) / "agent/nexau_in_memory_tracer.json").exists():
                rows.append({"task": tid, "no_agent_turn": True})
                continue
            f = _requests(d)[0]
            nat = seeds[tid]["native"]
            body = _body(f)
            if arm == "I":
                last = body[-1] if body else {}
                ok_note = last.get("role") == "user" and str(last.get("content", "")).startswith(R.NOTE_HEAD)
                n_notes = sum(1 for m in body if str(m.get("content", "")).startswith(R.NOTE_HEAD))
                body, f = body[:-1], dict(f, messages=[m for m in f["messages"] if m is not last])
            r = {"task": tid, "seed_is_prefix": body[:len(nat)] == nat}
            exact = next((o for o in _orig_requests(tid) if _body(o) == nat), None)
            if exact is not None and seeds[tid]["ends_with_tool"]:
                r["byte_identical"] = json.dumps(exact, sort_keys=True) == json.dumps(f, sort_keys=True)
            else:
                o = _orig_requests(tid)[0]
                r["system_tools_params_identical"] = all(o.get(k) == f.get(k) for k in set(o) | set(f)
                                                         if k != "messages") and o["messages"][0] == f["messages"][0]
            if arm == "I":
                r["note_last"] = ok_note
                r["n_notes_first_request"] = n_notes
                later = _requests(d)[1:]
                r["note_kept_in_later_requests"] = all(any(str(m.get("content", "")).startswith(R.NOTE_HEAD)
                                                           for m in q["messages"]) for q in later) if later else None
            rows.append(r)
        res[arm] = rows
    # G / K / P: the executor-side view (nexau trace): a blocked call never reaches tau2, and a note is appended to the
    # result the executor sees, not to tau2's record
    def trace_tool_texts(d):
        reqs = _requests(d)
        seen, out = set(), []
        for q in reqs:
            for m in q["messages"]:
                if m.get("role") == "tool" and m.get("tool_call_id") not in seen:
                    seen.add(m.get("tool_call_id"))
                    out.append((m.get("tool_call_id"), str(m.get("content"))))
        return reqs, out

    def events(d):
        log = Path(d) / "agent/nexau.txt"
        return [json.loads(l.split("[tau3-v2] ", 1)[1]) for l in open(log) if "[tau3-v2] " in l] if log.exists() else []
    g = []
    for tid, d in _dirs("G"):
        reqs, tt = trace_tool_texts(d)
        blocked = [(cid, t) for cid, t in tt if "Not executed yet" in t]
        resent = 0
        for cid, _ in blocked:
            call = next((tc for q in reqs for m in q["messages"] if m.get("role") == "assistant"
                         for tc in (m.get("tool_calls") or []) if tc.get("id") == cid), None)
            later = [tc for q in reqs for m in q["messages"] if m.get("role") == "assistant"
                     for tc in (m.get("tool_calls") or []) if call and tc.get("id") != cid
                     and (tc.get("function") or {}).get("arguments") == (call.get("function") or {}).get("arguments")]
            outs = [c for q in _requests_out(d) for c in q]
            resent += bool(later) or any((c.get("function") or {}).get("arguments") == (call or {}).get("function", {}).get("arguments")
                                         for c in outs)
        g.append({"task": tid, "fire_events": len(events(d)), "blocked_results": len(blocked), "resent_same_call": resent})
    res["G"] = g
    for arm, text in (("K", NOTE_TEXT), ("P", "knowledge-base searches since the customer's last message")):
        rows = []
        for tid, d in _dirs(arm):
            if not (Path(d) / "agent/nexau_in_memory_tracer.json").exists():
                rows.append({"task": tid, "no_agent_turn": True})
                continue
            reqs, tt = trace_tool_texts(d)
            new_kb = sum(1 for q in _requests_out(d) for c in q if (c.get("function") or {}).get("name") == "KB_search")
            rows.append({"task": tid, "fire_events": len(events(d)), "note_in_trace": sum(1 for _, t in tt if text in t),
                         "kb_calls_after_branch": new_kb})
        res[arm] = rows
    v = []
    for tid, d in _dirs("V"):
        log = Path(d) / "agent/nexau.txt"
        evs = [json.loads(l.split("[tau3-v2] ", 1)[1]) for l in open(log) if "[tau3-v2] " in l] if log.exists() else []
        dn = [e for e in evs if e.get("derive") == "done"]
        sims = [s for p in glob.glob(str(Path(d).parent / "tau2/results.json")) for s in json.load(open(p))["simulations"]
                if s["task_id"] == tid]
        tool_txt = [str(m.get("content")) for s in sims for m in s["messages"] if m.get("role") == "tool"]
        v.append({"task": tid, "derive_calls": len(dn), "all_unparsable": sum(1 for e in dn if e["unparsable"] == e["n"]),
                  "blocks": sum(1 for t in tool_txt if t.startswith(R.BLOCK_HEAD) or R.BLOCK_HEAD in t[:200]),
                  "majority_mismatch": sum(1 for e in dn if e["mismatch"] * 2 > e["n"]),
                  "errors": [e for e in evs if e.get("derive") in ("error", "skipped") or e.get("error")],
                  "harness_text_in_passed_results": sum(1 for t in tool_txt if "[Harness check" in t)})
    res["V"] = v
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "check"])
    a = ap.parse_args()
    {"prep": prep, "check": check}[a.cmd](a)
