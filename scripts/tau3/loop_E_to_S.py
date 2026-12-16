"""E -> next S (docs/loop_E_to_S_prereg.md): failure-type composition per arm on the T1/T2 branches."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotate_failures as AF  # noqa: E402
import t1_analyze as T  # noqa: E402

meta = {m["branch_id"]: m for m in json.load(open(T.OUT / "branch_meta.json"))}


def load(prefixes, arm):
    out = {}
    for pf in prefixes:
        for d in sorted(T.RUNS.glob(f"{pf}-{arm}/2026-*/task_*")):
            bid = "__".join(d.name.split("__")[:2])
            if bid in out or bid not in meta or not (d / "verifier/reward.txt").exists():
                continue
            s = json.loads((d / "agent/tau2_simulation.json").read_text())
            ri = s.get("reward_info") or {}
            gold = [x["action"] for x in (ri.get("action_checks") or [])]
            ok = (ri.get("reward") or 0) >= 1
            calls = [c for m in s["messages"] if m.get("role") == "assistant" for c in AF._calls(m)]
            writes = [c for c in calls if c.get("name") in AF.LOCKING_WRITES and not AF.is_read_call(c)
                      and c.get("name") != "log_verification"]
            wrong = [c for c in writes if not AF.matches_gold(c, gold)]
            gw = [g for g in gold if g.get("requestor", "assistant") == "assistant" and g["name"] in AF.LOCKING_WRITES
                  and g["name"] != "log_verification" and not AF.is_read_call(g)]
            missing = [g for g in gw if not any(AF.matches_gold(c, [g]) for c in writes)]
            if ok:
                ft = "success"
            elif any(c["name"] == "transfer_to_human_agents" for c in wrong):
                ft = "wrong_transfer"
            elif wrong:
                ft = "wrong_write"
            elif missing:
                ft = "omission"
            else:
                ft = "other"
            tr = json.loads((d / "agent/nexau_in_memory_tracer.cleaned.json").read_text())
            tc = T.trace_calls(tr)
            gated = [c for c in tc if T.is_gated(c) and "[Not executed" in c["out"]]
            executed = [c for c in tc if T.is_gated(c) and "[Not executed" not in c["out"] and "[Locked]" not in c["out"]]
            abandoned = any(not any(T.key(e["name"], e["arguments"]) == T.key(g["name"], g["arguments"]) for e in executed)
                            for g in gated)
            out[bid] = {"ok": ok, "ftype": ft, "abandoned_after_gate": abandoned,
                        "max_steps": s.get("termination_reason") == "max_steps"}
    return out


def tv(a, b):
    ks = set(a) | set(b)
    na, nb = sum(a.values()) or 1, sum(b.values()) or 1
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in ks)


def summarize(E, base, arm, common):
    fail_b = Counter(E[base][b]["ftype"] for b in common if not E[base][b]["ok"])
    fail_e = Counter(E[arm][b]["ftype"] for b in common if not E[arm][b]["ok"])
    induced = [b for b in common if E[base][b]["ok"] and not E[arm][b]["ok"]]
    ind = Counter(E[arm][b]["ftype"] for b in induced)
    ind_omit = sum(E[arm][b]["ftype"] == "omission" or E[arm][b]["abandoned_after_gate"] for b in induced)
    base_omit = sum(v for k, v in fail_b.items() if k == "omission") / max(1, sum(fail_b.values()))
    return {"n": len(common), "fail_types_base": dict(fail_b), "fail_types_edit": dict(fail_e),
            "TV_edit_vs_base": round(tv(fail_b, fail_e), 3), "edit_induced_n": len(induced),
            "edit_induced_types": dict(ind),
            "edit_induced_omission_or_abandon": round(ind_omit / len(induced), 3) if induced else None,
            "base_failure_omission_share": round(base_omit, 3),
            "abandon_after_gate_among_edit_failures": round(np.mean([E[arm][b]["abandoned_after_gate"]
                                                                     for b in common if not E[arm][b]["ok"]]), 3)}


def main():
    res = {}
    T1 = {a: load(["T1", "T1b"], a) for a in ("h0", "K0")}
    c1 = sorted(set(T1["h0"]) & set(T1["K0"]))
    res["T1_K0"] = summarize(T1, "h0", "K0", c1)
    T2 = {a: load(["T2"], a) for a in ("h0", "K0", "NOTE")}
    c2 = sorted(set(T2["h0"]) & set(T2["K0"]) & set(T2["NOTE"]))
    res["T2_K0"] = summarize(T2, "h0", "K0", c2)
    res["T2_NOTE"] = summarize(T2, "h0", "NOTE", c2)
    # noise baseline: h0 (T1, BF16) vs h0 (T2, INT4) on the same branches
    cb = sorted(set(T1["h0"]) & set(T2["h0"]))
    fa = Counter(T1["h0"][b]["ftype"] for b in cb if not T1["h0"][b]["ok"])
    fb = Counter(T2["h0"][b]["ftype"] for b in cb if not T2["h0"][b]["ok"])
    res["noise_TV_h0_T1_vs_T2"] = round(tv(fa, fb), 3)
    res["h0_T1_fail_types"], res["h0_T2_fail_types"] = dict(fa), dict(fb)
    out = T.OUT / "loop_E_to_S.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
