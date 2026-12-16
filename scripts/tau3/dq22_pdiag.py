"""P diagnosis (frozen 11-20 22:41 table, H4 + DQ preregs) for the H4b T arm on S_ob failure states, C as reference,
plus the formal D0-vs-A0 key-action comparison (T executed open_bank call vs the A0 branch's regenerated call). CPU, $0.

Classes (mutually exclusive, in order), per T branch on an S_ob F state:
  untriggered : no "[Not executed yet] Pre-write check" gate message in the nexau trace
  D0 content  : gate's derived open_bank call does not match any gold open_bank action (strict on gold fields, which for
                open_bank = its DB effect: a new account with these fields); UNVERIFIED / no derived call counted here (sub-tag)
  D1 earlier  : the prefix already holds a WRONG write before the cut (DB-effect labels of the source run), or
                A0 = 0 and E+ = 0 on the state (k = 1 each)
  D2 not taken: first executed open_bank call after the gate differs from the derived call (or none executed)
  D3 taken, fail ; D4 taken, success
Outcomes: forkfix. Bootstrap: two-level task-clustered (ring_mechanism.boot2), 5,000 draws.
    .venv/bin/python scripts/tau3/dq22_pdiag.py -> experiments/tau3-DQ/dq22_pdiag.json
"""
import glob, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import ring_mechanism as RM
import exposure_mediation as EM
import annotate_failures as AF

RUNS = RM.RUNS
FF = HE / "experiments/tau3-forkfix"
ST = {s["state"]: s for s in json.load(open(HE / "experiments/tau3-H4/b/states.json"))["states"] if s["set"] == "ob"}
LABF = {"E1v2-h0-diag": "E1v2-h0-diag", "iteration_001": "loop-it1", "h0-evo-s301": "h0-evo-s301", "dq21-pool-s302-tp4": "dq21-pool-s302-tp4"}
GATE = "[Not executed yet] Pre-write check"


def ff(names):
    y, src = {}, {}
    for n in names:
        for l in open(FF / f"{n}.jsonl"):
            r = json.loads(l); k = r["task_id"].rsplit("__k", 1)[0]; y[k] = float(r["new"] >= 1); src[k] = n
    return y, src


def branch_dir(run, state):
    ds = [d for d in glob.glob(str(RUNS / run / f"*/{state}__k0__*")) if Path(d, "agent/tau2_simulation.json").exists()]
    return Path(sorted(ds)[-1]) if ds else None


def gold_ob(task):
    return [g for g in RM.TASKS[task]["evaluation_criteria"]["actions"] if (g.get("arguments") or {}).get("agent_tool_name") == RM.OB]


def inner_args(c):
    return EM.inner(c["name"], c["arguments"])[1] if c else {}


def derived_from_trace(d):
    """Return (kind, [derived arg dicts]). The derived text sits between 'derived this call:' and 'Compare it with your
    pending call'; it is either one JSON object, markdown holding one or more JSON objects, or UNVERIFIED text."""
    s = open(d / "agent/nexau_in_memory_tracer.json").read()
    i = s.find(GATE)
    if i < 0:
        return "untriggered", []
    seg = s[i:i + 6000].replace('\\"', '"').replace("\\n", " ")
    a = seg.find("derived this call:"); b = seg.find("Compare it with your pending call", a)
    body = seg[a + len("derived this call:"):b if b > 0 else a + 3000]
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", body):
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict) and ("account_class" in o or "account_type" in o):
                objs.append(o)
        except Exception:
            pass
    if objs:
        return ("derived" if body.strip().startswith("{") and len(objs) == 1 else "derived_markdown"), objs
    return ("unverified" if "UNVERIFIED" in body[:200] else "no_json"), []


def words_only(a, b):
    ta, tb = set(str(a).lower().split()), set(str(b).lower().split())
    return bool(ta ^ tb) and (ta ^ tb) <= {"account", "saver"}


def prefix_wrong(state):
    x = ST[state]; run = x["run"]
    lf = next((v for k, v in LABF.items() if k in run), None)
    if lf is None:
        return None
    if not hasattr(prefix_wrong, "cache"):
        prefix_wrong.cache = {}
    if lf not in prefix_wrong.cache:
        prefix_wrong.cache[lf] = {r["traj"]: r for r in json.load(open(HE / f"experiments/tau3-v2/labels_{lf}.json"))}
    L = prefix_wrong.cache[lf]
    r = next((v for k, v in L.items() if k.rstrip("/").endswith(Path(run).name)), None)
    if r is None:
        return None
    return any(c["label"] == "WRONG" and c["msg"] < int(x["cut"]) for c in r["calls"])


_SIMS = {}


def sim_from_results(run, state):
    if run not in _SIMS:
        _SIMS[run] = {}
        for p in glob.glob(str(RUNS / run / "*/tau2/results.json")):
            for sm in json.load(open(p))["simulations"]:
                _SIMS[run][sm["task_id"]] = sm
    return _SIMS[run].get(state + "__k0")


def exec_after_cut(d, state, sim=None):
    bs = sim if sim is not None else EM.sim_of(d); os_ = EM.sim_of(Path(ST[state]["run"]))
    n0 = len(RM.ob_calls(os_["messages"][:int(ST[state]["cut"])]))
    bc = RM.ob_calls(bs["messages"])
    return bc[n0] if len(bc) > n0 else None


def match_fields(a, g_args):
    keys = [k for k in g_args if k != "user_id"] + ["user_id"]
    return all(str(a.get(k, "")).strip() == str(g_args.get(k, "")).strip() for k in keys)


def main():
    YT, _ = ff(["h4b-T"]); YC, _ = ff(["h4b-C"])
    YA, srcA = ff(["dq22-A0", "dq22b-A0"]); YE, _ = ff(["dq22-Ep", "dq22b-Ep"])
    rows, cls_rows, audit = [], [], []
    for state, x in sorted(ST.items()):
        gold = gold_ob(x["task"]); g_args = [EM.inner(g["name"], g.get("arguments"))[1] for g in gold]
        dT = branch_dir("h4b-T", state); sA = sim_from_results(srcA[state], state)
        eT = exec_after_cut(dT, state) if dT else None
        eA = exec_after_cut(None, state, sim=sA) if sA else None
        if sA is None:
            raise SystemExit(f"A0 sim missing for {state}")
        okT = bool(eT) and AF.matches_gold(eT, gold); okA = bool(eA) and AF.matches_gold(eA, gold)
        rows.append(dict(task=x["task"], stratum="S" if x["ok"] else "F", t=int(okT), a=int(okA), noneT=int(eT is None), noneA=int(eA is None)))
        if x["ok"]:
            continue
        kind, der = derived_from_trace(dT)
        pw = prefix_wrong(state)
        if kind == "untriggered":
            c = "untriggered"
        elif not der or not any(match_fields(o, ga) for o in der for ga in g_args):
            c = "D0"
        elif pw or (YA.get(state) == 0 and YE.get(state) == 0):
            c = "D1"
        elif eT is None or not any(match_fields(inner_args(eT), o) for o in der):
            c = "D2"
        else:
            c = "D4" if YT.get(state) == 1 else "D3"
        sub = None
        if c == "D0":
            if not der:
                sub = kind
            else:
                gc = [ga.get("account_class") for ga in g_args]
                sub = "naming_only(Account/Saver)" if any(words_only(o.get("account_class"), g) for o in der for g in gc) else \
                      ("class_differs" if all(o.get("account_class") != g for o in der for g in gc) else "other_field")
                sub += "" if kind == "derived" else "|markdown"
        cls_rows.append(dict(task=x["task"], stratum="F", state=state, cls=c, sub=sub, y=YT.get(state), prefix_wrong=pw,
                             derived=der or kind, kind=kind, exec=inner_args(eT) if eT else None, gold=g_args))
    out = {"n_F_branches": len(cls_rows)}
    cnt = Counter(r["cls"] for r in cls_rows); out["counts"] = dict(cnt)
    fails = [r for r in cls_rows if r["y"] == 0]
    out["counts_failed_only"] = dict(Counter(r["cls"] for r in fails))
    out["D0_sub"] = dict(Counter(r["sub"] for r in cls_rows if r["cls"] == "D0"))
    out["share_CI_all_F"] = {c: RM.boot2(cls_rows, lambda r, c=c: int(r["cls"] == c)) for c in sorted(cnt)}
    out["share_CI_failed"] = {c: RM.boot2(fails, lambda r, c=c: int(r["cls"] == c)) for c in sorted(cnt)} if fails else {}
    top = max(out["counts_failed_only"].items(), key=lambda kv: kv[1]) if fails else None
    out["dominant_rule(>=40% of failed)"] = (top[0] if top and top[1] / len(fails) >= 0.40 else "mixed") if top else None
    out["prefix_wrong_any_F"] = sum(bool(r["prefix_wrong"]) for r in cls_rows)
    W = {"F": 25 / 33, "S": 8 / 33}
    out["key_action_T_vs_A0"] = {"diff_T_minus_A0": RM.boot2(rows, lambda r: r["t"] - r["a"], strata_w=W),
                                 "T_rate": RM.boot2(rows, lambda r: r["t"], strata_w=W), "A0_rate": RM.boot2(rows, lambda r: r["a"], strata_w=W),
                                 "by_stratum": {s: dict(n=sum(r["stratum"] == s for r in rows), T=round(float(np.mean([r["t"] for r in rows if r["stratum"] == s])), 3),
                                                        A0=round(float(np.mean([r["a"] for r in rows if r["stratum"] == s])), 3),
                                                        T_none=sum(r["noneT"] for r in rows if r["stratum"] == s),
                                                        A0_none=sum(r["noneA"] for r in rows if r["stratum"] == s)) for s in ("F", "S")}}
    out["rows"] = cls_rows
    rng = random.Random(20261121); out["audit10"] = rng.sample(cls_rows, 10)
    json.dump(out, open(HE / "experiments/tau3-DQ/dq22_pdiag.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "audit10")}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
