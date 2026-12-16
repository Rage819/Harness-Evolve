"""Training-only v9 loop. See README.md for the paired design and delivery rule."""
import copy
import hashlib
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
sys.path.insert(0, str(X))
sys.dont_write_bytecode = True

import interventions as V9
import graph as G  # noqa: E402
import proposer as P  # noqa: E402
import relations as R  # noqa: E402
import benches as BX  # noqa: E402  [v7]
import classes as CL  # noqa: E402  [v8]
import semantic as SM  # noqa: E402  [v8]
import ahe_debug as AD  # noqa: E402  [v8.3]
import ahe_propose as AP  # noqa: E402  [v8.3 FINAL3]
import units as UN  # noqa: E402  [v8.3 FINAL3]
import causal_rel as CR  # noqa: E402  [v8.3 FINAL4]
from adapters import base as AB  # noqa: E402
from haiku import CapReached, Haiku, jl, wj  # noqa: E402

AGENT_T3, AGENT_AW = BX.AGENT_T3, BX.AGENT_AW   # [v7] per-benchmark: benches.py
ROUND_STAGES = ["build", "rows", "graphs", "analyse", "propose"]


# ------------------------------------------------------------------ config / paths
def validate_protocol(c):
    names = {"appworld": "aw_hf_v9", "tau3": "t3_v9", "swe": "swe_rb_v9"}
    name = names[c["bench"]]
    if c["name"] != name or c["out"] != X / "runs" / name:
        raise ValueError("refusing non-v9 output")
    if c["split"] != "evolution" or c["final"]["enabled"] or c.get("dry"):
        raise ValueError("v9 is evolution-only")
    if c["train_k"] != 2 or c["rounds"] != 6:
        raise ValueError("v9 requires 6 x 2")
    proto = c["policy"]
    if proto.get("revision") != "feedback-only-v3":
        raise ValueError("incompatible policy revision")
    if not all(0 < proto[k] <= 1 for k in ("margin", "alpha", "coverage")):
        raise ValueError("invalid paired decision parameters")
    if not AP.enabled(c) or not AD.enabled(c):
        raise ValueError("v9 requires both AHE stages")


def load_config(path) -> dict:
    c = json.loads(Path(path).read_text())
    c["out"] = (HE / c["out_dir"]).resolve()
    c["cfg_path"] = str(Path(path).resolve())
    for k in ("rounds", "train_k", "seed_base", "assign_seed", "haiku", "usersim", "final"):
        assert k in c, f"config misses {k}"
    assert c["haiku"]["total_cap"] <= 6.5, "total API cap must stay <= $6.5 (budget cap 12-12: AW 6.5)"
    validate_protocol(c)
    stamp = c["out"] / "protocol.sha256"
    digest = hashlib.sha256(json.dumps({k: v for k, v in c.items() if k not in ("cfg_path", "out")},
                                        sort_keys=True).encode()).hexdigest()
    if stamp.exists() and stamp.read_text().strip() != digest:
        raise ValueError("configuration drift in existing v9 run")
    BX.get(c)["setup"](c)   # [v7] vocabulary registration of the benchmark (vocab.register)
    c["protocol_digest"] = digest
    return c


def rdir(c, i) -> Path:
    return c["out"] / f"round_{i:02d}"


def done(c, i, stage) -> bool:
    return (c["out"] / "final" / f".done_{stage}").exists() if i is None else (rdir(c, i) / f".done_{stage}").exists()


def mark(c, i, stage, summary) -> None:
    p = (c["out"] / "final" if i is None else rdir(c, i)) / f".done_{stage}"
    wj(p, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **summary})


def state(c) -> dict:
    return jl(c["out"] / "state.json", {"edits": [], "rounds": {}})


def save_state(c, s) -> None:
    wj(c["out"] / "state.json", s)


def is_dry(c) -> bool:
    return bool(c.get("dry"))


def adapter(c):
    return AB.get(c.get("bench", "tau3"))


def bench(c):   # [v7] the benchmark's runner (task_num / row_seed / usersim / run-row): benches.py
    import importlib
    return importlib.import_module(BX.get(c)["runner"])


def wsmod(c):   # [v7] the benchmark's workspace builder (build / top_tools): benches.py
    import importlib
    # [v8.3 FINAL3] wrapped: ON AHE-proposer units are applied after the module's build (units.UnitWS); without units
    # build() is exactly the module's build
    return UN.UnitWS(importlib.import_module(BX.get(c)["workspace"]), BX.name_of(c))


def attach_causal(c, s, i):
    """Keep evaluated edits immutable. A changed causal statement starts a new rule lineage entry."""
    store = CR.jl(CR.store_path(c), {})
    reg = jl(c["out"] / "semantic" / "classes.json", {"classes": {}})
    stmts = {**jl(c["out"] / "semantic" / "statements.json", {}),
             **jl(c["out"] / "semantic" / "rel_statements.json", {})}
    replacements = {}
    for e in list(s["edits"]):
        if not e.get("auto") or e["kind"] != "situ" or e["status"] not in ("active", "inherited"):
            continue
        g = e["target"]
        entry = store.get(g) or {}
        rel = entry.get("relation")
        if not rel or rel == (e.get("causal") or {}).get("relation"):
            continue
        if e["status"] == "inherited":
            old = e
            old_id = old["eid"]
            new_id = f"SR{len(s['edits'])+1:03d}"
            e = {k: copy.deepcopy(old[k]) for k in ("kind", "target", "tool", "why", "auto", "vehicle",
                                                     "wtypes", "except_wtypes", "phi", "depends_on") if k in old}
            e.update(eid=new_id, round=i, status="inherited", rounds=[], effects={}, supersedes=old_id)
            s["edits"].append(e)
            old.update(status="superseded", superseded_by=new_id)
            s["relations"][g].setdefault("edits", []).append(new_id)
            replacements[old_id] = new_id
        members = reg["classes"].get(g.split("/")[0], {}).get("members", [])
        e["causal"] = {"relation": rel, "version": entry["version"],
                       "evidence": CR.evidence(g, members, stmts)}
        e["text"] = CR.one_sentence(rel)
        s["relations"][g]["scope"]["q"] = e["text"]
    for e in V9.inherited(s):
        if e.get("depends_on"):
            e["depends_on"] = [replacements.get(dep, dep) for dep in e["depends_on"]]
    return replacements


def rendered_rules(s) -> dict:
    """[v8.3 FINAL4] eid -> the text the plugin shows for each active / delivered situational edit (paper log)."""
    out = {}
    for e in s.get("edits") or []:
        if e.get("kind") == "situ" and e.get("status") in ("active", "inherited"):
            out[e["eid"]] = CR.render_plugin(e["causal"]) if e.get("causal") else (e.get("text") or "")
    return out


def stages_of(c, i) -> list:
    return ROUND_STAGES[:-1] + ["deliver"] if i == c["rounds"] - 1 else ROUND_STAGES


def tsv_rows(p: Path) -> list:
    out = []
    for line in p.read_text().splitlines() if p.exists() else []:
        f = line.split("\t")
        if len(f) >= 6 and f[4]:
            out.append({"arm": f[0], "task": f[1], "ws": f[2], "dir": Path(f[3]), "k": int(f[4]), "seed": int(f[5])})
    return out


def runs_left(p: Path) -> int:
    return sum(r["k"] for r in tsv_rows(p) if not (r["dir"] / "done").exists())


def where(c) -> dict:
    for i in range(c["rounds"]):
        for st in stages_of(c, i):
            if not done(c, i, st):
                if st == "rows" and not is_dry(c):
                    t = rdir(c, i) / "rows.tsv"
                    return {"all_done": False, "round": i, "stage": st, "barrier": True, "rows": [str(t)],
                            "runs_left": runs_left(t), "external": False}
                return {"all_done": False, "round": i, "stage": st, "barrier": False, "external": False}
    return {"all_done": True, "external": False}


# ------------------------------------------------------------------ records
def all_records(c, upto: int) -> list:
    out = []
    for i in range(upto + 1):
        p = rdir(c, i) / "graphs.jsonl.gz"
        if p.exists():
            out += G.load(p)
    return out


def rule_stats(analysis: dict | None, rid: str) -> dict:
    if not analysis or rid not in analysis["relations"]:
        return {}
    r = analysis["relations"][rid]
    s = r["stats"]
    return {"fail_true": s["fail_true"], "fail_false": s["fail_false"], "success": r.get("success") or ""}


def augment(c, recs: list, s: dict) -> list:
    """Data-driven source features (discover.py): feature set = this round's discover result + every feature a
    relation has ever been targeted with (s["feats_used"], kept forever at the same key / label rung, review 12-10);
    discover.apply writes preds["lacks:<key>:<label>"] into the action slots of ALL records in place. Returns the
    set (stored in relations.json; its minimal form goes into the plugin spec)."""
    import discover
    feats = list(discover.discover(recs, c.get("discover")) or [])
    have = {(f["wtype"], f["key"], f["label"]) for f in feats}
    for f in s.get("feats_used") or []:
        if (f["wtype"], f["key"], f["label"]) not in have:
            feats.append({**f, "kept": "used by a relation"})
            have.add((f["wtype"], f["key"], f["label"]))
    discover.apply(recs, feats)
    return feats


def mark_used(s: dict, rid: str) -> None:
    """A lacks:* relation was targeted: keep its feature(s) for the rest of the run."""
    p, w, _c = rid.split("|")
    base = R.split_pred(p)[0]   # [v7 review 2] composite "lacks:k:l@ctx" / "!lacks:..." -> its base feature
    if not base.startswith("lacks:"):
        return
    _, key, label = base.split(":", 2)
    used = s.setdefault("feats_used", [])
    for f in s.get("src_feats") or []:
        if f["key"] == key and f["label"] == label and w in ("*", f["wtype"]) and \
                not any((u["wtype"], u["key"], u["label"]) == (f["wtype"], key, label) for u in used):
            used.append({"wtype": f["wtype"], "key": key, "label": label})


def run_spec(c, A, s=None) -> dict:
    """Plugin spec = adapter spec + src_feats of the last analysis, so test-time predicates match training."""
    import discover
    s = s if s is not None else state(c)
    return {**A.spec(), "src_feats": discover.spec_feats(s.get("src_feats") or [])}


def runtime_of(A, spec, preds=()) -> list:
    from core import CORE
    extra = list(A.runtime_extra()) if hasattr(A, "runtime_extra") else []   # [aw 12-10] ctx_* + episode predicates
    base = list(CORE.runtime_preds(spec)) + [p for p in extra if p not in CORE.runtime_preds(spec)] \
        + sorted({p for p in preds if str(p).startswith("lacks:") and "@" not in p})
    # 12-10: composite predicates ("!b", "b@ctx_*") are runtime-checkable when their parts are (relations.eval_pred)
    return base + sorted({p for p in preds if p not in base and R.runtime_ok(str(p), set(base))})


def row_seed(base: int, rnd: int, task_num: int, j: int) -> int:
    """tau2 --seed of row j (one on-set group) of a task in round rnd; distinct for every (round, task, group), so
    runs of different groups never share trial seeds (bench_t3.row_seed allows only 10 blocks per task)."""
    assert 0 <= j < 100 and 0 <= rnd < 10 and 0 <= task_num < 1000
    return int(base) + rnd * 100_000 + task_num * 100 + j


def check_mw(c):   # [v7] the benchmark's pinned plugin (benches.py; = its guard's PINNED_SHA)
    import hashlib
    b = BX.get(c)
    assert hashlib.sha256((X / b["plugin"]).read_bytes()).hexdigest() == b["mw_sha"], "middleware not the pinned copy"


def build_candidate(c, s, edits):
    ids = sorted(e["eid"] for e in edits)
    ws = wsmod(c).build(c["out"] / "ws", edits, run_spec(c, adapter(c), s), {},
                        {"on_edits": ids, "version": V9.version_id(ids)}, c["max_vetoes"])
    units = jl(ws / "v6_units.json", {})
    expected = sorted(e["eid"] for e in edits if e["kind"] == "unit")
    if units.get("dropped") or sorted(units.get("applied", [])) != expected:
        raise ValueError(f"{ws.name}: invalid unit composition, dropped IDs "
                         f"{[d['eid'] for d in units.get('dropped', [])]}")
    return ws


def verify_snapshot(c, snap):
    ws = Path(snap["ws"])
    if ws.resolve().parent != c["out"] / "ws" or not ws.is_dir():
        raise ValueError("invalid snapshot path")
    files = wsmod(c).tree_hashes(ws)
    digest = "v" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    if digest != ws.name or jl(ws / "v6_meta.json")["on_edits"] != snap["ids"]:
        raise ValueError(f"snapshot changed: {ws.name}")
    return ws


def candidate_set(c, s, i, tasks, prepared=None):
    """Construct each distinct next-round workspace once, before committing offspring."""
    V9.rank_rules(s, i)
    edits = V9.inherited(s)
    ref, plan = V9.plan(tasks, s, i, c)
    snapshots = {}
    for removed in sorted({()} | {tuple(row["removed"]) for row in plan.values()}):
        chosen = [e for e in edits if e["eid"] not in removed]
        ids = sorted(e["eid"] for e in chosen)
        key = V9.version_id(ids)
        if prepared is None:
            ws = build_candidate(c, s, chosen)
            snap = {"ws": str(ws), "ids": ids}
        else:
            snap = prepared[key]
            if snap["ids"] != ids:
                raise ValueError("prepared candidate differs from frozen edit set")
        verify_snapshot(c, snap)
        snapshots[key] = snap
    return ref, plan, snapshots


def st_build(c, i):
    check_mw(c)
    if "protocol_digest" in c:
        stamp = c["out"] / "protocol.sha256"
        if not stamp.exists():
            if i or (c["out"] / "state.json").exists():
                raise ValueError("missing protocol stamp")
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(c["protocol_digest"] + "\n")
    s = state(c)
    tasks = sorted(adapter(c).tasks("evolution"))
    if len(set(tasks)) != len(tasks) or len(tasks) != c["n_tasks"]:
        raise ValueError("unexpected evolution pool")
    B = bench(c)
    prepared = s["rounds"].get(str(i-1), {}).get("prepared")
    ref, plan, menu = candidate_set(c, s, i, tasks, prepared)
    edits = V9.inherited(s)
    ids = sorted(e["eid"] for e in edits)
    for e in edits:
        if i not in e["rounds"]:
            e["rounds"].append(i)
    full = Path(menu[V9.version_id(ids)]["ws"])
    snap = {"ws": str(full), "ids": ids, "edits": copy.deepcopy(edits), "src_feats": s.get("src_feats", [])}
    verify_snapshot(c, snap)
    ws_cache = {(): full}
    if ref is not None:
        ws_cache[()] = verify_snapshot(c, s["rounds"][str(ref)]["snapshot"])
    rows, assignments = [], {}
    for t, spec in plan.items():
        removed = tuple(spec["removed"])
        if removed not in ws_cache:
            ws_cache[removed] = Path(menu[V9.version_id(set(ids) - set(removed))]["ws"])
        for slot in range(2):
            is_full = slot == spec["slot"]
            ws = full if is_full else ws_cache[removed]
            d = rdir(c, i) / "rows" / t / f"g{slot}"
            assignments[str(d)] = {"role": "full" if is_full else spec["control"],
                                   "removed": [] if is_full else list(removed),
                                   "on_edits": jl(ws / "v6_meta.json")["on_edits"], "version": ws.name}
            rows.append([ws.name, t, str(ws), str(d), 1, row_seed(c["seed_base"], i, B.task_num(t), slot)])
    if len({row[-1] for row in rows}) != len(rows):
        raise ValueError("duplicate row seeds")
    s["rounds"][str(i)] = {"snapshot": snap, "plan": plan, "reference": ref, "base": ids,
                            "rows": rows, "assignments": assignments}
    save_state(c, s)
    wj(rdir(c, i) / "assign.json", {"rows": assignments, "reference": ref, "full": full.name})
    (rdir(c, i) / "rows.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))
    mark(c, i, "build", {"tasks": len(tasks), "runs": len(rows), "full": full.name, "reference": ref})


def st_rows(c, i):
    if is_dry(c):
        mark(c, i, "rows", {"dry": True})
        return
    left = runs_left(rdir(c, i) / "rows.tsv")
    assert left == 0, f"round {i}: {left} GPU runs not finished (run_rows.sh first)"
    mark(c, i, "rows", {"runs_left": 0})


def st_graphs(c, i):
    A = adapter(c)
    asg = jl(rdir(c, i) / "assign.json")
    frozen = state(c)["rounds"][str(i)]
    rows = tsv_rows(rdir(c, i) / "rows.tsv")
    actual = [[r["arm"],r["task"],r["ws"],str(r["dir"]),r["k"],r["seed"]] for r in rows]
    if actual != frozen["rows"] or asg != {"rows": frozen["assignments"], "reference": frozen["reference"],
                                           "full": Path(frozen["snapshot"]["ws"]).name}:
        raise ValueError("assignments or rows differ from frozen plan")
    recs, errs, verified = [], [], set()
    for r in rows:
        assignment = asg["rows"][str(r["dir"])]
        if r["ws"] not in verified:
            verify_snapshot(c, {"ws": r["ws"], "ids": assignment["on_edits"]})
            verified.add(r["ws"])
        observed = jl(r["dir"] / "row.json", {})
        if any(observed.get(k) != r[k] for k in ("arm", "ws", "task", "seed", "k")):
            raise ValueError(f"runner assignment mismatch: {r['dir']}")
        trials = A.trials(r["dir"] / "jobs")
        for t in trials:
            try:
                g = G.build(A, t, rnd=i)
            except Exception as e:  # noqa: BLE001
                errs.append({"trial": str(t), "error": f"{type(e).__name__}: {e}"})
                continue
            assert g["task"] == r["task"], (g["task"], r["task"])
            if (g.get("version") != V9.version_id(assignment["on_edits"])
                    or g.get("on_edits") != assignment["on_edits"]):
                raise ValueError("trial metadata differs from assignment")
            g["edit_version"] = g["version"]
            g.update(assignment)
            if g["version"] != r["arm"]:
                raise ValueError("row workspace mismatch")
            g["round"] = i
            recs.append(g)
    G.save(recs, rdir(c, i) / "graphs.jsonl.gz")
    cov = G.coverage(recs)
    cov["build_errors"] = errs[:20]
    wj(rdir(c, i) / "coverage.json", cov)
    # Keep the stage open on missing data. No diagnosis or proposer calls on an incomplete round.
    try:
        score, _ = V9.observations(state(c), recs, i, c)
    except V9.IncompleteRound as ex:
        cov["incomplete"] = str(ex)
        have = {(r["task"], r["role"]) for r in recs if V9.graded(r)}
        cov["missing"] = [str(row["dir"]) for row in tsv_rows(rdir(c, i) / "rows.tsv")
                          if (row["task"], asg["rows"][str(row["dir"])]["role"]) not in have]
        wj(rdir(c, i) / "coverage.json", cov)
        raise
    graded = [x for x in recs if V9.graded(x)]
    mark(c, i, "graphs", {"runs": len(recs), "graded": len(graded), "errors": len(errs),
                          "pass_rate": score["rate"], "graded_full": score["n"]})


def st_analyse(c, i):
    s = state(c)
    recs = all_records(c, i)
    s["src_feats"] = augment(c, recs, s)   # before relations.analyse (coordinator 12-10)
    an = R.analyse(recs, c.get("relations", R.DEFAULTS))
    an["src_feats"] = s["src_feats"]
    log = V9.assess(s, recs, i, c)
    lay, reg, st_ = semantic_stage(c, i, recs, an)
    effects = defaultdict(Counter)
    for st in st_.values():
        for eid, v in (st.get("rule_effects") or {}).items():
            effects[eid][v] += 1
    for e in s["edits"]:
        e["effects"] = dict(effects[e["eid"]])
    wj(rdir(c, i) / "classes.json", {"summary": SM.summary(lay), "classes": lay})
    wj(rdir(c, i) / "relations.json", an)
    rnd = s["rounds"][str(i)]
    report = {"score": rnd["score"], "contrasts": log, "decision": rnd.get("decision")}
    wj(rdir(c, i) / "interventions.json", report)
    save_state(c, s)
    mark(c, i, "analyse", report)


def haiku_of(c):
    B = bench(c)
    return Haiku(c, dry=is_dry(c), other_spent=lambda: B.usersim(c["out"])["loop"]["usd"])


def pred_desc(c) -> dict:
    d = dict(P.PRED_DESC_AW if BX.name_of(c) == "appworld" else P.PRED_DESC)
    d["lacks"] = P.LACKS_DESC
    d["no_read"] = "no information of this object type was looked up before the write"
    return d


def semantic_stage(c, i, recs, an):
    """[v8] statements for every failed run so far (cached), relation statements for this round's mids, grouping of
    every statement not in a class yet; returns (layering, registry, all statements)."""
    hk = haiku_of(c)
    agent = BX.get(c)["agent"]
    if AD.enabled(c):   # [v8.3] AHE's debugger (+ plugin section) first; its statements are cached in statements.json
        dbg = AD.run_debugger(c, i, [r for r in recs if r.get("round") == i], hk, is_dry(c))
        cnt = AD.debugger_statements(c, i, recs, dbg, hk, agent, is_dry(c))
        print(f"[v8.3] r{i} debugger: {dbg['n_selected']}/{dbg['n_tasks_round']} tasks analysed "
              f"({dbg['n_cached']} cached, {dbg['n_adb_error']} adb errors); statements from the JSON block "
              f"{cnt['from_block']}/{cnt['traces_needed']}, fallback rate {cnt['fallback_rate']:.0%}", flush=True)
    st_ = SM.statements(c, i, recs, hk, agent, is_dry(c), threads=int(c.get("semantic", {}).get("threads", 6)))
    st_ = {**st_, **SM.relation_statements(an, recs, pred_desc(c))}
    rs = jl(c["out"] / "semantic" / "rel_statements.json", {})
    rs.update({k: v for k, v in st_.items() if k.startswith("R:")})
    wj(c["out"] / "semantic" / "rel_statements.json", rs)
    st_ = {**st_, **rs}
    reg = SM.group(c, i, st_, hk, agent, is_dry(c))
    return SM.layered(reg, st_), reg, st_


class ProposerFailure(RuntimeError):
    pass


def st_propose(c, i):
    # A relay may resume between saving the offspring and writing the done marker.
    if not state(c)["rounds"][str(i)].get("offspring_saved"):
        try:
            _st_propose(c, i)
        except Exception as ex:
            # A rejected proposal must never be served as a successful cache hit on relay retry.
            cache = AP.priv_of(c) / f"propose_r{i:02d}.json"
            proposal = jl(cache, {})
            if proposal.get("ok"):
                wj(cache, dict(proposal, ok=False, reason=str(ex)))
            if not isinstance(ex, ProposerFailure):
                wj(rdir(c, i) / "proposer_error.json", {"reason": str(ex)})
            raise
    s = state(c)
    reg = jl(c["out"] / "semantic" / "classes.json", {"classes": {}, "member_of": {}})
    st_ = {**jl(c["out"] / "semantic" / "statements.json", {}), **jl(c["out"] / "semantic" / "rel_statements.json", {})}
    lay = SM.layered(reg, st_) if reg.get("classes") else {}
    gr = CR.graph_relations(c, i, s, reg, st_, lay)
    wj(rdir(c, i) / "rendered_rules.json", rendered_rules(s))
    report = jl(rdir(c, i) / "propose.json")
    mark(c, i, "propose", {"memory": gr["stats"], "accepted": len(report["accepted"]),
                           "proposer": report["proposer"]})


def _st_propose(c, i):
    A = adapter(c)
    s = state(c)
    an = jl(rdir(c, i) / "relations.json")
    recs = G.load(rdir(c, i) / "graphs.jsonl.gz")
    augment(c, recs, s)
    runtime = runtime_of(A, run_spec(c, A, s), {r["pred"] for r in an["relations"].values()})
    rels = s.setdefault("relations", {})
    reg = jl(c["out"] / "semantic" / "classes.json", {"classes": {}, "member_of": {}})
    st_ = {**jl(c["out"] / "semantic" / "statements.json", {}), **jl(c["out"] / "semantic" / "rel_statements.json", {})}
    lay = SM.layered(reg, st_)
    hk = haiku_of(c)
    agent = BX.get(c)["agent"]

    def qfun(g, info):
        ms = reg["classes"].get(g.split("/")[0], {}).get("members") or []
        # [v8.3 FINAL4] the class node stores an explicit causal relation (causal_rel.get: generated once, cached,
        # refreshed when contradicted); q_g = its one-sentence form; no valid relation -> the v8 sentence
        rel = CR.get(c, i, g, info, st_, ms, hk, agent, is_dry(c), task_ids=A.tasks(c.get("split", "evolution")))
        return CR.one_sentence(rel) if rel else SM.qtext(c, i, g, info, st_, ms, hk, agent, is_dry(c))
    new_auto = CL.schedule(s, lay, an, runtime, i, qfun, lambda rid: rule_stats(an, rid),
                           {**CL.PARAMS, "max_active": c["max_active"]})
    for e in new_auto:
        for f in rels[e["target"]]["scope"]["phi"]:
            mark_used(s, "|".join(f))
    # [v8.3 FINAL4] every upper / mid class node stores its relation (cached; cap-bounded, never stops the loop)
    fill = CR.fill_all(c, i, lay, reg, st_, hk, agent, is_dry(c), task_ids=A.tasks(c.get("split", "evolution")))
    wj(rdir(c, i) / "causal_relations_fill.json", fill)
    # The score, git parent and archived workspace must describe the same measured version.
    cur = verify_snapshot(c, s["rounds"][str(i)]["snapshot"])
    allowed = {g for g, row in lay.items() if row["layer"] in ("upper", "mid") and row["scope"]["W"]}
    res = AP.propose_round(c, i, recs_round=[r for r in recs if r.get("round") == i], state=s, stmts=st_, reg=reg,
                           classes=set(allowed), cur_ws=cur, task_ids=A.tasks(c.get("split", "evolution")), hk=hk,
                           dry=is_dry(c))
    if not res.get("ok"):
        wj(rdir(c, i) / "proposer_error.json", {"reason": res.get("reason")})
        raise ProposerFailure("AHE proposer failed; see proposer_error.json")
    n0, acc = len(s["edits"]), []
    for u in res["units"]:
        eid = f"E{n0 + len(acc) + 1:03d}"
        g = u["target"] if u["target"] != "none" else f"U:{eid}"
        acc.append({"eid": eid, "kind": "unit", "target": g, "tool": None, "text": u["text"], "patch": u["patch"],
                    "files": u["files"], "chg_ids": u["chg_ids"],
                    "depends_on": u.get("depends_on", []), "predicted_fixes": u.get("predicted_fixes") or [],
                    "n_hunks": u["n_hunks"], "added_lines": u["added_lines"], "source": "ahe_proposer",
                    "ahe_iteration": res["iteration"], "round": i, "status": "active", "rounds": []})
    for ru in res["rules"]:
        g = ru["target"]
        W_ = set(((lay.get(g) or {}).get("scope") or (rels.get(g) or {}).get("scope") or {}).get("W") or [])
        acc.append({"eid": f"E{n0 + len(acc) + 1:03d}", "kind": "check", "target": g, "tool": None,
                    "wtype": ru.get("wtype") if ru.get("wtype") in W_ else None, "basis": "ahe_proposer",
                    "depends_on": ru.get("depends_on", []),
                    "text": ru["text"], "why": ru.get("why") or "", "chg_ids": [ru["chg_id"]], "source": "ahe_proposer",
                    "round": i, "status": "active", "rounds": []})
    V9.resolve_dependencies(s, acc, res.get("retire_rules", []), i)
    refreshed = attach_causal(c, s, i)
    for e in acc:
        e["depends_on"] = [refreshed.get(d, d) for d in e["depends_on"]]
    for k, e in enumerate(acc):
        g = e["target"]
        if UN.is_unit_rel(g):
            rels[g] = {"rid": g, "status": "testing", "rounds": [], "history": [], "edits": [e["eid"]], "scope": {},
                       "layer": "unit"}
            s["edits"].append(e)
            continue
        if g not in rels:   # a class not tested before: frozen scope exactly as classes.schedule freezes it
            sc = CL.frozen_scope(lay[g], an, runtime_of(A, run_spec(c, A, s), {r["pred"] for r in an["relations"].values()}),
                                 lambda rid: rule_stats(an, rid))
            rels[g] = {"rid": g, "status": "testing", "rounds": [], "history": [], "edits": [], "scope": sc,
                       "layer": lay[g]["layer"]}
            for f in sc["phi"]:
                mark_used(s, "|".join(f))
        if e["kind"] == "check":
            e = {**P.check_edit(e, rels[g]["scope"]), "eid": e["eid"], "round": i, "status": "active", "rounds": []}
            acc[k] = e
        s["edits"].append(e)
        rels[g]["status"] = "testing"
        rels[g].setdefault("edits", []).append(e["eid"])
    for e in new_auto + acc:
        e["status"] = "inherited"
        rels[e["target"]]["status"] = "observed"
    V9.removal_groups(V9.inherited(s))
    _, _, prepared = candidate_set(c, s, i + 1, sorted(A.tasks("evolution")))
    wj(rdir(c, i) / "propose.json", {"proposer": "ahe", "refreshed": refreshed, "ahe": {k: v for k, v in res.items() if k != "units"},
                                     "accepted": [{k: v for k, v in e.items() if k != "patch"} for e in acc],
                                     "rejected": res.get("rejected"), "cost": res.get("cost"),
                                     "situational_rules": [{k: e.get(k) for k in ("eid", "target", "text", "wtypes",
                                                                                   "except_wtypes", "phi")}
                                                           for e in new_auto]})
    s["rounds"][str(i)]["prepared"] = prepared
    s["rounds"][str(i)]["offspring_saved"] = True
    save_state(c, s)


def st_deliver(c, i):
    s = state(c)
    rnd = s["rounds"][str(i)]
    decision = rnd["decision"]
    if min(rnd["score"]["coverage"], decision["coverage"]) < c["policy"]["coverage"]:
        raise V9.IncompleteRound("insufficient coverage for delivery")
    snap = s["rounds"][str(decision["selected"])]["snapshot"]
    ws = verify_snapshot(c, snap)
    tasks = adapter(c).tasks("evolution")
    for e in snap["edits"]:
        if e["kind"] == "unit" and UN.leak_patch(e["patch"], tasks, P.TASK_CONTENT):
            raise ValueError("leak check failed, cannot alter a measured snapshot")
    out = {"rule": "last full unless paired harm", "version_id": ws.name, "ws": str(ws),
           "decision": decision, "policy": c["policy"], "edits": snap["edits"], "src_feats": snap["src_feats"],
           "round_pass_rates": {k: r["score"]["rate"] for k, r in s["rounds"].items()},
           "delivered_by_scope": CR.scope_counts(snap["edits"]),
           "rendered_rules": rendered_rules({"edits": snap["edits"]})}
    wj(c["out"] / "delivered.json", out)
    mark(c, i, "deliver", {"version_id": ws.name, "edits": snap["ids"], "decision": decision})


def next_stage(c) -> dict:
    w = where(c)
    if not w["all_done"]:
        {"build": st_build, "rows": st_rows, "graphs": st_graphs, "analyse": st_analyse,
         "propose": st_propose, "deliver": st_deliver}[w["stage"]](c, w["round"])
    return w


def status(c) -> dict:
    s = state(c)
    return {"where": where(c), "edits": [{k: e.get(k) for k in ("eid", "round", "kind", "target", "status", "followed")}
                                         for e in s["edits"]],
            "relations": {r: {k: R.get(k) for k in ("status", "rounds", "edits")}
                          for r, R in (s.get("relations") or {}).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("cmd", choices=["where", "next", "status"])
    a = ap.parse_args()
    c = load_config(a.config)
    if a.cmd == "where":
        print(json.dumps(where(c)))
    elif a.cmd == "status":
        print(json.dumps(status(c), indent=1))
    elif a.cmd == "next":
        try:
            print(json.dumps(next_stage(c)))
        except CapReached:
            raise


if __name__ == "__main__":
    main()
