"""[v8.3 FINAL4 2026-12-11, NEW] Storage form of the plugin's memory: every class node of the layered causal graph
stores an EXPLICIT CAUSAL RELATION (12-11, scope change: the claim is about the storage form of the
memory: our layered causal graph vs AHE's proposer-side memory = evolution_history.md / change_manifest /
change_evaluation: flat, untyped, global, before / after attribution).

Node of class g (node()):
  relation   {situation, wrong_action, consequence, correct_action}: type level, written ONCE by the LLM from the class's
             members (failure statements + AHE debugger diagnoses -> situation / wrong action / consequence; success
             statements + contrasts -> correct action); cached in <out>/semantic/causal_relations.json and in the
             Haiku call cache (relay reruns cost nothing); refreshed only when >= REFRESH_MIN member statements written
             after it CONTRADICT it (debugger matches relation "contradicts" for g); leak check = proposer.TASK_CONTENT
             + member task names on every field (as for q_g); two attempts, else the class falls back to the v8 q_g
  scope      T (member tasks), W (write types), layer
  evidence   failing member runs N in K tasks; runs that did the correct action: P passed of Q (P = passing members,
             Q = P + failing runs the debugger judged to have done what the rule asks and still failed)
  verdict    the randomised test (status, d_y, p_y, run pass ON - OFF, placebo-ON contrast / gate) + ON / OFF failure
             rates at the class's steps (onoff, set after a look)
  rule_effects  debugger judgements of the class's rule in fired runs (followed / ignored / followed_no_help /
             not_reached), from the statements
The relation is what causal_graph.md (plugin_inputs), change_evaluation.json, the debugger's plugin section
(graph_excerpt) and the plugin's text (situ.py -> render_plugin) show; q_g (scope["q"]) becomes its one-sentence form.
graph_relations(): machine-readable copy of the memory per round (round_XX/graph_relations.json) + memory statistics.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

X = Path(__file__).resolve().parent
FIELDS = ("situation", "wrong_action", "consequence", "correct_action")
FIELD_MAX = 260   # [12-11 main session] 150 rejected ~half of the real relations (Haiku writes 150-220)
PLUGIN_MAX = 700
REFRESH_MIN = 2
STORE = "causal_relations.json"

P_REL = """{agent}: a causal class found across several tasks of this benchmark, with its member runs.
  class: {name}
  mechanism: {definition}
  decision points (write types) where it applies: {wtypes}
  FAILED runs (why they failed, from the trace debugger): {fail}
  debugger diagnoses of member runs (excerpts): {diag}
  PASSING runs (what they did) and pass/fail contrasts: {succ}
Write the class as ONE explicit causal relation an agent can check right before such a step:
  situation: when this applies (the state of the episode before the step), type level
  wrong_action: what failing runs did in that situation
  consequence: what that led to (why the run failed)
  correct_action: what passing runs did instead (order of steps, where values must come from)
Type level only: no task-specific values, identifiers, names, numbers. Each field at most 25 words (about 160 characters), no full
stop at the end. Return JSON only:
{{"situation": "...", "wrong_action": "...", "consequence": "...", "correct_action": "..."}}"""


def jl(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def wj(p, o) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=1, ensure_ascii=False, sort_keys=True, default=str))
    tmp.replace(p)


def store_path(c) -> Path:
    return Path(c["out"]) / "semantic" / STORE


def _kind(st: dict) -> str:
    import semantic as SM
    return SM.kind_of(st)


def _members(members: list, stmts: dict) -> list:
    return [s for s in members or [] if s in stmts and not str(s).startswith("R:")]


def contradicts(stmts: dict, gid: str, after_round: int) -> int:
    n = 0
    for st in stmts.values():
        if (st.get("round") or 0) <= after_round:
            continue
        for m in st.get("matches") or []:
            if isinstance(m, dict) and m.get("class") == gid and str(m.get("relation", "")).lower() == "contradicts":
                n += 1
                break
    return n


def evidence(gid: str, members: list, stmts: dict) -> dict:
    ms = _members(members, stmts)
    fail = [s for s in ms if _kind(stmts[s]) == "fail"]
    succ = [s for s in ms if _kind(stmts[s]) == "success"]
    contra = [s for s, st in stmts.items() if _kind(st) == "fail" and any(
        isinstance(m, dict) and m.get("class") == gid and str(m.get("relation", "")).lower() == "contradicts"
        for m in st.get("matches") or [])]
    return {"n_fail_runs": len(fail), "n_fail_tasks": len({stmts[s].get("task") for s in fail}),
            "did_correct_passed": len(succ), "did_correct_total": len(succ) + len(contra),
            "n_contrasts": sum(1 for s in ms if _kind(stmts[s]) == "contrast")}


def leak(rel: dict, task_ids) -> str | None:
    import proposer as P
    ids = [str(t).lower() for t in task_ids or [] if t and len(str(t)) >= 4]
    for k in FIELDS:
        v = str(rel.get(k) or "")
        if not v.strip():
            return f"{k} empty"
        if len(v) > FIELD_MAX:
            return f"{k} longer than {FIELD_MAX}"
        if P.TASK_CONTENT.search(v):
            return f"{k}: task content"
        if any(t in v.lower() for t in ids):
            return f"{k}: task name"
        if re.search(r"[\"'][^\"']*[A-Z][^\"']*[\"']", v):
            return f"{k}: quoted name"
    return None


def one_sentence(rel: dict) -> str:
    """The relation as q_g (<= 640 chars [12-11: was 300, cut the correct action]; the v8 rule-sentence slot)."""
    s = (f"When {rel['situation']}, {rel['wrong_action']} led to {rel['consequence']}; passing runs "
         f"{rel['correct_action']}.")
    return s if len(s) <= 640 else s[:637].rsplit(" ", 1)[0] + "..."


def stub(info: dict, k: int) -> dict:
    n = re.sub(r"[^A-Za-z ]+", " ", str(info.get("name") or "this step")).strip()[:60] or "this step"
    return {"situation": f"the episode reaches a {n} step", "wrong_action": "skipping the check of that step",
            "consequence": "a wrong or missing write", "correct_action": f"checked the {n} conditions first"}


def generate(c, rnd: int, gid: str, info: dict, stmts: dict, members: list, hk, agent: str, dry: bool,
             task_ids=(), version: int = 1) -> tuple:
    """-> (relation or None, log). Two attempts; API failure -> SystemExit (the relay retries the stage)."""
    import ahe_debug as AD
    import semantic as SM
    ms = _members(members, stmts)
    fail = [stmts[s]["cause"] for s in ms if _kind(stmts[s]) == "fail"][:5]
    succ = ([stmts[s]["cause"] for s in ms if _kind(stmts[s]) == "success"][:4]
            + [stmts[s]["cause"] for s in ms if _kind(stmts[s]) == "contrast"][:3])
    diag = []
    try:
        reg = {"classes": {gid.split("/")[0]: {"members": members}}, "member_of": {}}
        ex = AD.class_excerpts(c, reg, stmts, [gid], top=1, per_top=2).get(gid) or []
        diag = [x if isinstance(x, str) else str(x.get("text") or x) for x in ex][:2]
    except Exception:  # noqa: BLE001
        diag = []
    ids = sorted({str(stmts[s].get("task")) for s in ms if stmts[s].get("task")} | set(task_ids or []))
    prompt = P_REL.format(agent=agent[0].upper() + agent[1:], name=info.get("name", gid),
                          definition=info.get("definition", ""), wtypes=", ".join((info.get("scope") or {}).get("W") or []),
                          fail=" | ".join(SM.mask(x) for x in fail) or "(none recorded)",
                          diag=" | ".join(SM.mask(x)[:600] for x in diag) or "(none)",
                          succ=" | ".join(SM.mask(x) for x in succ) or "(none recorded)")
    log = []
    for k in (1, 2):
        if dry:
            rel = stub(info, k)
        else:
            q = hk.ask("causal_rel", rnd, f"cr4_{gid.replace('/', '_')}_v{version}_{k}", prompt, est_out=1500,
                       max_tokens=8000)
            if not q.get("ok") and not q.get("text"):
                raise SystemExit(f"causal_rel r{rnd} {gid}: Haiku call failed after 3 attempts: {str(q.get('error'))[:200]}")
            p = (q.get("parsed") or {}) if q.get("ok") else {}
            rel = {f: re.sub(r"\s+", " ", str(p.get(f) or "")).strip().rstrip(".") for f in FIELDS}
        why = leak(rel, ids)
        log.append({"attempt": k, "reject": why})
        if not why:
            return rel, log
    return None, log


def get(c, rnd: int, gid: str, info: dict, stmts: dict, members: list, hk, agent: str, dry: bool,
        task_ids=()) -> dict | None:
    """The stored relation of g (generated or refreshed when needed). None when generation failed twice."""
    st = jl(store_path(c), {})
    cur = st.get(gid)
    need = cur is None or not cur.get("relation") or (contradicts(stmts, gid, cur.get("round", -1)) >= REFRESH_MIN
                           and cur.get("refreshed_round") != rnd)
    if cur is not None and cur.get("relation") is None and cur.get("round") == rnd:
        need = False   # failed this round already (relay rerun)
    if not need:
        return (cur or {}).get("relation")
    version = int((cur or {}).get("version", 0)) + 1
    rel, log = generate(c, rnd, gid, info, stmts, members, hk, agent, dry, task_ids, version)
    ent = {"relation": rel, "round": rnd, "version": version, "log": log,
           "members_sha": hashlib.sha256(json.dumps(sorted(members or [])).encode()).hexdigest()[:12],
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if cur is not None:
        ent["refreshed_round"] = rnd
        ent["previous"] = (cur.get("previous") or []) + [{k: cur.get(k) for k in ("relation", "round", "version")}]
        if rel is None:   # refresh failed: keep the old relation
            ent["relation"], ent["refresh_failed"] = cur.get("relation"), True
            if cur.get("relation"):
                # A failed refresh must not consume the contradictions that prompted it.
                ent["round"] = cur["round"]
    st = jl(store_path(c), {})
    st[gid] = ent
    wj(store_path(c), st)
    return ent["relation"]


# ------------------------------------------------------------------ verdict + node
def verdict(R):
    return {"status": R.get("status") or "untested"}


def rule_effects(gid: str, state: dict, stmts: dict) -> dict:
    eids = {e["eid"] for e in state.get("edits") or [] if e.get("target") == gid}
    out = Counter()
    for st in stmts.values():
        for eid, v in (st.get("rule_effects") or {}).items():
            if eid in eids:
                out[v] += 1
    return dict(out)


def node(c, gid: str, info: dict, state: dict, stmts: dict) -> dict:
    R = (state.get("relations") or {}).get(gid) or {}
    sc = info.get("scope") or R.get("scope") or {}
    ent = jl(store_path(c), {}).get(gid) or {}
    return {"class": gid, "name": info.get("name"), "layer": info.get("layer") or R.get("layer"),
            "relation": ent.get("relation"), "relation_version": ent.get("version"),
            "scope": {"T": sorted(sc.get("T") or []), "W": list(sc.get("W") or []), "layer": info.get("layer")},
            "evidence": evidence(gid, info.get("members") or [], stmts),
            "verdict": verdict(R), "rule_effects": rule_effects(gid, state, stmts)}


# ------------------------------------------------------------------ rendering
def pct(x) -> str:
    return f"{100 * x:.0f}%"


def render_text(rel: dict, ev: dict | None = None, vd: dict | None = None, limit: int = PLUGIN_MAX) -> str:
    """The relation in words (plugin text / graph views): situation -> wrong action -> consequence (evidence); correct
    action (evidence); randomised result once tested."""
    ev, vd = ev or {}, vd or {}
    # [12-11 main session] labelled form (the four fields are written as sentences, so inline "when X, Y led to Z"
    # read badly); "N of N passed" removed: success members pass by definition, only their count is evidence.
    st = lambda x: str(x or "").strip().rstrip(".")
    s = (f"Situation: {st(rel['situation'])}. In earlier runs, failing runs here: {st(rel['wrong_action'])}, "
         f"which led to: {st(rel['consequence'])}")
    if ev.get("n_fail_runs"):
        s += f" ({ev['n_fail_runs']} failing runs in {ev['n_fail_tasks']} tasks)"
    s += f". Passing runs instead: {st(rel['correct_action'])}"
    if ev.get("did_correct_passed"):
        s += f" ({ev['did_correct_passed']} passing runs)"
    s += "."
    oo = vd.get("onoff") or {}
    if oo.get("on") is not None and oo.get("off") is not None:
        s += f" With this check ON, failures at this step were {pct(oo['on'])} vs {pct(oo['off'])} OFF."
    return s if len(s) <= limit else s[:limit - 3].rsplit(" ", 1)[0] + "..."


def render_plugin(causal: dict) -> str:
    """situ.py: the plugin text of a situ edit carrying {"relation", "evidence", "verdict"}."""
    return render_text(causal["relation"], causal.get("evidence"), causal.get("verdict"))


def graph_excerpt(ctx: dict, c, max_classes: int = 12, max_chars: int = 5200) -> tuple:
    """semantic.graph_excerpt with each class's stored relation (the debugger's plugin section)."""
    import semantic as SM
    lay, rels = ctx.get("lay") or {}, ctx.get("rels") or {}
    st = jl(store_path(c), {})
    cl = sorted([(v["layer"] != "upper", -len(v["scope"]["T"]), g) for g, v in lay.items()
                 if v["layer"] in ("upper", "mid")])[:max_classes]
    lines, shown = [], {}
    for _u, _n, g in cl:
        v, R = lay[g], rels.get(g) or {}
        rel = (st.get(g) or {}).get("relation")
        body = (f"relation: when {rel['situation']} | wrong action: {rel['wrong_action']} | consequence: "
                f"{rel['consequence']} | correct action: {rel['correct_action']}") if rel else \
            f"{SM.clean_cause(v['definition'])[:170]}"
        ln = (f"- {g} [{v['layer']}, {len(v['scope']['T'])} tasks; steps {', '.join(v['scope']['W'])[:120]}]: "
              f"{SM.clean_cause(v['name'])[:70]} — {body}" + (f" | test status: {R['status']}" if R.get("status") else ""))
        if sum(len(x) + 1 for x in lines) + len(ln) > max_chars:
            break
        lines.append(ln)
        shown[g] = v["layer"]
    return "\n".join(lines), shown


# ------------------------------------------------------------------ memory copy + statistics
SCOPE_OF = {"situ": "situational", "check": "situational", "tool_desc": "per-tool", "prompt": "global", "unit": "global"}


def scope_counts(edits: list) -> dict:
    n = Counter(SCOPE_OF.get(e.get("kind"), "other") for e in edits if e.get("kind") != "placebo")
    return {k: n.get(k, 0) for k in ("situational", "per-tool", "global", "other")}


def graph_relations(c, i: int, state: dict, reg: dict, stmts: dict, lay: dict) -> dict:
    """round_XX/graph_relations.json: every upper / mid class node + memory statistics (AHE-style flat items: n/a)."""
    nodes = {g: node(c, g, {**v, "members": (reg.get("classes") or {}).get(g.split("/")[0], {}).get("members") or []},
                     state, stmts)
             for g, v in sorted(lay.items()) if v.get("layer") in ("upper", "mid")}
    by_layer = Counter(n["layer"] for n in nodes.values())
    with_rel = Counter(n["layer"] for n in nodes.values() if n["relation"])
    verd = Counter(n["verdict"]["status"] for n in nodes.values())
    ON = [e for e in state.get("edits") or [] if e.get("status") in ("active", "inherited")]
    stats = {"round": i, "classes": dict(by_layer), "classes_with_relation": dict(with_rel),
             "class_status": dict(verd),
             "inherited": scope_counts(ON),
             "removal_groups": len(state["rounds"][str(i)]["contrasts"])}
    for g, nd in nodes.items():
        nd["interventions"] = {e["eid"]: {"status": e["status"], "pair": e.get("last_pair"),
                                           "effects": e.get("effects", {})}
                               for e in state["edits"] if e["target"] == g}
    out = {"round": i, "nodes": nodes, "stats": stats, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    wj(Path(c["out"]) / f"round_{i:02d}" / "graph_relations.json", out)
    return out


def fill_all(c, rnd: int, lay: dict, reg: dict, stmts: dict, hk, agent: str, dry: bool, task_ids=()) -> dict:
    """Every upper / mid class node gets its relation the first time it is rendered (propose stage, after the
    schedule): cached ones cost nothing; when the round's causal_rel cap is reached the rest waits for a later round
    (the class then shows its definition), the loop never stops for it."""
    from haiku import CapReached
    gs = sorted([g for g, v in lay.items() if v.get("layer") in ("upper", "mid")],
                key=lambda g: (lay[g]["layer"] != "upper", -len(lay[g]["scope"]["T"]), g))
    have, skipped, failed = 0, [], []
    for g in gs:
        if skipped:
            skipped.append(g)
            continue
        ms = (reg.get("classes") or {}).get(g.split("/")[0], {}).get("members") or []
        try:
            rel = get(c, rnd, g, lay[g], stmts, ms, hk, agent, dry, task_ids)
        except CapReached as e:
            skipped.append(g)
            print(f"[v8.3 FINAL4] r{rnd} causal relations: cap reached at {g} ({str(e)[:120]}); "
                  f"the rest waits for a later round", flush=True)
            continue
        if rel:
            have += 1
        else:
            failed.append(g)
    return {"classes": len(gs), "with_relation": have, "failed": failed, "skipped_cap": skipped}
