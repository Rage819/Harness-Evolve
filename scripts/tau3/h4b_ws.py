"""H4b workspaces (docs/tau3_H4_prereg_draft.md v2): T and C from experiments/tau3-H4/H4b_TC.json, built on the A2 gate
(scripts/tau3/make_cand_ws.py) with two additions: "scope" (only these discoverable agent tools are gated; None = all
writes, first call of each write tool) and "n_samples" (derive n times with the same executor, majority by string).
    python h4b_ws.py   -> agents/tau3_H4b/T, agents/tau3_H4b/C"""
import json
import shutil
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_cand_ws as M  # noqa: E402
HE = HERE.parents[1]
OUT = HE / "agents/tau3_H4b"

GATE = M.GATE
GATE = GATE.replace("_LOG = []  #", "_SCOPE = _SPEC.get(\"scope\")\n\n\ndef _in_scope(name, a):\n    return not _SCOPE or (name == \"call_discoverable_agent_tool\" and (a.get(\"agent_tool_name\") or \"\") in _SCOPE)\n\n\n_LOG = []  #", 1)
GATE = GATE.replace("if name in _GATED and not _is_read(name, arguments):",
                    "if name in _GATED and not _is_read(name, arguments) and _in_scope(name, arguments):", 1)
GATE = GATE.replace("""        try:
            d, raw = _derive()
        except Exception as e:
            d, raw = None, f"derive error: {e!r}"[:300]""", """        outs = []
        for _i in range(int(_SPEC.get("n_samples") or 1)):
            try:
                outs.append(_derive())
            except Exception as e:
                outs.append((None, f"derive error: {e!r}"[:300]))
        _votes = {}
        for _d, _r in outs:
            _votes[_d] = _votes.get(_d, 0) + 1
        d = max(_votes, key=lambda k: (_votes[k], -[o[0] for o in outs].index(k)))
        raw = " || ".join((r or "")[-300:] for _d, r in outs)""", 1)
_W = """                try:
                    with open(_os.path.join(_os.environ.get("TAU3_GATE_LOG_DIR", "."), "gate_log.json"), "w") as f:
                        _json.dump(_LOG, f, ensure_ascii=False)
                except Exception:
                    pass
"""
assert _W in GATE
GATE = GATE.replace(_W, "")   # host-exec guard: no file writes; the gate text (incl. the derived call) is in the trace
assert "_in_scope(name, arguments)" in GATE and "n_samples" in GATE


def build(name, s):
    d = OUT / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(M.SEED, d, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    spec = {k: s[k] for k in ("form", "scope", "n_samples", "derivation_prompt", "message")}
    p = d / "tools/native.py"
    p.write_text(p.read_text() + GATE.replace("__SPEC__", repr(spec)).replace("__NOTE__", repr(M.NOTE)))
    (d / "middleware").mkdir(exist_ok=True)
    (d / "middleware/__init__.py").write_text("")
    (d / "middleware/capture.py").write_text(M.CAPTURE)
    y = d / "code_agent.yaml"
    y.write_text(y.read_text().rstrip() + "\n\nmiddlewares:\n  - import: middleware.capture:CaptureRequest\n")
    (d / "H4b_SPEC.json").write_text(json.dumps({"arm": name, **s}, indent=1, ensure_ascii=False))
    print("wrote", d)


if __name__ == "__main__":
    S = json.load(open(HE / "experiments/tau3-H4/H4b_TC.json"))
    for k in ("T", "C"):
        build(k, S[k])
