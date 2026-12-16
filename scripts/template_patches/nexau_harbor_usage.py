"""Patch the in-template nexau-harbor CLI to also write per-LLM-call token usage.

Run by scripts/build_templates.py inside each E2B template with the NexAU venv's
python. nexau-harbor only exports the cleaned trace, which keeps a single
``total_tokens``. This adds ``nexau_usage.json`` next to it in the agent log dir:
one record per span that carries an API ``usage`` dict (prompt / completion /
reasoning / cache-hit tokens as reported by the provider). The harness itself
(code_agent.yaml, prompt, tools) is untouched.

Fails the template build if the anchor is missing, so a nexau-harbor change
cannot silently drop usage logging.
"""

import os
import py_compile

import nexau_harbor

MARKER = "# [ahe-usage-patch]"
ANCHOR = "                os.replace(tmp_path, path)\n                break\n"
BLOCK = '''                os.replace(tmp_path, path)
                # [ahe-usage-patch] per-LLM-call token usage (scripts/template_patches/nexau_harbor_usage.py)
                try:
                    from nexau_harbor.trace_converter import flatten_inmemory_spans, make_jsonable
                    _calls = []
                    for _o in flatten_inmemory_spans(raw_spans if isinstance(raw_spans, list) else []):
                        _out = _o.get("output")
                        _u = _out.get("usage") if isinstance(_out, dict) else None
                        if isinstance(_u, dict) and _u:
                            _calls.append({
                                "name": _o.get("name"),
                                "span_type": _o.get("span_type"),
                                "start": _o.get("startTime"),
                                "end": _o.get("endTime"),
                                "latency_ms": _o.get("latency"),
                                "model": _o.get("model"),
                                # model name echoed by the provider: detects alias drift mid-experiment
                                "response_model": _out.get("model"),
                                "usage": make_jsonable(_u),
                            })
                    _upath = os.path.join(log_dir, "nexau_usage.json")
                    with open(_upath + ".tmp", "w") as _f:
                        json.dump({"n_calls": len(_calls), "calls": _calls}, _f, indent=1, ensure_ascii=False, default=str)
                    os.replace(_upath + ".tmp", _upath)
                except Exception as _e:
                    sys.stderr.write(f"[nexau-harbor] failed to write usage: {_e}\\n")
                break
'''

cli_path = os.path.join(os.path.dirname(nexau_harbor.__file__), "cli.py")
src = open(cli_path, encoding="utf-8").read()
if MARKER in src:
    print(f"usage patch already applied: {cli_path}")
else:
    if src.count(ANCHOR) != 1:
        raise SystemExit(f"usage patch anchor not found exactly once in {cli_path}")
    open(cli_path, "w", encoding="utf-8").write(src.replace(ANCHOR, BLOCK))
    py_compile.compile(cli_path, doraise=True)
    print(f"usage patch applied: {cli_path}")
