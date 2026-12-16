#!/usr/bin/env python3
"""Check an AHE candidate-generation config before spending money (no LLM calls, no rollouts).

    uv run python scripts/check_ahe_config.py configs/experiments/deepseek-ahe-train.yaml \
        [--matrix configs/our-experiments/luna-matrix-base.yaml] [--remote]

Checks:
  1. Same task list as the matrix, or a subset of it (per-group AHE, pre-reg §10.11); same dataset
     path; every task dir exists.
  2. Same frozen executor: llm model, base_url and key, and the patched code_agent.yaml is
     identical whether evolve_ahe.py ("__DELETE__") or evolve.py (null) applies its config's patch.
  3. Evolve agent: the patched evolve_agent.yaml keeps every tool except web_search / web_read.
  4. Both patched agent YAMLs pass validate_agent.py.
  5. Harbor: k, the sandbox env drop, per-trial timeout caps (if the AHE config sets any, they must
     equal the matrix's), and the command evolve_ahe.py would launch.
--remote adds read-only network checks: an E2B template exists for every task (alias present,
latest build not ERROR), and the meta-agent / ADB endpoints list their model (GET models, not billed).
"""

import argparse
import asyncio
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # loops/ahe/ -> project root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
with contextlib.redirect_stdout(io.StringIO()):  # both modules print (masked) env keys on import
    import evolve as ev
    import evolve_ahe as ahe

VALIDATE = ROOT / "agents/evolve_agent/skills/nexau-evolution-guide/scripts/validate_agent.py"
WEB_TOOLS = {"web_search", "web_read"}
failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            yield from diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}")
    elif a != b:
        yield f"{path.lstrip('.')}: {a!r} != {b!r}"


def validate(yaml_path: Path) -> tuple[bool, str]:
    env = {**os.environ, "LLM_MODEL": "x", "LLM_BASE_URL": "x", "LLM_API_KEY": "x"}
    r = subprocess.run([sys.executable, str(VALIDATE), str(yaml_path)], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def list_models(llm: dict) -> set[str]:
    base = llm["base_url"].rstrip("/")
    if llm.get("api_type", "").startswith("anthropic"):
        req = urllib.request.Request(f"{base}/v1/models?limit=1000",
                                     headers={"x-api-key": llm["api_key"], "anthropic-version": "2023-06-01"})
    else:
        req = urllib.request.Request(f"{base}/models", headers={"Authorization": f"Bearer {llm['api_key']}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return {m["id"] for m in json.load(resp).get("data", [])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--matrix", type=Path, default=ROOT / "configs/our-experiments/luna-matrix-base.yaml")
    ap.add_argument("--remote", action="store_true", help="also run read-only E2B and model-list checks")
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        cfg = ahe.load_config(str(args.config))
        mat = ev.load_config(str(args.matrix))
    fn = cfg["agent_config_filename"]
    rollouts = cfg["max_iterations"] * len(cfg["task_names"]) * cfg["harbor"]["k"]
    print(f"{args.config.name}: {cfg['max_iterations']} iterations x {len(cfg['task_names'])} tasks "
          f"x k={cfg['harbor']['k']} = {rollouts} executor rollouts")

    print("\n1. Tasks and dataset")
    if list(cfg["task_names"]) == list(mat["task_names"]):
        check(True, f"task list identical to {args.matrix.name}")
    else:
        extra = sorted(set(cfg["task_names"]) - set(mat["task_names"]))
        check(not extra, f"task list is a subset of {args.matrix.name} ({len(cfg['task_names'])} of "
              f"{len(mat['task_names'])} tasks; per-group AHE)" + (f"; not in the matrix: {extra}" if extra else ""))
    check("dataset" not in cfg and "dataset" not in mat and cfg.get("path") == mat.get("path"),
          f"same dataset path as the matrix: {cfg.get('path')}")
    task_root = ahe.resolve_dataset_path_alias(cfg.get("dataset")) or (ROOT / cfg.get("path", "")).resolve()
    missing = [t for t in cfg["task_names"] if not (task_root / t / "task.toml").exists()]
    check(not missing, f"all task dirs exist under {task_root.relative_to(ROOT)}"
          + (f"; missing {len(missing)}: {missing[:5]}" if missing else ""))

    print("\n2. Frozen executor")
    for k in ("model", "base_url"):
        check(cfg["llm"][k] == mat["llm"][k], f"llm.{k} = {cfg['llm'][k]}")
    check(cfg["llm"]["api_key"] == mat["llm"]["api_key"] and not cfg["llm"]["api_key"].startswith("${"),
          "llm.api_key resolves, and to the same key as the matrix")
    check(cfg["source_config_dir"] == mat["source_config_dir"], f"seed harness {cfg['source_config_dir']}")
    for k in ("agent", "env", "e2b_sandbox_timeout"):
        check(cfg["harbor"].get(k) == mat["harbor"].get(k), f"harbor.{k} = {cfg['harbor'].get(k)}")
    check(sorted(cfg["harbor"].get("sandbox_env_drop") or []) == sorted(mat["harbor"].get("sandbox_env_drop") or [])
          and "SERPER_API_KEY" in (cfg["harbor"].get("sandbox_env_drop") or []),
          f"harbor.sandbox_env_drop = {cfg['harbor'].get('sandbox_env_drop')}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = ROOT / cfg["source_config_dir"]
        shutil.copytree(src, tmp / "ahe")
        shutil.copytree(ROOT / mat["source_config_dir"], tmp / "matrix")
        with contextlib.redirect_stdout(io.StringIO()):
            ahe.apply_code_agent_patch(tmp / "ahe", fn, cfg.get("code_agent_patch", {}))
            ev.apply_code_agent_patch(tmp / "matrix", fn, mat.get("code_agent_patch", {}))
        a = yaml.safe_load((tmp / "ahe" / fn).read_text())
        m = yaml.safe_load((tmp / "matrix" / fn).read_text())
        d = list(diff(a, m))
        check(not d, "patched code_agent.yaml identical under evolve_ahe.py and the matrix" + "".join(f"\n         {x}" for x in d))
        print(f"         executor llm_config: { {k: v for k, v in a['llm_config'].items() if k not in ('api_key',)} }"
              f", tool_call_mode={a.get('tool_call_mode')}, retry_attempts={a.get('retry_attempts')}")

        print("\n3. Evolve agent")
        shutil.copytree(ROOT / "agents/evolve_agent", tmp / "evolve_agent")
        orig = yaml.safe_load((tmp / "evolve_agent/evolve_agent.yaml").read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            ahe.apply_agent_yaml_patch(tmp / "evolve_agent/evolve_agent.yaml",
                                       ahe.build_evolve_agent_patch(cfg.get("evolve_agent", {})))
        evo = yaml.safe_load((tmp / "evolve_agent/evolve_agent.yaml").read_text())
        expected = [t for t in orig["tools"] if t["name"] not in WEB_TOOLS]
        check(evo["tools"] == expected,
              f"tools = upstream minus web_search/web_read: {[t['name'] for t in evo['tools']]}")
        llm = evo["llm_config"]
        print(f"         model={llm.get('model')} base_url={llm.get('base_url')} api_type={llm.get('api_type')} "
              f"tool_call_mode={evo.get('tool_call_mode')} "
              + " ".join(f"{k}={llm[k]}" for k in ("max_tokens", "thinking", "output_config", "reasoning") if k in llm))
        check(bool(llm.get("api_key")) and not str(llm["api_key"]).startswith("${"), "meta-agent api_key resolves")
        hide = ahe.hide_test_results_from_agents(cfg)
        print(f"         verifier feedback {'HIDDEN from' if hide else 'visible to'} the meta-agent and ADB"
              f" ({'paper -wo' if hide else 'paper -w'} mode)")
        check(not cfg.get("explore_agent", {}).get("enabled", False), "explore agent disabled (it browses the web)")
        adb = cfg.get("agent_debugger", {})
        print(f"         ADB: model={adb.get('llm', {}).get('model')} api_type={adb.get('llm', {}).get('api_type')} "
              f"max_concurrent={adb.get('max_concurrent')}")

        print("\n4. validate_agent.py")
        for label, p in (("code agent", tmp / "ahe" / fn), ("evolve agent", tmp / "evolve_agent/evolve_agent.yaml")):
            ok, out = validate(p)
            check(ok, f"{label} passes validate_agent.py" + ("" if ok else "\n" + out[-1500:]))

        print("\n5. Harbor command (iteration 1)")
        cmd = ahe._build_harbor_cmd(cfg, tmp / "workspace", fn, tmp / "iteration_001")
        shown = " ".join(cmd[:cmd.index("-t")] if "-t" in cmd else cmd)
        print(f"         {shown.replace(str(tmp), '<exp>')}  -t <task> x{cmd.count('-t')}")
        check(cmd.count("-t") == len(cfg["task_names"]) and str(task_root) in cmd,
              f"command targets the {len(cfg['task_names'])} local tasks")
        caps = {k: cfg["harbor"].get(k) for k in ("agent_timeout_cap_sec", "verifier_timeout_cap_sec")}
        mcaps = {k: mat["harbor"].get(k) for k in caps}
        if any(caps.values()):
            check(caps == mcaps and "harbor_capture.py" in " ".join(cmd),
                  f"timeout caps {caps} equal the matrix's and run through scripts/harbor_capture.py")
        else:
            print(f"         no timeout caps (task.toml timeouts; the matrix caps at {mcaps})")

    if args.remote:
        print("\n6. Remote (read-only)")
        import build_templates as bt
        dirs = [task_root / t for t in cfg["task_names"]]
        with contextlib.redirect_stdout(io.StringIO()):
            retry = asyncio.run(bt.filter_retry_failed_templates(dirs, 16))
        check(not retry, "E2B template (alias, latest build not ERROR) for every task"
              + (f"; missing/failed: {[d.name for d in retry]}" if retry else ""))
        seen = set()
        for role, llm in (("meta-agent", cfg["evolve_agent"]["llm_config"]), ("ADB", cfg["agent_debugger"]["llm"])):
            key = (llm["base_url"], llm["model"])
            if key in seen:
                continue
            seen.add(key)
            try:
                ok = llm["model"] in list_models(llm)
                check(ok, f"{role} endpoint {llm['base_url']} lists {llm['model']}")
            except Exception as e:  # noqa: BLE001
                check(False, f"{role} endpoint {llm['base_url']} unreachable: {type(e).__name__}: {e}")

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
