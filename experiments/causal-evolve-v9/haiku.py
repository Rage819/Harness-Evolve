"""Haiku client with cost ledger: COPY-ADAPTED 2026-12-09 from experiments/causal-evolve-v5/loop.py (class Haiku,
CapReached, price; v5 untouched). Differences: standalone module; the total cap is checked against Haiku spend PLUS
the customer simulator's spend of this seed (bench_t3.ledger: loop scope), as the τ³ v3x ports did, so one hard cap
($4.5 for t3_s1) covers both; dry mode (no client, only the estimate is logged)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path


def jl(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def wj(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f".tmp{os.getpid()}")
    t.write_text(json.dumps(v, ensure_ascii=False, indent=1, default=str))
    t.replace(p)


class CapReached(SystemExit):
    """Haiku cost cap (total or per stage): exit code 3, so run_seed.sh can tell it from other failures."""

    def __init__(self, msg):
        print(msg, file=sys.stderr, flush=True)
        super().__init__(3)


def price(inp, out):
    return (inp * 0.10e-6 + out * 0.50e-6) if inp <= 100_000 else (inp * 0.50e-6 + out * 2.50e-6)


class Haiku:
    def __init__(self, c, dry: bool = False, other_spent=lambda: 0.0):
        self.dry = dry
        self.other_spent = other_spent   # [v6] customer-simulator spend of this seed (same cap)
        if not dry:
            import anthropic
            key = os.environ.get("ANTHROPIC_API_KEY")
            assert key, "source HE/.env first (set -a; . HE/.env; set +a)"
            self.cl = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com", max_retries=0, timeout=900.0)
        self.h = c["haiku"]
        self.dir = c["out"]
        self.L = c["out"] / ("cost_ledger_dry.json" if dry else "cost_ledger.json")
        self.led = jl(self.L, {"total_cap": self.h["total_cap"], "spent": 0.0, "by_stage": {}, "calls": []})
        self.led["total_cap"] = self.h["total_cap"]
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.reserved_stage = {}

    def ask(self, stage, rnd, cid, prompt, est_out=12000, max_tokens=32000, thinking=True):
        # [v8] thinking=False: no adaptive thinking (short, format-bound calls: causal statements)
        sk = f"r{rnd:02d}/{stage}"
        p = self.dir / "calls" / sk / f"{cid}.json"
        if p.exists():
            r = json.loads(p.read_text())
            if r.get("ok"):
                return r
        est = price(len(prompt) / 3.0, est_out)
        cap_s = self.h["stage_caps"][stage]
        with self.lock:
            spent_s = self.led["by_stage"].get(sk, 0.0)
            other = float(self.other_spent() or 0.0)
            if self.led["spent"] + other + self.reserved + est > self.h["total_cap"]:
                raise CapReached(f"total cap: Haiku spent {self.led['spent']:.4f} + customer simulator {other:.4f} + in flight {self.reserved:.4f} + est {est:.4f} > {self.h['total_cap']}; {sk}/{cid} not sent")
            if spent_s + self.reserved_stage.get(sk, 0.0) + est > cap_s:
                raise CapReached(f"stage cap {sk}: spent {spent_s:.4f} + est {est:.4f} > {cap_s}; {cid} not sent")
            self.reserved += est
            self.reserved_stage[sk] = self.reserved_stage.get(sk, 0.0) + est
        if self.dry:   # [v6] no API call: log the estimate only
            with self.lock:
                self.reserved -= est
                self.reserved_stage[sk] -= est
                self.led["spent"] += est
                self.led["by_stage"][sk] = self.led["by_stage"].get(sk, 0.0) + est
                self.led["calls"].append({"stage": sk, "id": cid, "dry": True, "est_usd": est,
                                          "prompt_chars": len(prompt), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                wj(self.L, self.led)
            return {"ok": False, "dry": True, "est_usd": est, "text": "", "parsed": None}
        try:
            return self._ask(sk, cid, prompt, max_tokens, p, thinking)
        finally:
            with self.lock:
                self.reserved -= est
                self.reserved_stage[sk] -= est

    def _ask(self, sk, cid, prompt, max_tokens, p, thinking=True):
        r = {"stage": sk, "id": cid, "model": self.h["model"], "effort": self.h["effort"],
             "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()}
        for attempt in range(3):
            try:
                kw = {"thinking": {"type": "adaptive"}, "output_config": {"effort": self.h["effort"]}} if thinking else {}
                with self.cl.messages.stream(model=self.h["model"], max_tokens=max_tokens,
                                             messages=[{"role": "user", "content": prompt}], **kw) as s:
                    d = s.get_final_message().to_dict()
                u = d.get("usage", {})
                text = "".join(x.get("text", "") for x in d["content"] if x.get("type") == "text")
                j = None
                try:
                    j = json.loads(text[text.find("{"): text.rfind("}") + 1])
                except Exception:
                    pass
                cost = price(u.get("input_tokens", 0), u.get("output_tokens", 0))
                r.update(ok=j is not None, text=text, parsed=j, usage=u, stop_reason=d.get("stop_reason"), cost_usd=cost)
                with self.lock:
                    self.led["spent"] += cost
                    self.led["by_stage"][sk] = self.led["by_stage"].get(sk, 0.0) + cost
                    self.led["calls"].append({"stage": sk, "id": cid, "attempt": attempt, "ok": j is not None,
                                              "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                                              "cost_usd": cost, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                    wj(self.L, self.led)
                if j is not None:
                    break
            except Exception as e:  # noqa: BLE001
                r.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
                with self.lock:
                    self.led["calls"].append({"stage": sk, "id": cid, "attempt": attempt, "ok": False, "error": r["error"],
                                              "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                                              "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                    wj(self.L, self.led)
                time.sleep(5)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        return r

