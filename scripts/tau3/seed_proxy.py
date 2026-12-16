"""Freeze the executor (docs/tau3_source_prereg.md): an OpenAI-compatible proxy in front of vLLM that makes the
executor a deterministic function of the conversation. Its reply distribution is unchanged; it just adds no
randomness of its own. Tool-call ids (random per run) are left out of the key.
The first request for a conversation state is forwarded (with seed = hash of the state) and its full response,
streamed or not, is recorded; later requests for the identical state get the recorded bytes replayed. A seed
alone is not enough: the smoke test (job 26302507) diverged mid-reply, from batch-dependent numerics in vLLM.
  python seed_proxy.py --upstream http://127.0.0.1:8000 --port 8100      (aiohttp; streaming passes through)"""
import argparse
import asyncio
import hashlib
import json
import re

from aiohttp import ClientSession, ClientTimeout, web

DROP = {"id", "tool_call_id", "timestamp"}


TIMING = re.compile(r"\[Timing: [^\]]*\]")  # KB_search appends wall-clock timings


def norm(x):
    if isinstance(x, str):
        return TIMING.sub("[Timing]", x)
    if isinstance(x, dict):
        return {k: norm(v) for k, v in sorted(x.items()) if k not in DROP}
    if isinstance(x, list):
        return [norm(v) for v in x]
    return x


def key_of(body):
    key = json.dumps({"m": norm(body.get("messages")), "t": norm(body.get("tools")),
                      "s": body.get("stream")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()


CACHE, LOCKS = {}, {}
STATS = {"hit": 0, "miss": 0}


HOP = ("content-length", "transfer-encoding", "content-encoding")


async def forward(request, raw, record=None):
    up = request.app["upstream"] + request.path_qs
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    async with request.app["session"].request(request.method, up, data=raw, headers=headers) as r:
        hdrs = {k: v for k, v in r.headers.items() if k.lower() not in HOP}
        resp = web.StreamResponse(status=r.status, headers=hdrs)
        alive = True
        try:
            await resp.prepare(request)
        except (ConnectionError, RuntimeError):
            alive = False
        chunks = []
        async for chunk in r.content.iter_any():  # always read the whole reply, so it is recorded even if the
            chunks.append(chunk)                  # client hangs up mid-stream (it then retries and gets the replay)
            if alive:
                try:
                    await resp.write(chunk)
                except (ConnectionError, RuntimeError):
                    alive = False
                    STATS["client_gone"] = STATS.get("client_gone", 0) + 1
        if alive:
            try:
                await resp.write_eof()
            except (ConnectionError, RuntimeError):
                pass
        if record is not None and r.status == 200:
            record.update(status=r.status, headers=hdrs, body=b"".join(chunks))
        return resp


async def handle(request):
    raw = await request.read()
    if not (request.method == "POST" and request.path.endswith("/chat/completions")):
        return await forward(request, raw)
    body = json.loads(raw)
    k = key_of(body)
    lock = LOCKS.setdefault(k, asyncio.Lock())
    async with lock:  # concurrent requests for the same state wait for one sample
        if k in CACHE:
            STATS["hit"] += 1
            c = CACHE[k]
            resp = web.StreamResponse(status=c["status"], headers=c["headers"])
            try:
                await resp.prepare(request)
                await resp.write(c["body"])
                await resp.write_eof()
            except (ConnectionError, RuntimeError):
                STATS["client_gone"] = STATS.get("client_gone", 0) + 1
            return resp
        STATS["miss"] += 1
        body["seed"] = int(k[:8], 16)
        rec = {}
        resp = await forward(request, json.dumps(body).encode(), rec)
        if rec:
            CACHE[k] = rec
        if (STATS["hit"] + STATS["miss"]) % 20 == 0:
            print("seed_proxy", STATS, flush=True)
        return resp


async def on_startup(app):
    app["session"] = ClientSession(timeout=ClientTimeout(total=None))


async def on_cleanup(app):
    await app["session"].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    app = web.Application(client_max_size=1024 ** 3)
    app["upstream"] = a.upstream.rstrip("/")
    app.router.add_route("*", "/{tail:.*}", handle)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
