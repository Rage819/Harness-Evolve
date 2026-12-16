"""Task cards, part A (environment side): code-enforced ORDER dependencies among each task's gold write actions, computed by
executing the actions in the real tau2 banking environment (sandbox), not by an LLM. For every TRAIN|DIAG task (65; test never loaded):
  - gold writes W = gold actions that change state (all but log_verification / unlock / give / reads), in gold order;
  - baseline: run the full gold sequence from the initial state; record which gold writes succeed;
  - for every pair i < j: move w_i to right after w_j (all other gold writes keep their order):
        NEG(j -> i)  if w_i succeeds in the baseline but fails after w_j  (doing j first breaks i's precondition);
    and drop w_i (others kept), then execute w_j:
        POS(i -> j)  if w_j succeeds in the baseline but fails without w_i  (i is needed for j).
Success = the tool result does not start with / contain 'Error'. usage (tau2 venv): python sandbox.py -> run/order_deps.json"""
import json, re, sys, os, copy, traceback, io, contextlib
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-replay-1215')
import envtool as E
from tau2.data_model.message import ToolCall
NONWRITE = ('log_verification', 'unlock_discoverable_agent_tool', 'give_discoverable_user_tool', 'KB_search', 'get_', 'list_', 'transfer_to_human_agents')
def inner(a):
    n = a['name']; args = a.get('arguments') or {}
    if n == 'call_discoverable_agent_tool': return str(args.get('agent_tool_name'))
    if n == 'call_discoverable_user_tool': return str(args.get('discoverable_tool_name'))
    return n
def is_write(a):
    n = inner(a); return not n.startswith(NONWRITE) and a['name'] not in NONWRITE
def fresh(tid):
    t = E.load_task(tid); env = E.get_environment(retrieval_variant='bm25', task=t); init = t.initial_state
    env.set_state(init.initialization_data if init else None, init.initialization_actions if init else None, [], strict=False)
    return t, env
def do(env, a, k):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
          r = env.get_response(ToolCall(id=f'sb{k}', name=a['name'], arguments=a.get('arguments') or {}, requestor=a.get('requestor', 'assistant'))).content
    except Exception as e: r = f'Error: {e}'
    return r, not (str(r).strip().startswith('Error') or 'Error:' in str(r)[:200])
def run_seq(tid, seq):
    _, env = fresh(tid); out = []
    for k, a in enumerate(seq): out.append(do(env, a, k))
    return out
def enablers(G): return [a for a in G if not is_write(a) and a['name'] in ('unlock_discoverable_agent_tool', 'give_discoverable_user_tool', 'log_verification')]
def analyse(tid):
    t = E.load_task(tid); G = [a for a in (t.evaluation_criteria.actions or [])] if t.evaluation_criteria else []
    G = [a.model_dump() if hasattr(a, 'model_dump') else a for a in G]
    for a in G:
        if isinstance(a.get('arguments'), str): a['arguments'] = json.loads(a['arguments'])
    en = enablers(G); W = [a for a in G if is_write(a)]
    base = run_seq(tid, en + W); bok = [ok for _, ok in base[len(en):]]
    res = dict(tid=tid, writes=[inner(a) for a in W], base_ok=bok, base_err=[r[:160] for (r, ok) in base[len(en):] if not ok], neg=[], pos=[])
    for i in range(len(W)):
        for j in range(i + 1, len(W)):
            # NEG(j -> i): variant A = state after W[:i], then w_j, then w_i; if w_j cannot run there, variant B keeps the other
            # gold writes between i and j. Counted only if w_j itself succeeded in that run (so the effect is w_j's).
            rA = run_seq(tid, en + W[:i] + [W[j], W[i]])
            if rA[-2][1]: r1, via = rA, 'A'
            else: r1, via = run_seq(tid, en + W[:i] + W[i + 1:j] + [W[j], W[i]]), 'B'
            if bok[i] and r1[-2][1] and not r1[-1][1]: res['neg'].append(dict(X=inner(W[j]), Y=inner(W[i]), i=i, j=j, via=via, err=r1[-1][0][:200]))
            # POS(i -> j): drop w_i, keep the other gold writes before j
            r2 = run_seq(tid, en + W[:i] + W[i + 1:j] + [W[j]])
            if bok[j] and not r2[-1][1]: res['pos'].append(dict(X=inner(W[i]), Y=inner(W[j]), i=i, j=j, err=r2[-1][0][:200]))
    return res
def safe(tid):
    try: return analyse(tid)
    except Exception: return dict(tid=tid, error=traceback.format_exc()[-600:])
if __name__ == '__main__':
    tids = sorted(E.OK) if len(sys.argv) < 2 else sys.argv[1:]
    from multiprocessing import Pool
    with Pool(int(os.environ.get('NPROC', '1'))) as pool: rs = pool.map(safe, tids, chunksize=1)
    out = {r['tid']: r for r in rs}
    for tid in tids:
        r = out[tid]; print('SUMMARY', tid, len(r.get('writes', [])), 'base_fail', r.get('base_ok', []).count(False), 'neg', len(r.get('neg', [])), 'pos', len(r.get('pos', [])), 'ERR' if 'error' in r else '', flush=True)
    json.dump(out, open('run/order_deps.json' if len(sys.argv) < 2 else 'run/order_deps_test.json', 'w'), indent=1)
