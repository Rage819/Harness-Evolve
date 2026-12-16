"""v5 automatic lesson writer (PREREG_v5.md, revised after REVIEW_v5). For each source task, run pool and half, Haiku reads k = 2 runs
of the task (runs of the pool sorted by trial dir: half a = first 2, b = next 2) with what the v9/AHE debugger gets per run: the transcript
(causal-evolve-v9 bench_t3.transcript, default cap 150k chars) and the grader text as the loop shows it (main-split2 verifier_summary.render
splices the failure summary in, then ahe_view keeps the last 4000 chars / 60 lines). Writes ONE reusable lesson (<= 120 words).
No task file, no hand notes, no knowledge of the replay contexts. 24 calls, written once, frozen in run/lessons_v5.json (hashed at once;
not read before the analysis). usage (tau2 venv, ANTHROPIC_API_KEY set): python lessons_v5.py ; hard cap $2 (conservative pricing).
DIAG tasks only (tau3-split/split.json "diagnostic")."""
import json, os, sys, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9')
import bench_t3 as B
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/main-split2')
import verifier_summary as VS   # REVIEW_v5 #1a: the v9 loop splices this failure summary into the verifier file before the debugger reads it
import anthropic
X = os.path.dirname(os.path.abspath(__file__))
TASKS = ['task_020', 'task_027', 'task_085', 'task_086', 'task_054', 'task_061']
POOLS = ['E1v2-h0-diag', 'orion-consist-E1v2h0']
PROMPT = """You maintain a memory of lessons for an AI customer-service agent at a bank. The agent talks to customers, searches the bank's \
knowledge base, and calls tools that read and change the bank's database.

Below are {n} runs of one customer task ({npass} passed, {nfail} failed). For each run you get the conversation transcript and the \
grader's report.

Write ONE lesson for the agent's memory that would help it avoid this kind of failure on OTHER tasks with a similar situation \
(different customers, possibly different products). At most 120 words, in exactly this format:
When: <a situation the agent can recognise during a conversation>
Do: <what the agent should do>
Why: <the bank policy reason>
Do not mention customer names, account or transaction IDs, or amounts specific to these runs. Output only the lesson.

{runs}"""
def run_block(i, r):
    d = Path(r['trial'])
    msgs = B.norm(json.loads((d / 'agent/nexau_in_memory_tracer.cleaned.json').read_text()))
    try: raw = (d / 'verifier/test-stdout.txt').read_text(errors='replace')
    except OSError: raw = ''
    view = VS.ahe_view(VS.render(raw)[0]) if raw.strip() else ''   # = what AHE's debugger reads after apply_tree (file copy, original untouched)
    return (f"=== Run {i} ({'PASSED' if r['passed'] else 'FAILED'}) ===\n--- transcript ---\n{B.transcript(msgs)}\n"   # REVIEW_v5 #1b: default cap 150k
            f"--- grader report ---\n{view or '(none)'}\n")
def price(i, o): return i * 1.0e-6 + o * 5.0e-6   # conservative
if __name__ == '__main__':
    inv = json.load(open(X + '/run/inventory_v5.json'))
    out_p = X + '/run/lessons_v5.json'
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=300)
    spent = [0.0]; lock = threading.Lock()
    def one(key):
        t, pool, half = key.split('|')
        rs = sorted([r for r in inv if r['tid'] == t and r['src'] == pool], key=lambda r: r['trial'])
        rs = rs[:2] if half == 'a' else rs[2:4]   # REVIEW_v5 #3/#11: k = 2 runs per lesson, as the real debugger; 2 lessons per (task, pool)
        body = '\n'.join(run_block(i + 1, r) for i, r in enumerate(rs))
        p = PROMPT.format(n=len(rs), npass=sum(r['passed'] for r in rs), nfail=sum(not r['passed'] for r in rs), runs=body)
        with lock:
            if spent[0] > 2.0: return
        m = cl.messages.create(model='claude-haiku-5-5', max_tokens=400, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': p}])
        txt = ''.join(b.text for b in m.content if getattr(b, 'type', '') == 'text').strip()
        with lock:
            spent[0] += price(m.usage.input_tokens, m.usage.output_tokens)
            out[key] = dict(lesson=txt, runs=[r['trial'] for r in rs], n_pass=sum(r['passed'] for r in rs), in_tokens=m.usage.input_tokens)
    todo = [f'{t}|{p}|{h}' for t in TASKS for p in POOLS for h in 'ab' if f'{t}|{p}|{h}' not in out]
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, todo))
    json.dump(out, open(out_p, 'w'), indent=1, ensure_ascii=False)
    print(f'wrote {len(todo)} lessons, total {len(out)}, spent <= ${spent[0]:.3f}')
