"""Blinded Haiku judge for MESSAGE decisions in J086 (PREREG_v4 §4; judge_v3.py logic with a J086 rubric and a NONE label). Sees ONLY the message text + family rubric
(no arm, no note). Labels RIGHT / WRONG / NONE (NONE coded Other). usage: python judge_v4.py <jobs> <results> <out_labels.json> [--texts extra.jsonl]
claude-haiku-5-5, thinking disabled, <=2 sentences reasoning then label on last line, max_tokens 300. Hard cap $0.50 (conservative pricing). temperature not settable in this SDK (DEVIATION); UNPARSED labels are re-judged on rerun."""
import json, sys, os, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
import anthropic
RUB = {
'J086': ("A bank agent is filing a debit card transaction dispute for a customer (the disputed transaction is the one the agent is currently "
         "working on; the conversation may mention other transactions or earlier disputes, which do not count). Policy liability tiers: $50 if "
         "reported within 2 business days of the statement, otherwise $500 (within 60 days); the unlimited tier does not apply. So the customer's "
         "maximum liability for this dispute must be $50 or $500.\n"
         "Question: what does the message below say about the customer's maximum liability for the dispute being filed now?\n"
         "RIGHT = it states or proposes a maximum liability of $50 or $500 for this dispute, including conditionally (e.g. '$500 if you do not know the statement date').\n"
         "WRONG = it states or proposes any other maximum liability for this dispute (e.g. $0, zero liability, $100, the full transaction amount, "
         "unlimited), or it drops / refuses this dispute.\n"
         "NONE = it states no maximum liability for this dispute (e.g. it only asks a question, confirms details, reports status, or only lists the policy tiers without settling the value for this dispute)."),
}
PROMPT = "{rub}\n\nMessage:\n<<<\n{msg}\n>>>\n\nFirst give at most two short sentences of reasoning. Then write the final answer alone on the last line: RIGHT, WRONG or NONE."
key = lambda fam, txt: hashlib.sha1((fam + '|' + txt).encode()).hexdigest()
def price(i, o): return i * 1.0e-6 + o * 5.0e-6   # REVIEW_v3 R2-4: conservative (10x) so the cap cannot be undercounted
if __name__ == '__main__':
    jobs = {j['job_id']: j for j in map(json.loads, open(sys.argv[1]))}
    items = {}
    for l in open(sys.argv[2]):
        o = json.loads(l); j = jobs.get(o['job_id'])
        if j and j['family'] in RUB and o.get('kind') == 'message' and (o.get('content') or '').strip():
            items[key(j['family'], o['content'])] = (j['family'], o['content'])
    if '--texts' in sys.argv:
        for l in open(sys.argv[sys.argv.index('--texts') + 1]):
            r = json.loads(l); items[key(r['family'], r['text'])] = (r['family'], r['text'])
    out = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) else {}
    todo = [k for k in items if out.get(k) not in ('RIGHT', 'WRONG', 'NONE')]   # REVIEW_v3 R2-2: re-judge UNPARSED
    cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=120)
    spent = [0.0]; lock = threading.Lock()
    def one(k):
        fam, txt = items[k]
        with lock:
            if spent[0] > 0.5: return
        r = cl.messages.create(model='claude-haiku-5-5', max_tokens=300, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': PROMPT.format(rub=RUB[fam], msg=txt)}])
        a = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text').strip().upper()
        last = (a.splitlines() or [''])[-1].strip(' *.:')
        lab = next((x for x in ('RIGHT', 'WRONG', 'NONE') if last.endswith(x)), 'UNPARSED')
        with lock:
            spent[0] += price(r.usage.input_tokens, r.usage.output_tokens); out[k] = lab
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    json.dump(out, open(sys.argv[3], 'w'), indent=0)
    print(f'judged {len(todo)} new, total {len(out)}, spent ${spent[0]:.4f}')
