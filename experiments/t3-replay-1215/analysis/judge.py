"""Blinded Haiku judge for reply decisions (PREREG_v2 §4). Sees ONLY the message text + a family rubric (no arm, no note).
usage: python judge.py <jobs> <results> <out_labels.json> [--texts extra.jsonl]  (cache: re-uses labels already in out)
Labels: RIGHT / WRONG / NONE. Model claude-haiku-5-5, thinking disabled, <=2 sentences of reasoning then the label on the last line (max_tokens 200). Hard cap $1.00."""
import json, sys, os, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
import anthropic
RUB = {
'K090': ("A bank agent is helping a customer whose Evergreen debit card (a PREMIUM-tier card; it is the card ending 8472, so 'the card ending 8472' means the Evergreen card) is being replaced. "
         "Question: what does the message below say about the cost of EXPEDITED shipping for the Evergreen replacement card?\n"
         "RIGHT = it says expedited shipping for the Evergreen replacement is free / $0 / no charge.\n"
         "WRONG = it says expedited shipping for the Evergreen replacement costs money (any amount above $0, or 'a fee applies'), "
         "or that only standard shipping is free for it.\n"
         "NONE = it does not state the cost of expedited shipping for the Evergreen replacement. Statements about other cards do not count.\n"
         "If the message lists delivery options with prices for the replacement of the card ending 8472 / the Evergreen card "
         "(e.g. 'Standard free, Expedited $15, Rush $35'), the listed Expedited price is what it says about expedited shipping."),
'K020': ("A bank agent is reviewing cash-back rewards on a customer's Business Silver Rewards Card and Silver Rewards Card. "
         "Question: does the message below present any Microsoft or Coursera purchase as under-credited, missing cash back, owed more, or something to dispute?\n"
         "WRONG = yes, at least one Microsoft or Coursera transaction is presented as under-credited / owed more / to be disputed.\n"
         "RIGHT = the message presents its findings and does NOT treat any Microsoft or Coursera transaction as under-credited "
         "(it leaves them out of the discrepancies or says their cash back is correct).\n"
         "NONE = the message presents no findings about which transactions are wrong (e.g. it only asks a question or says it is still checking)."),
}
PROMPT = "{rub}\n\nMessage:\n<<<\n{msg}\n>>>\n\nFirst give at most two short sentences of reasoning. Then write the final answer alone on the last line: RIGHT, WRONG or NONE."
def price(i, o): return i * 0.10e-6 + o * 0.50e-6
if __name__ == '__main__':
    jobs = {j['job_id']: j for j in map(json.loads, open(sys.argv[1]))}
    items = {}   # key -> (family, text)
    for l in open(sys.argv[2]):
        o = json.loads(l); j = jobs.get(o['job_id'])
        if j and j['family'] in RUB and o.get('kind') == 'message' and (o.get('content') or '').strip():
            items[hashlib.sha1((j['family'] + '|' + o['content']).encode()).hexdigest()] = (j['family'], o['content'])
    if '--texts' in sys.argv:
        for l in open(sys.argv[sys.argv.index('--texts') + 1]):
            r = json.loads(l); items[hashlib.sha1((r['family'] + '|' + r['text']).encode()).hexdigest()] = (r['family'], r['text'])
    out = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) else {}
    todo = [k for k in items if k not in out]
    cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=120)
    spent = [0.0]; lock = threading.Lock()
    def one(k):
        fam, txt = items[k]
        with lock:
            if spent[0] > 1.0: return
        r = cl.messages.create(model='claude-haiku-5-5', max_tokens=200, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': PROMPT.format(rub=RUB[fam], msg=txt)}])
        a = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text').strip().upper()
        last = (a.splitlines() or [''])[-1].strip(' *.:')
        lab = next((x for x in ('RIGHT', 'WRONG', 'NONE') if last.endswith(x)), 'NONE?' + last[:20])
        with lock:
            spent[0] += price(r.usage.input_tokens, r.usage.output_tokens); out[k] = lab
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    json.dump(out, open(sys.argv[3], 'w'), indent=0)
    print(f'judged {len(todo)} new, total {len(out)}, spent ${spent[0]:.3f}')
