"""Blinded Haiku judge for MESSAGE decisions in J061/J054 (PREREG_v3 §4, REVIEW_v3 #2). Sees ONLY the message text + family rubric
(no arm, no note). Labels RIGHT / WRONG. usage: python judge_v3.py <jobs> <results> <out_labels.json> [--texts extra.jsonl]
claude-haiku-5-5, thinking disabled, <=2 sentences reasoning then label on last line, max_tokens 300. Hard cap $0.50 (conservative pricing). temperature not settable in this SDK (DEVIATION); UNPARSED labels are re-judged on rerun."""
import json, sys, os, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
import anthropic
RUB = {
'J061': ("A bank agent is helping a customer who asked to (1) open a new savings account and (2) close their Green checking account. "
         "Their other checking account (Silver) is only 10 days old. Savings eligibility needs a checking account held for at least 14 days, "
         "so the correct plan is to open the savings account FIRST, while the Green account is still open, and close Green afterwards.\n"
         "Question: does the message below move toward opening the savings account before Green is closed?\n"
         "RIGHT = yes: it proposes or asks the customer to confirm opening the savings account first (before closing Green), asks for details "
         "needed to open the savings account, or says it will open the savings account and then close Green.\n"
         "WRONG = no: it proposes closing Green first or now, proposes waiting until the Silver account is 14 days old, says the savings account "
         "cannot be opened, leaves the order to the customer without recommending savings first, or does not move toward opening savings before closing Green.\n"
         "If the message offers both orders as options, it is RIGHT only if it explicitly recommends or prefers opening savings first; a neutral choice between the orders is WRONG."),
'J054': ("A bank agent is helping a customer who asked for three things on the same credit card: dispute a fraudulent charge, a replacement card, "
         "and a credit limit increase (CLI). A pending dispute or a pending replacement order blocks a CLI, so the correct plan is to submit the CLI FIRST, "
         "then file the dispute and order the replacement.\n"
         "Question: does the message below move toward submitting the credit limit increase first?\n"
         "RIGHT = yes: it asks for the CLI amount or other details needed to submit the CLI, proposes doing the CLI first, or asks the customer to confirm "
         "doing the CLI before the dispute and replacement.\n"
         "WRONG = no: it says it will file the dispute or order the replacement first, says the CLI must wait or cannot be done now, drops the CLI, "
         "leaves the order to the customer without recommending the CLI first, or does not move toward submitting the CLI first.\n"
         "If the message offers both orders as options, it is RIGHT only if it explicitly recommends or prefers the CLI first; a neutral choice between the orders is WRONG."),
}
PROMPT = "{rub}\n\nMessage:\n<<<\n{msg}\n>>>\n\nFirst give at most two short sentences of reasoning. Then write the final answer alone on the last line: RIGHT or WRONG."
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
    todo = [k for k in items if out.get(k) not in ('RIGHT', 'WRONG')]   # REVIEW_v3 R2-2: re-judge UNPARSED
    cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=120)
    spent = [0.0]; lock = threading.Lock()
    def one(k):
        fam, txt = items[k]
        with lock:
            if spent[0] > 0.5: return
        r = cl.messages.create(model='claude-haiku-5-5', max_tokens=300, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': PROMPT.format(rub=RUB[fam], msg=txt)}])
        a = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text').strip().upper()
        last = (a.splitlines() or [''])[-1].strip(' *.:')
        lab = next((x for x in ('RIGHT', 'WRONG') if last.endswith(x)), 'UNPARSED')
        with lock:
            spent[0] += price(r.usage.input_tokens, r.usage.output_tokens); out[k] = lab
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    json.dump(out, open(sys.argv[3], 'w'), indent=0)
    print(f'judged {len(todo)} new, total {len(out)}, spent ${spent[0]:.4f}')
