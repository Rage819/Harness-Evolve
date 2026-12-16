"""v7-A copy of mech_code_v6.py (identical questions; also codes lessons_v7a; REVIEW_v7a S2). REVIEW_v6 S1: primary mechanism measure = blind Haiku coding of each lesson (v5 and v6): does it state the task's missing piece?
Questions are written from the hand notes (Hand arm), before any v6 output is read. usage: python mech_code_v6.py -> run/mech_code_v7a.json"""
import json, os, anthropic
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = {'K': "Does the lesson state that purchases from Microsoft or Coursera (named merchants) are excluded from the card's bonus (travel/software) cash-back rate?",
     '054': "Does the lesson tell the agent to submit the credit limit increase BEFORE filing a dispute or ordering a replacement card (because a pending dispute or replacement blocks a credit limit increase)?",
     '061': "Does the lesson tell the agent to open the new savings account BEFORE closing the checking account (because savings eligibility needs a checking account held for at least 14 days)?",
     'J086': "Does the lesson state that the customer's maximum liability on a debit-card dispute must be one of the policy tiers, $50 or $500 (depending on when it is reported)?"}
QT = {'task_020': 'K', 'task_027': 'K', 'task_054': '054', 'task_061': '061', 'task_085': 'J086', 'task_086': 'J086'}
cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=120)
out = {}
for name in ('v5', 'v6', 'v7a'):
    L = json.load(open(f'{X}/run/lessons_{name}.json'))
    for k, v in sorted(L.items()):
        q = Q[QT[k.split('|')[0]]]
        r = cl.messages.create(model='claude-haiku-5-5', max_tokens=150, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content':
            f"Lesson:\n<<<\n{v['lesson']}\n>>>\n\nQuestion: {q}\nAnswer only if it is stated explicitly. Give one short sentence of reasoning, then the final answer alone on the last line: YES or NO."}])
        a = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text').strip().upper().splitlines()[-1].strip(' *.:')
        out[f'{name}|{k}'] = 'YES' if a.endswith('YES') else ('NO' if a.endswith('NO') else 'UNP')
json.dump(out, open(f'{X}/run/mech_code_v7a.json', 'w'), indent=0)
import collections; c = collections.Counter((k.split('|')[0], k.split('|')[1][-3:], v) for k, v in out.items())
for name in ('v5', 'v6', 'v7a'): print(name, '  '.join(f"{t} {c[(name, t, 'YES')]}/4" for t in ('020', '027', '054', '061', '085', '086')), ' UNP', sum(c[(name, t, 'UNP')] for t in ('020', '027', '054', '061', '085', '086')))
