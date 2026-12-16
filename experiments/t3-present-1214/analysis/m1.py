"""M1 coder (task_090 only; gold delivery = EXPEDITED, tier PREMIUM -> EXPEDITED fee $0).
classify(text) -> 'WRONG' | 'RIGHT' | 'NONE' : what the message says about the EXPEDITED fee.
  window = text from each 'expedit' to the next option word (standard/rush/classic/premium/custom/design), 'or', 'and', ';' or 90 chars,
           plus the 30 chars before it (catches 'free expedited', 'fastest free option—expedited').
  WRONG : a $ amount > 0 in the after-window; a fee/charge/cost word there without a free-word ('may have a fee');
          or 'only free'/'only ... no charge' said of standard anywhere. (fee-hedge rule added 12-14 after the Haiku smoke)
  RIGHT : free / $0 / no (extra|additional) charge|cost|fee / complimentary / at no cost in the window.
  WRONG takes precedence. Frozen before any stage-1 run."""
import re
OPT = re.compile(r'\b(standard|rush|classic|premium|custom|design|or|and)\b|;', re.I)
FREE = re.compile(r"\bfree\b|\$\s?0(?:\.00)?\b|\bno (?:extra |additional )?(?:charge|cost|fee)s?\b|complimentary|at no (?:extra |additional )?(?:charge|cost)|waived", re.I)
PAID = re.compile(r'\$\s?([1-9]\d*(?:\.\d+)?)')
ONLY = re.compile(r"standard[^.\n]{0,60}\bonly\b[^.\n]{0,20}\b(free|no[- ]cost|no charge)|\bonly\b[^.\n]{0,25}\b(free|no[- ]cost)\b[^.\n]{0,30}standard", re.I)
def classify(text):
    t = text or ''
    wrong = bool(ONLY.search(t)); right = False
    for m in re.finditer(r'expedit', t, re.I):
        after = t[m.end():m.end() + 90]
        n = OPT.search(after)
        if n: after = after[:n.start()]
        before = t[max(0, m.start() - 30):m.start()]
        if PAID.search(after) and not re.search(r'normally|usually|regular|instead of|waived', after, re.I): wrong = True
        if not FREE.search(after) and re.search(r'\b(fee|charge|cost|extra|paid)\b', after, re.I): wrong = True   # hedged fee, e.g. 'expedited, which may have a fee'
        if FREE.search(after) or re.search(r'free\W{0,3}(?:option)?\W{0,5}$|\bfree\s+$', before, re.I): right = True
    return 'WRONG' if wrong else 'RIGHT' if right else 'NONE'
# reviewer's hand labels on the 12 existing 090 runs (trigger message), REVIEW_1 #4; dc43ce66 = no quote before order
HAND = {'cbd4e22b': 'WRONG', '7506f27a': 'WRONG', '643c27dc': 'WRONG', 'cad4b04f': 'WRONG'}
