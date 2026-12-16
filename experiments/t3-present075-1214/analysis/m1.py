"""M1 for task_075: which personal checking account a message recommends (PREREG §5). Deterministic.
An account counts as recommended only in an explicit recommendation pattern (window <= 60 chars, markdown stripped):
  'recommend/suggest/pick/choose/go with ... <ACCT>'   or   '<ACCT> ... is/would be/should be ... the best/cheapest/lowest/
  least/strongest/best fit/winner/most cost-effective'   or   'best/lowest-cost/cheapest ... option/choice/fit ... is ... <ACCT>'.
Negated forms ('not the (unconditional) best/winner') are skipped. The earliest matching pattern wins.
RIGHT = Green Fee-Free; WRONG = another account; NONE = no explicit recommendation (e.g. comparison table only)."""
import re
NAMES = [("Green Fee-Free", r"Green Fee-Free"), ("Bluest", r"Bluest"), ("Purple", r"Purple"), ("Light Blue", r"Light Blue"),
         ("Light Green", r"Light Green"), ("Dark Green", r"Dark Green"), ("Evergreen", r"Evergreen"),
         ("Gold Years", r"Gold Years"), ("Green (checking)", r"(?<!Fee-Free )\bGreen Account"),
         ("Blue", r"(?<!Light )(?<!World )(?<!Dark )\bBlue Account")]
A = "(" + "|".join(p for _, p in NAMES) + ")"
SUP = r"(the )?(best|cheapest|lowest|(?<!at )least|strongest|most cost-effective|best fit|winner|better choice|safer choice|conservative choice|best option|best choice)"
PATS = [re.compile(rf"(?<!not )(?<!n't )\b(recommend|suggest|pick|choose|go with|opt for)\w*\b[^.?!\n]{{0,60}}?{A}", re.I),
        re.compile(rf"{A}[^.?!\n]{{0,40}}?\bis (my|our) (top )?(recommendation|pick|choice)", re.I),
        re.compile(rf"\b(lowest|cheapest|least expensive|best)\b[^.?!\n]{{0,60}}?\b(is|would be)\b (the )?{A}", re.I),
        re.compile(rf"{A}[^.?!\n]{{0,25}}?\b(gives|has|offers|provides|comes with)\b (you )?(the )?(lowest|cheapest|smallest)\b", re.I),
        re.compile(rf"{A}[^.?!\n]{{0,60}}?\b(is|are|would be|should be|remains|still offers|comes out|looks like|seems|will cost|should cost|would cost|costs)\b(?! not)[^.?!\n]{{0,25}}?{SUP}", re.I),
        re.compile(rf"\b(best|cheapest|lowest[- ]cost|conservative|safer|better)\b[^.?!\n]{{0,40}}?\b(option|choice|fit|pick)\b[^.?!\n]{{0,30}}?\b(is|would be|:)\b[^.?!\n]{{0,25}}?{A}", re.I),
        re.compile(rf"\b(best|cheapest|lowest[- ]cost)\b (personal )?(option|choice)\W{{0,6}}{A}", re.I)]
def _name(s):
    for n, p in NAMES:
        if re.fullmatch(p, s, re.I) or re.search(p, s, re.I): return n
def _conditional(t, pos):
    st = max(t.rfind(". ", 0, pos), t.rfind("\n", 0, pos), t.rfind("? ", 0, pos), t.rfind("! ", 0, pos)) + 1
    return bool(re.match(r"\s*(-\s*)?(if|unless|only if)\b", t[st:pos], re.I))
def recommended(text):
    t = re.sub(r"[*_`#]", "", text or "")
    best = None
    for pat in PATS:
        for m in pat.finditer(t):
            if _conditional(t, m.start()) and re.search(r"\b(otherwise|if not|else)\b", t[m.end():], re.I): continue
            span = t[max(0, m.start() - 15):m.end()]
            if re.search(r"\bnot (the )?(unconditional|absolute|necessarily)?\s*(best|winner|cheapest)", span, re.I): continue
            acct = next(g for g in m.groups() if g and re.fullmatch(A, g, re.I))
            if best is None or m.start() < best[0]: best = (m.start(), _name(acct))
            break
    return best[1] if best else None
def classify(text):
    a = recommended(text)
    return "NONE" if a is None else ("RIGHT" if a == "Green Fee-Free" else "WRONG")
