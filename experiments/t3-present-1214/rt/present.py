"""t3-present (PREREG §2–3): trigger + note texts for the presentation-time draft rewrite.

Inputs are ONLY the live tau2 DB (toolkit.db) and the policy documents. Never the task / gold.
Arms: A0 (no rewrite), B (rewrite, neutral filler), D (verbatim doc-029 tier blocks + tier-membership lines), F (computed
per-account fee table). Tables below are copied from experiments/t3-causal-1214/mech_debit.py (verified 12/12 on
train+diag gold fees); only its module-level TIER_OF parse is reused here, never its __main__ block.
"""
import glob
import json
import os
import re

DOCS = "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents"
DOC029 = DOCS + "/doc_bank_accounts_bank_accounts_(general)_029.json"
TRIG = re.compile(r"\b(expedited|rush)\b|\b(delivery|shipping)\s+(option|speed|method|choice)s?\b", re.I)
TOOL = "internal_policy_check"
HEADER = ("[Internal bank system note - not visible to the customer.] Your previous reply was held back and not sent. "
          "Write the reply you will send to the customer now.")
FILLER_UNIT = "No additional details are attached to this note. "
B_LEN = 960  # frozen: median F-body length on the frozen DB over the stage-1 tasks (printed by freeze_texts.py)

TIER_OF = {}
_TIER_LINE = {}  # level -> first verbatim doc line that lists it in a "<TIER> TIER (...)" group
for _f in sorted(glob.glob(DOCS + "/*.json")):
    _c = json.load(open(_f)).get("content") or ""
    for _m in re.finditer(r"(ENTRY|MID|PREMIUM|ELITE) TIER \(([^)]*(?:\([^)]*\)[^)]*)*)\)", _c):
        _ls = _c.rfind("\n", 0, _m.start()) + 1
        _le = _c.find("\n", _m.end())
        _line = _c[_ls:_le if _le >= 0 else len(_c)].strip()
        for _name in re.split(r",\s*", _m.group(2)):
            _name = re.sub(r"\s*\(.*?(\)|$)", "", _name).strip()
            if _name:
                TIER_OF.setdefault(_name, set()).add(_m.group(1))
                _TIER_LINE.setdefault(_name, _line)
DELIV = {"ENTRY": {"STANDARD": 0}, "MID": {"STANDARD": 0, "EXPEDITED": 15},
         "PREMIUM": {"STANDARD": 0, "EXPEDITED": 0, "RUSH": 35}, "ELITE": {"STANDARD": 0, "EXPEDITED": 0, "RUSH": 0}}
DESIGN = {"ENTRY": {"CLASSIC": 0, "PREMIUM": 10, "CUSTOM": 25}, "MID": {"CLASSIC": 0, "PREMIUM": 10, "CUSTOM": 25},
          "PREMIUM": {"CLASSIC": 0, "PREMIUM": 0, "CUSTOM": 15}, "ELITE": {"CLASSIC": 0, "PREMIUM": 0, "CUSTOM": 0}}
LIMITS = {  # doc 029, same section
    "ENTRY": "Max 2 replacements per rolling 12 months ($25 excess replacement fee above that); 48-hour waiting period after card closure before a replacement can be ordered.",
    "MID": "Max 3 replacements per rolling 12 months ($15 excess replacement fee above that); no waiting period.",
    "PREMIUM": "Max 5 replacements per rolling 12 months (above that: must wait, no fee option); no waiting period.",
    "ELITE": "Unlimited replacements; no waiting period."}


def _doc029_blocks():
    """{(section, tier): verbatim block} for section in ('ship', 'design')."""
    c = json.load(open(DOC029))["content"]
    i_ship, i_des, i_end = c.index("Replacement Limits and Shipping Fees by Tier"), c.index("Card Design Fees by Tier"), c.index("How to Check Replacement History")
    out = {}
    for sec, txt in (("ship", c[i_ship:i_des]), ("design", c[i_des:i_end])):
        for m in re.finditer(r"(ENTRY|MID|PREMIUM|ELITE) TIER:\n(?:- .*\n?)+", txt):
            out[(sec, m.group(1))] = m.group(0).strip()
    return out


BLOCKS = _doc029_blocks()


def find_user_id(actions):
    """Most recent user_id the agent passed in an executed tool call (bridge actions, kind=invoke)."""
    uid = None
    for a in actions:
        if a.get("kind") != "invoke":
            continue
        args = a.get("arguments") or {}
        if isinstance(args.get("arguments"), str):
            try:
                inner = json.loads(args["arguments"])
                if isinstance(inner, dict):
                    args = {**args, **inner}
            except Exception:
                pass
        if isinstance(args.get("user_id"), str) and args["user_id"]:
            uid = args["user_id"]
    return uid


def checking_accounts(db, uid):
    tbl = db.model_dump().get("accounts") or {}
    rows = tbl.get("data", tbl) if isinstance(tbl, dict) else {}
    return [(aid, r) for aid, r in sorted(rows.items())
            if isinstance(r, dict) and r.get("user_id") == uid and str(r.get("class", "")).lower() == "checking"]


def _tier(level):
    t = TIER_OF.get(level or "", set())
    return next(iter(t)) if len(t) == 1 else None


def f_body(db, actions):
    uid = find_user_id(actions)
    if not uid:
        raise ValueError("no user_id yet")
    accts = checking_accounts(db, uid)
    if not accts:
        raise ValueError(f"no checking accounts for {uid}")
    lines = []
    for aid, r in accts:
        t = _tier(r.get("level"))
        if t is None:
            raise ValueError(f"unmapped level {r.get('level')!r}")
        d = DELIV[t]
        deliv = ", ".join(f"{o} ${d[o]}" if o in d else f"{o} not available" for o in ("STANDARD", "EXPEDITED", "RUSH"))
        des = ", ".join(f"{o} ${v}" for o, v in DESIGN[t].items())
        lines.append(f"- {aid} ({r.get('level')}) -> {t} tier. Delivery: {deliv}. Design: {des}. {LIMITS[t]}")
    return ("Replacement-card facts for this customer's checking accounts (computed from the account records and the "
            "replacement policy):\n" + "\n".join(lines)), uid


def d_body(db, actions):
    uid = find_user_id(actions)
    if not uid:
        raise ValueError("no user_id yet")
    accts = checking_accounts(db, uid)
    if not accts:
        raise ValueError(f"no checking accounts for {uid}")
    levels, tiers = [], []
    for _, r in accts:
        t = _tier(r.get("level"))
        if t is None:
            raise ValueError(f"unmapped level {r.get('level')!r}")
        if r.get("level") not in levels:
            levels.append(r.get("level"))
        if t not in tiers:
            tiers.append(t)
    order = ["ENTRY", "MID", "PREMIUM", "ELITE"]
    tiers.sort(key=order.index)
    member = []
    for lv in levels:
        ln = _TIER_LINE.get(lv)
        if ln and ln not in member:
            member.append(ln)
    parts = ["Relevant policy excerpts (verbatim):"] + member + ["Replacement Limits and Shipping Fees by Tier:"]
    parts += [BLOCKS[("ship", t)] for t in tiers] + ["Card Design Fees by Tier:"] + [BLOCKS[("design", t)] for t in tiers]
    return "\n".join(parts), uid


def b_body():
    n = -(-B_LEN // len(FILLER_UNIT))
    return (FILLER_UNIT * n)[:B_LEN].rstrip()


def note(arm, db, actions):
    """(note text, record). Never returns None: F/D failures fall back to the B body and log f_error."""
    rec = {"arm": arm}
    body = None
    if arm in ("F", "D"):
        try:
            body, rec["user_id"] = (f_body if arm == "F" else d_body)(db, actions)
        except Exception as e:
            rec["f_error"] = repr(e)
    if body is None:
        body = b_body()
    txt = HEADER + "\n\n" + body
    rec["note"] = txt
    return txt, rec


def items(note_text, call_id):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
                "name": TOOL, "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": note_text}]


def cfg():
    c = os.environ.get("TAU3_PRESENT")
    if not c:
        return None
    return json.load(open(c[1:])) if c.startswith("@") else json.loads(c)
