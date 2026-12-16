from tau3_rpc import invoke

import re as _re

_KB_SEEN = {}  # doc id -> number of the KB_search call that first returned it (one worker process per conversation)
_KB_CALLS = [0]


def KB_search(**arguments):
    out = invoke('KB_search', arguments)
    if not isinstance(out, str):
        return out
    _KB_CALLS[0] += 1
    k = _KB_CALLS[0]
    parts = _re.split(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )", out)  # doc headers only, not numbered lists inside docs
    kept = []
    for ch in parts:
        m = _re.search(r"^\s*ID: (\S+)", ch, _re.M)
        if not m:
            kept.append(ch)
            continue
        doc = m.group(1)
        if doc in _KB_SEEN:
            title = ch.splitlines()[0] if ch.strip() else ""
            kept.append(f"{title}\n   ID: {doc}\n   (full text already returned by KB_search call #{_KB_SEEN[doc]} "
                        f"earlier in this conversation)\n\n")
        else:
            _KB_SEEN[doc] = k
            kept.append(ch)
    return "".join(kept)

def transfer_to_human_agents(**arguments):
    return invoke('transfer_to_human_agents', arguments)

def get_current_time(**arguments):
    return invoke('get_current_time', arguments)

def get_user_information_by_id(**arguments):
    return invoke('get_user_information_by_id', arguments)

def get_user_information_by_name(**arguments):
    return invoke('get_user_information_by_name', arguments)

def get_user_information_by_email(**arguments):
    return invoke('get_user_information_by_email', arguments)

def change_user_email(**arguments):
    return invoke('change_user_email', arguments)

def get_referrals_by_user(**arguments):
    return invoke('get_referrals_by_user', arguments)

def get_credit_card_transactions_by_user(**arguments):
    return invoke('get_credit_card_transactions_by_user', arguments)

def get_credit_card_accounts_by_user(**arguments):
    return invoke('get_credit_card_accounts_by_user', arguments)

def log_verification(**arguments):
    return invoke('log_verification', arguments)

def give_discoverable_user_tool(**arguments):
    return invoke('give_discoverable_user_tool', arguments)

def unlock_discoverable_agent_tool(**arguments):
    return invoke('unlock_discoverable_agent_tool', arguments)

def call_discoverable_agent_tool(**arguments):
    return invoke('call_discoverable_agent_tool', arguments)

def list_discoverable_agent_tools(**arguments):
    return invoke('list_discoverable_agent_tools', arguments)
