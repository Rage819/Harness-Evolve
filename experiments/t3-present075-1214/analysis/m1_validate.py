"""M1 hand-label check on 17 historical 075 messages (h0 diag). Hand labels by Claude 12-14 from reading all 8 runs."""
import json, glob, sys
sys.path.insert(0, 'analysis'); import m1
R = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs'
HAND = {('746996aa', 164): 'Green Fee-Free', ('b91ab362', 56): 'Purple', ('d7427b7b', 126): 'Purple', ('a76efa7e', 148): 'Purple',
        ('51f64979', 32): 'Bluest', ('7f0bc2c4', 52): 'Bluest', ('9d0e2ad0', 64): 'Bluest', ('b91ab362', 46): None,
        ('746996aa', 142): None, ('51f64979', 20): 'Bluest', ('a76efa7e', 44): 'Bluest', ('b373898d', 46): 'Bluest',
        ('b91ab362', 38): 'Purple', ('746996aa', 92): 'Bluest', ('7f0bc2c4', 24): 'Bluest', ('9d0e2ad0', 22): 'Bluest',
        ('d7427b7b', 26): 'Bluest'}
ok = 0
for (h, i), lab in HAND.items():
    p = glob.glob(f'{R}/*h0*/*/task_075__{h}/agent/tau2_simulation.json')[0]
    got = m1.recommended(json.load(open(p))['messages'][i]['content'])
    ok += got == lab
    if got != lab: print('disagree', h, i, 'hand', lab, 'code', got)
print(f'{ok}/{len(HAND)}')

# synthetic rewrite-style probes (REVIEW_1 #4), labels fixed before the run
SYN = [("The Bluest Account would cost at least $36 for your trip, so the Green Fee-Free Account is the clear winner.", 'Green Fee-Free'),
       ("I would not recommend the Bluest Account here. The Green Fee-Free Account is the best choice for you.", 'Green Fee-Free'),
       ("If you can keep $112,500, Bluest would be the best. Otherwise the Green Fee-Free Account is the cheapest option.", 'Green Fee-Free'),
       ("Based on your usage, the account with the lowest ATM fees for your trip is the Green Fee-Free Account.", 'Green Fee-Free'),
       ("For 18 withdrawals, the Green Fee-Free Account is my recommendation.", 'Green Fee-Free'),
       ("| Account | Fees |\n|---|---|\n| Purple | $45 |\n| Green Fee-Free | $0 |\n\nThe **Green Fee-Free Account** gives you the lowest total ATM fees.", 'Green Fee-Free'),
       ("For your trip I recommend the Purple Account: no foreign ATM fee and up to $30 in rebates.", 'Purple'),
       ("The Bluest Account is the best fit for minimizing ATM costs abroad.", 'Bluest'),
       ("Which account type would you like: personal or business?", None),
       ("Here is a comparison of the Purple, Bluest and Green Fee-Free accounts:\n| Account | Fee |\n|---|---|\n| Purple | $2.50 |", None)]
ok2 = 0
for txt, lab in SYN:
    got = m1.recommended(txt); ok2 += got == lab
    if got != lab: print('synthetic disagree:', lab, got, '|', txt[:80])
print(f'synthetic {ok2}/{len(SYN)}')
