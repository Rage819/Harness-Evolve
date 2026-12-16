# τ³ banking h0 failure mechanisms (12-14 ~23:00)

**Scope.** 216 failed h0 runs (338 runs in total), 51 tasks; every run is labelled.
- 4 sub-agents applied MECH_RUBRIC.md; the files are `mech_0..3.json`.
- I labelled `mech_known.json` (075/090/039/085/086) myself from the earlier checks.
- Spot-checked: 061 J and 074 J.

## Primary labels (share of failed runs)

| Label | Runs | Share |
|---|---|---|
| A-pol: gold not derivable from the policy | 63 | 29% |
| J: rule in context, misapplied | 37 | 17% |
| P: process, mostly KB-search loops to max_steps | 33 | 15% |
| U: user-simulator deviation | 30 | 14% |
| K: info never retrieved | 25 | 12% |
| A-obj: request has two readings | 17 | 8% |
| G: grader artefact | 10 | 5% |
| X: unclear | 1 | <1% |

Grouped:
- gold not derivable (A-pol + A-obj): 37%
- benchmark artefacts (U + G): 19%
- decision errors the method can target (K + J): 29%, i.e. 18% of all runs
- process (P): 15%

**Sensitivity.**
- 046: 7 runs are A-pol under a literal reading of the docs. Under a strict reading they are J, which gives J 44 and A-pol 56.
- 083: labelled G; by substance it would be A-pol/A-obj.

**Where K and J sit.**
- K by task: 020(6) 100(5) 027(3) 003(3) 097(2) 080(2) 079(2) 090(1) 068(1).
- J by task: 086(8, liability written outside {50,500}) 074(6, net fee arithmetic) 061(5, closes before the 14-day savings tenure rule) 085(3) 054(3, credit increase while pending disputes block it) 075(2) 002(2), and 1 each in 8 other tasks.

**Correction to the 12-14 F2 drop.** 086 and part of 085 are J: the liability value is outside the allowed set under every reading. Only the 50-vs-500 choice needs the statement date.
