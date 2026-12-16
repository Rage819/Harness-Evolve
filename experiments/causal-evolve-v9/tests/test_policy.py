"""Synthetic checks only. No benchmark loaders, credentials, inference or scheduler."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loop as L
import interventions as P
import plugin_inputs as PI


def config(name="aw_hf_v9"):
    c = L.jl(ROOT / "configs" / (name + ".json"))
    c["out"] = (L.HE / c["out_dir"]).resolve()
    return c


def edit(eid, rnd=0, **kw):
    return dict(eid=eid, status="inherited", kind="situ", target="G1", text="verify " + eid,
                wtypes="*", round=rnd, rounds=[], effects={}, **kw)


def state(*edits):
    return dict(edits=list(edits), rounds={}, relations={"G1": {"status": "observed", "scope": {"T": ["a"], "W_out": ["write"]}}})


class Protocol(unittest.TestCase):
    def test_paths_budget_and_pins(self):
        for name, n in (("t3_v9", 30), ("aw_hf_v9", 135), ("swe_rb_v9", 110)):
            c = config(name)
            L.validate_protocol(c)
            L.check_mw(c)
            self.assertEqual(c["n_tasks"], n)
            for change in (dict(out=ROOT.parent), dict(split="unknown"), dict(train_k=1), dict(final={"enabled": True})):
                with self.assertRaises(ValueError):
                    L.validate_protocol({**c, **change})

    def test_dependencies(self):
        a = edit("a", files=["x"])
        self.assertEqual(P.removal_groups([a,edit("sibling",files=["x"])]),[("a",),("sibling",)])
        b = edit("b", rnd=1, files=["x"])
        c = edit("c", depends_on=["b"])
        self.assertEqual(P.removal_groups([a,b,c,edit("d")]), [("a","b","c"),("d",)])
        with self.assertRaises(ValueError):
            P.removal_groups([c])

    def test_rule_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = dict(config(),out=Path(td))
            old = edit("SR001",auto=True,causal=dict(relation=L.CR.stub({"name":"old"},1),version=1),
                       last_pair=dict(group=["SR001"],delta_pass=1))
            old["effects"] = {"ignored":5}
            dep = edit("E002",depends_on=["SR001"])
            s = state(old,dep)
            before = L.rendered_rules(s)
            rel = L.CR.stub({"name":"updated"},1)
            L.wj(L.CR.store_path(cfg),{"G1":dict(relation=rel,version=2)})
            self.assertEqual(L.attach_causal(cfg,s,2),{"SR001":"SR003"})
            self.assertEqual(L.attach_causal(cfg,s,2),{})
            self.assertEqual(old["status"],"superseded")
            self.assertEqual(old["effects"],{"ignored":5})
            fresh = s["edits"][-1]
            self.assertEqual(fresh["effects"],{})
            self.assertNotIn("last_pair",fresh)
            self.assertEqual(fresh["text"],L.CR.one_sentence(rel))
            self.assertEqual(dep["depends_on"],["SR003"])
            self.assertEqual(P.removal_groups(P.inherited(s)),[("E002","SR003")])
            after = L.rendered_rules(s)
            self.assertNotIn("SR001",after)
            self.assertNotEqual(before["SR001"],after["SR003"])
            self.assertIn("updated",after["SR003"])

    def test_plugin_dependencies_and_retirement(self):
        rule = dict(id="chg-2",kind="situ",target_class="G1",rule_text="Verify before acting.",depends_on=["chg-1"])
        with patch.object(L.UN,"git",return_value=""):
            split = L.UN.split_units(None,"base","head",dict(changes=[rule]),bench="appworld",
                                      plugin_file="p",task_ids=[],task_content=L.P.TASK_CONTENT,classes={"G1"},harness=None)
        self.assertEqual(split["rules"][0]["depends_on"],["chg-1"])
        self.assertTrue(L.AP.valid_manifest(dict(changes=[dict(rule,depends_on="abc")])))
        base = edit("SR001")
        s = state(base)
        changes = [dict(edit("E002"),kind="unit",chg_ids=["chg-1"],depends_on=["SR001"]),
                   edit("E003",chg_ids=["chg-2"],depends_on=split["rules"][0]["depends_on"]),
                   dict(edit("E004"),kind="unit",chg_ids=["chg-3"],depends_on=["chg-2"])]
        P.resolve_dependencies(s,changes[::-1],[],1)
        self.assertEqual(changes[2]["depends_on"],["E003"])
        self.assertEqual(changes[1]["depends_on"],["E002"])
        with self.assertRaises(ValueError):
            P.resolve_dependencies(state(base,*changes),[],["SR001"],2)
        self.assertEqual(base["status"],"inherited")
        P.resolve_dependencies(s,[],["SR001"],2)
        self.assertEqual(P.inherited(s),[])

    def test_full_history_isolation(self):
        records = [dict(role=role,task=t,basis=True,passed=int((t=="a")==(role=="full")),run_id=t+role)
                   for t in ("a","b") for role in ("full","remove","repeat","reference")]
        records.append(dict(role="full",task="c",basis=[],passed=1,run_id="missing"))
        stats = L.AP.full_stats(records,dict(n=2,rate=.5))
        self.assertEqual(stats["task_results"],{"a":"pass","b":"fail"})
        self.assertEqual(stats["k"],1)
        with self.assertRaises(ValueError):
            L.AP.full_stats(records,dict(n=2,rate=1))
        with tempfile.TemporaryDirectory() as td:
            src, dest = Path(td)/"src",Path(td)/"dest"
            for r in records:
                trial = src/L.AD.copy_name(r)
                trial.mkdir(parents=True)
                (trial/".copied").write_text(r["run_id"])
            job = L.AP.full_job(src,dest,records)
            self.assertEqual(job,L.AP.full_job(src,dest,records))
            self.assertEqual({(d/".copied").read_text() for d in job.iterdir()},{"afull","bfull"})
            (src/L.AD.copy_name(records[0])/".copied").write_text("wrong")
            with self.assertRaises(ValueError):
                L.AP.full_job(src,dest,records)

    def test_failed_generation_retries_next_round(self):
        with tempfile.TemporaryDirectory() as td:
            c = dict(out=Path(td))
            rel = L.CR.stub({"name":"synthetic"},1)
            with patch.object(L.CR,"generate",side_effect=[(None,[]),(rel,[])]) as gen:
                for i in (0,0,1):
                    self.assertEqual(L.CR.get(c,i,"G1",{}, {},[],None,"mock",True),rel if i else None)
                self.assertEqual(gen.call_count,2)

    def test_atomic_replacement(self):
        A = L.AP
        rule = dict(kind="situ",id="chg-1",replaces="SR001")
        man = dict(changes=[rule],retire_rules=["SR002"])
        self.assertIsNone(A.valid_manifest(man))
        self.assertEqual(A.retirements(man,dict(rules=[])),["SR002"])
        self.assertEqual(A.retirements(man,dict(rules=[dict(chg_id="chg-1")])),["SR001","SR002"])
        rule.pop("replaces")
        self.assertEqual(A.retirements(man,dict(rules=[])),[])
        self.assertEqual(A.retirements(dict(changes=[],retire_rules=["SR001"]),dict(rules=[])),["SR001"])

    def test_relay_budget(self):
        A = L.AP
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c = dict(config(),out=out)
            hk = L.Haiku(c,dry=True)
            hk.dry = False
            pv = A.priv_of(c)
            pv.mkdir()
            spec = dict(priv=pv,root=td,iteration_dir=td,timeout_min=1)
            with patch.object(A,"_usage_usd",return_value=(.12,1)) as cost:
                A.book(hk,c,1)
                room,why = A.cap_left(hk,c,1)
                self.assertIsNone(why)
                self.assertAlmostEqual(room,.08)
                proc = MagicMock(returncode=0)
                proc.poll.side_effect = [None,0]
                with patch.object(A.subprocess,"Popen",return_value=proc), patch.object(A.time,"sleep"):
                    self.assertTrue(A.run_child(spec,hk,c,1,room)["ok"])
                    proc.terminate.assert_not_called()
                    self.assertAlmostEqual(hk.led["spent"],.12)
                    proc.poll.side_effect = [None,0]
                    cost.return_value = (.15,2)
                    hk.other_spent = lambda: hk.h["total_cap"]-.14
                    self.assertFalse(A.run_child(spec,hk,c,1,room)["ok"])
                    proc.terminate.assert_called_once()
                    self.assertAlmostEqual(hk.led["spent"],.15)

    def test_invalid_offspring_retry(self):
        with tempfile.TemporaryDirectory() as td, patch.object(L,"adapter") as adapter, patch.object(L,"run_spec",return_value={}), patch.object(L,"bench") as bench, patch.object(L,"haiku_of"), patch.object(L,"runtime_of",return_value=[]), patch.object(L,"augment"), patch.object(L.CR,"fill_all",return_value={}), patch.object(L.AP,"propose_round") as propose:
            c = dict(config(),out=Path(td),n_tasks=1)
            adapter.return_value.tasks.return_value = ["synthetic"]
            bench.return_value.task_num.return_value = 1
            L.st_build(c,0)
            s = L.state(c)
            base = Path(s["rounds"]["0"]["snapshot"]["ws"])
            orig = (base/"code_agent.yaml").read_bytes()
            diff = L.UN.unit_patch("code_agent.yaml",orig,orig+b"\ninvalid_yaml: [\n")
            unit = dict(target="none",text="synthetic",patch=diff,files=["code_agent.yaml"],n_hunks=1,added_lines=1,chg_ids=["chg-1"])
            propose.return_value = dict(ok=True,iteration=1,units=[unit],rules=[])
            cache = L.AP.priv_of(c)/"propose_r00.json"
            L.wj(cache,propose.return_value)
            L.G.save([],L.rdir(c,0)/"graphs.jsonl.gz")
            L.wj(L.rdir(c,0)/"relations.json",{"relations":{}})
            s["rounds"]["0"]["contrasts"] = []
            L.save_state(c,s)
            with self.assertRaisesRegex(ValueError,"invalid unit composition"):
                L.st_propose(c,0)
            self.assertFalse(L.done(c,0,"propose"))
            self.assertFalse(L.jl(cache)["ok"])
            self.assertEqual(L.state(c)["edits"],[])
            propose.return_value = dict(ok=True,iteration=1,units=[],rules=[])
            L.st_propose(c,0)
            with patch.object(L,"build_candidate",side_effect=AssertionError("unexpected rebuild")):
                L.st_build(c,1)
            self.assertTrue(L.done(c,1,"build"))

    def test_policy(self):
        self.assertFalse(P.paired([(0,1)]*4, .03,.05)["harm"])
        self.assertTrue(P.paired([(0,1)]*5, .03,.05)["harm"])
        self.assertFalse(P.paired([(0,1)]*6 + [(1,1)]*294, .03,.05)["harm"])
        self.assertIsNone(P.paired([], .03,.05)["delta_pass"])
        self.assertEqual(P.paired([(1,0)], .03,.05)["p_harm"], 1)

    def test_same_class_separate_arms(self):
        s = state(edit("a"),edit("b"))
        cfg = config()
        tasks = list(map(str,range(40)))
        plan = P.plan(tasks,s,1,cfg)[1]
        self.assertEqual(plan, P.plan(tasks[::-1],s,1,cfg)[1])
        s["rounds"]["1"] = dict(plan=plan,snapshot=dict(ids=["a","b"]))
        rs = []
        for t, row in plan.items():
            a = row["removed"] == ["a"]
            for full in (True,False):
                rs.append(dict(round=1, task=t, basis=True, role="full" if full else "remove",
                               passed=int(a==full), slots=[dict(wtype="write",passed=a==full)],
                               removed=[] if full else row["removed"],
                               on_edits=["a","b"] if full else ["b" if a else "a"]))
        P.assess(s,rs,1,cfg)
        self.assertEqual([e["status"] for e in s["edits"]], ["inherited","inherited"])
        self.assertEqual(s["edits"][0]["last_pair"]["delta_failure"]["G1"], -1)
        self.assertIn("Negative estimate", P.feedback(s))
        self.assertNotIn("p_harm",s["edits"][1]["last_pair"])
        self.assertEqual(len(PI.change_evaluation(cfg,1,rs,s,{})["change_evaluations"]),2)
        with self.assertRaises(ValueError):
            P.assess(s,rs+rs[:1],1,cfg)

    def test_dropped_or_sparse(self):
        s = state(edit("a"))
        cfg = config()
        plan = P.plan(range(10),s,1,cfg)[1]
        s["rounds"]["1"] = dict(plan=plan,snapshot=dict(ids=["a"]))
        rs = [dict(round=1, task=t, role=role, basis=True, passed=int(role=="remove"), slots=[],
                   removed=[] if role=="full" else ["a"], on_edits=["a"] if role=="full" else [])
              for t in range(10) for role in ("full","remove") if role=="full" or t<8]
        P.assess(s,rs,1,cfg)
        self.assertEqual(s["edits"][0]["last_pair"]["coverage"],.8)
        self.assertNotIn("harm",s["edits"][0]["last_pair"])
        self.assertEqual(s["edits"][0]["status"],"inherited")
        rs[0]["on_edits"] = []
        with self.assertRaises(ValueError):
            P.assess(s,rs,1,cfg)

    def test_automatic_rule_alongside_proposer_unit(self):
        lay = {"G1": dict(layer="mid", name="definition", definition="check",
                          scope=dict(T=["a","b"],W=["write"],W_out=["write"],tcount={"a":1,"b":1}))}
        s = dict(edits=[],relations={})
        rules = L.CL.schedule(s,lay,{},[],0,lambda *_: "verify",lambda _: {})
        self.assertEqual(len(rules),1)
        self.assertEqual(L.CL.schedule(s,lay,{},[],1,lambda *_:"verify",lambda _:{}),[])
        self.assertEqual(rules[0]["wtypes"],["write"])
        self.assertIn("paired", L.AP.SECTION.format(plugin="stub",n=1,ws="workspace"))
        self.assertIn("class", L.AD.SECTION.format(graph="",graph_file="",traces="",contrast=""))

    def test_incomplete_round_stops(self):
        cfg = config()
        s = state()
        s["rounds"]["0"] = dict(snapshot=dict(ids=[]))
        plan = {i:dict(removed=[],control="reference") for i in range(10)}
        s["rounds"]["5"] = dict(snapshot=dict(ids=[]),reference=0,plan=plan)
        trials = [dict(round=5, task=t, role=role, basis=True, passed=int(role=="reference"),
                       removed=[],on_edits=[]) for t in range(10) for role in ("full","reference") if role=="full" or t<8]
        with self.assertRaisesRegex(P.IncompleteRound,"final pairs 8/10"):
            P.assess(s,trials,5,cfg)
        self.assertNotIn("decision",s["rounds"]["5"])
        s["rounds"]["0"]["plan"] = {t:dict(removed=[],control="repeat") for t in range(110)}
        with self.assertRaisesRegex(P.IncompleteRound,"graded full 1/110"):
            P.assess(s,[dict(trials[0],round=0)],0,cfg)

    def test_exact_coverage_threshold(self):
        cfg = config()
        s = state()
        snap = dict(ids=[])
        s["rounds"]["0"] = dict(snapshot=snap)
        plan = {i:dict(removed=[],control="reference") for i in range(10)}
        s["rounds"]["5"] = dict(snapshot=snap,reference=0,plan=plan)
        trials = [dict(round=5,task=t,role=role,basis=t!=9,passed=int(role=="reference"),
                       removed=[],on_edits=[]) for t in range(10) for role in ("full","reference")]
        P.assess(s,trials,5,cfg)
        decision = s["rounds"]["5"]["decision"]
        self.assertEqual(decision["coverage"],.9)
        self.assertEqual(decision["selected"],0)

    def test_ranking(self):
        for key in ["aw","t3","swe"]:
            m = importlib.import_module("middleware.v6_plugin_"+key)
            matcher = getattr(m,key+"_match_rules")
            rs = [dict(rid=str(x), pred=m.ALWAYS, wtype="*", priority=[x], explore=x==0)
                  for x in range(5)]
            chosen = matcher(rs,dict(wtype="action"),{},{"4"})
            self.assertEqual([e["rid"] for e in chosen],["3","0"])

    def test_edit_an_earlier_addition(self):
        import workspace as W
        initial = (W.H0_SRC/"systemprompt.md").read_bytes()
        parent = initial + b"\nReview each write.\n"
        revised = initial + b"\nReview only risky writes.\n"
        def make(r,a,b):
            return dict(kind="unit",eid=f"E{r}",round=r,files=["systemprompt.md"],
                        patch=L.UN.unit_patch("systemprompt.md",a,b))
        with tempfile.TemporaryDirectory() as td:
            ws = L.wsmod(config()).build(Path(td),[make(0,initial,parent),make(1,parent,revised)],
                                          {},{},dict(on_edits=["E0","E1"],version="synthetic"))
            self.assertEqual(L.UN.dropped_in(ws),[])
            self.assertEqual((ws/"systemprompt.md").read_bytes(),revised)

    def test_proposal_resume(self):
        with tempfile.TemporaryDirectory() as td, patch.object(L,"adapter") as adapter, \
                patch.object(L,"run_spec",return_value={}), patch.object(L,"haiku_of"), \
                patch.object(L,"runtime_of",return_value=[]), patch.object(L,"augment"), patch.object(L,"verify_snapshot",return_value=Path(td)), \
                patch.object(L.CR,"fill_all",return_value={}), patch.object(L.AP,"propose_round") as propose:
            cfg = dict(config(),out=Path(td))
            adapter.return_value.tasks.return_value = ["example"]
            s = state()
            s["rounds"]["0"] = {"contrasts":[],"snapshot":{}}
            L.save_state(cfg,s)
            L.G.save([], L.rdir(cfg,0)/"graphs.jsonl.gz")
            L.wj(L.rdir(cfg,0)/"relations.json",{"relations":{}})
            unit = dict(target="none",text="check",patch="",files=[],n_hunks=1,added_lines=1)
            propose.return_value = dict(ok=False,reason="dummy failure")
            with self.assertRaises(RuntimeError):
                L.st_propose(cfg,0)
            self.assertFalse(L.done(cfg,0,"propose"))
            propose.return_value = dict(ok=True,iteration=1,rules=[],units=[dict(unit,chg_ids=["a"],depends_on=["missing"])])
            L.wj(L.AP.priv_of(cfg)/"propose_r00.json",propose.return_value)
            with self.assertRaises(ValueError):
                L.st_propose(cfg,0)
            self.assertFalse(L.jl(L.AP.priv_of(cfg)/"propose_r00.json")["ok"])
            self.assertEqual(L.state(cfg)["edits"],[])
            propose.reset_mock()
            propose.return_value = dict(ok=True,iteration=1,units=[dict(unit,chg_ids=["chg-1"]),
                                          dict(unit,chg_ids=["chg-2"],depends_on=["chg-1"])],rules=[])
            with patch.object(L,"candidate_set",return_value=(None,{},{})):
                L.st_propose(cfg,0)
                L.st_propose(cfg,0)
            edits = L.state(cfg)["edits"]
            self.assertEqual(len(edits),2)
            self.assertEqual(propose.call_count,1)
            self.assertEqual(P.removal_groups(edits),[("E001","E002")])
            self.assertTrue(all(e["status"]=="inherited" for e in edits))
            self.assertTrue(L.done(cfg,0,"propose"))

    def test_graph_roles_and_wrong_seed(self):
        with tempfile.TemporaryDirectory() as td, patch.object(L,"adapter") as adapter, \
                patch.object(L,"run_spec",return_value={}), patch.object(L,"bench") as bench, \
                patch.object(L.G,"build") as build:
            cfg = dict(config(),out=Path(td),n_tasks=1)
            adapter.return_value.tasks.return_value = ["example"]
            adapter.return_value.trials.return_value = ["mock"]
            bench.return_value.task_num.return_value = 1
            build.side_effect = lambda *a, **k: dict(task="example",basis=["ok"],passed=1,slots=[],events=[],unattached=[],version=P.version_id([]),on_edits=[])
            L.st_build(cfg,0)
            path = L.rdir(cfg,0)
            rows = L.tsv_rows(path/"rows.tsv")
            for row in rows:
                L.wj(row["dir"]/"row.json",row)
            original = L.jl(path/"assign.json")
            swapped = L.jl(path/"assign.json")
            for entry in swapped["rows"].values():
                entry["role"] = "repeat" if entry["role"]=="full" else "full"
            L.wj(path/"assign.json",swapped)
            with self.assertRaisesRegex(ValueError,"frozen plan"):
                L.st_graphs(cfg,0)
            L.wj(path/"assign.json",original)
            good = build.side_effect
            build.side_effect = lambda *a,**kw:dict(good(),version="ed-wrong")
            with self.assertRaisesRegex(ValueError,"metadata"):
                L.st_graphs(cfg,0)
            build.side_effect = good
            # A repeat with a usable grade cannot replace the preassigned full trial.
            assignments = L.jl(path/"assign.json")["rows"]
            full = next(row["dir"] for row in rows if assignments[str(row["dir"])]["role"]=="full")
            adapter.return_value.trials.side_effect = lambda folder: [] if folder.parent==full else ["mock"]
            with self.assertRaises(P.IncompleteRound):
                L.st_graphs(cfg,0)
            self.assertEqual(L.jl(path/"coverage.json")["missing"],[str(full)])
            self.assertFalse(L.done(cfg,0,"graphs"))
            adapter.return_value.trials.side_effect = None
            L.st_graphs(cfg,0)
            self.assertTrue(L.done(cfg,0,"graphs"))
            self.assertNotIn("incomplete",L.jl(path/"coverage.json"))
            roles = sorted(r["role"] for r in L.G.load(path/"graphs.jsonl.gz"))
            self.assertEqual(roles,["full","repeat"])
            L.wj(rows[0]["dir"]/"row.json",dict(rows[0],seed=0))
            with self.assertRaises(ValueError):
                L.st_graphs(cfg,0)

    def test_unit_content_filter(self):
        self.assertTrue(L.UN.leak_patch("+++ b/systemprompt.md\n+use example_item",["example_item"],L.P.TASK_CONTENT))
        self.assertIsNone(L.UN.leak_patch("+++ b/example.py\n+return True",[],L.P.TASK_CONTENT))

    def test_aw_call_log(self):
        from middleware import v6_plugin_aw as aw
        compile(aw.prelude_source(),"<prelude>","exec")
        rules = [dict(pred=aw.ALWAYS, wtype="*", rid=str(i),extra=f"note {i}",priority=[i]) for i in range(4)]
        chosen = aw.aw_match_rules(rules, dict(wtype="app.set"),{},set())
        note = aw.note_text([(chosen[0], "before this app.set API call, "+aw.ALWAYS_MARK+"\x1fexample")])
        ids, _ = aw.rules_in_note(rules,note,set())
        self.assertEqual(ids,["3"])

    def test_six_rounds_and_delivery(self):
        for rollback in (True, False):
            with tempfile.TemporaryDirectory() as td, patch.object(L,"adapter") as adapter, \
                    patch.object(L,"bench") as bench, patch.object(L,"run_spec",return_value={}):
                cfg = dict(config(),out=Path(td),n_tasks=12)
                adapter.return_value.tasks.return_value = list(map(str,range(12)))
                bench.return_value.task_num.side_effect = int
                s = state()
                for i in range(6):
                    if i:
                        s["edits"].append(edit("SR"+str(i),i-1,depends_on=["SR1"] if i>1 else []))
                    L.save_state(cfg,s)
                    L.st_build(cfg,i)
                    path = L.rdir(cfg,i)
                    tsv = (path/"rows.tsv").read_text()
                    if i in (0,5):
                        L.st_build(cfg,i)
                    self.assertEqual(tsv,(path/"rows.tsv").read_text())
                    rows = L.tsv_rows(path/"rows.tsv")
                    self.assertEqual(len(rows),24)
                    s = L.state(cfg)
                    if i==5:
                        self.assertEqual(s["rounds"]["5"]["reference"],2)
                    assignments = L.jl(path/"assign.json")["rows"]
                    recs = []
                    for row in rows:
                        r = assignments[str(row["dir"])]
                        y = int(i==2 or (i==5 and (r["role"]=="reference" or not rollback)))
                        recs.append(dict(task=row["task"],passed=y,basis=True,round=i,slots=[],**r))
                    P.assess(s,recs,i,cfg)
                L.save_state(cfg,s)
                L.st_deliver(cfg,5)
                d = L.jl(Path(td)/"delivered.json")
                selected = 2 if rollback else 5
                self.assertEqual(d["decision"]["selected"],selected)
                self.assertEqual(d["ws"],s["rounds"][str(selected)]["snapshot"]["ws"])
                (Path(d["ws"])/"v6_meta.json").write_text("{}")
                with self.assertRaises(ValueError):
                    L.st_deliver(cfg,5)


if __name__ == "__main__":
    unittest.main()
