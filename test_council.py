import json, pathlib, tempfile, subprocess, unittest
from council import *
class CouncilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards=load_cards(ROOT/"corpus.json")
        cls.r=run(cls.cards)
    def test_agents(self):
        self.assertEqual(len(self.r["trace"]),20)
        self.assertEqual([x["agent"] for x in self.r["trace"]],[x[0] for x in ROLES])
    def test_dependencies(self):
        seen=set()
        for e in self.r["trace"]:
            self.assertTrue(set(e["from"])<=seen)
            seen.add(e["agent"])
    def test_reproducible(self):self.assertEqual(self.r,run(self.cards))
    def test_split(self):
        self.assertEqual(len({c[s] for c in self.cards for s in ("train","validation","test")}),30)
        self.assertEqual(self.r["selected_metrics"]["test"]["n"],10)
    def test_weights(self):
        self.assertAlmostEqual(sum(self.r["weights"]),1)
        self.assertTrue(all(x>=0 for x in self.r["weights"]))
    def test_promotion(self):
        self.assertGreaterEqual(self.r["selected_metrics"]["validation"]["mrr"],self.r["baseline"]["validation"]["mrr"])
    def test_no_fake_promotion(self):
        w=(1.,0.,0.,0.,0.)
        cases=[Case(c["validation"],i,c["group"],matrix(c["validation"],self.cards)) for i,c in enumerate(self.cards)]
        self.assertFalse(gate(w,w,cases,[]))
    def test_perfect_result(self):
        self.assertEqual(answer("What is multinomial naive Bayes?",self.cards,self.r["weights"])["title"],"Multinomial naive Bayes")
    def test_abstain(self):self.assertEqual(answer("xylophone constellation",self.cards,self.r["weights"])["status"],"abstain")
    def test_query_boundary(self):
        with self.assertRaises(ValueError):answer("x"*501,self.cards,self.r["weights"])
    def test_invalid_source(self):
        c=[dict(x) for x in self.cards];c[0]["url"]="https://example.com/foo"
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/"c.json";p.write_text(json.dumps(c))
            with self.assertRaises(ValueError):load_cards(p)
    def test_duplicate_split(self):
        c=[dict(x) for x in self.cards];c[0]["test"]=c[0]["train"]
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/"c.json";p.write_text(json.dumps(c))
            with self.assertRaises(ValueError):load_cards(p)
    def test_native_reference(self):
        for c in self.cards:
            m=matrix(c["test"],self.cards);w=self.r["weights"]
            body=f"{len(m)}\n"+" ".join(map(str,w))+"\n"+"\n".join(" ".join(map(str,row)) for row in m)
            r=subprocess.run([str(ROOT/"native")],input=body,text=True,check=True,capture_output=True,timeout=5)
            actual=[int(row.split()[0]) for row in r.stdout.splitlines()]
            self.assertEqual(actual,ranked(m,w))
    def test_native_rejects_invalid(self):
        p=subprocess.run([str(ROOT/"native")],input="1\n1 0 0 0 -1\n",text=True,capture_output=True,timeout=5)
        self.assertNotEqual(p.returncode,0)
    def test_dashboard(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/"report.html";dashboard(self.r,p);s=p.read_text()
            self.assertIn("SynapseCouncil",s);self.assertIn("Gatekeeper",s);self.assertIn("EngineeringReview",s)
if __name__=="__main__":unittest.main()
