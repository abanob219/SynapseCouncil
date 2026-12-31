import json,pathlib,tempfile,unittest
from cycle import cycle
from council import ROOT,load_cards
class CycleTests(unittest.TestCase):
    def test_first_then_skips(self):
        with tempfile.TemporaryDirectory() as root:
            state=pathlib.Path(root)
            self.assertEqual(cycle(ROOT/"corpus.json",state)["status"],"evaluated")
            self.assertEqual(cycle(ROOT/"corpus.json",state)["status"],"unchanged")
            self.assertEqual(len(json.loads((state/"state.json").read_text())["versions"]),1)
    def test_changed_corpus_reused_benchmark_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            state=pathlib.Path(root)/"state";p=pathlib.Path(root)/"new.json"
            cycle(ROOT/"corpus.json",state)
            cards=load_cards(ROOT/"corpus.json");cards[0]["lesson"]+=" Insert a task with a comparable key."
            p.write_text(json.dumps(cards))
            self.assertEqual(cycle(p,state)["status"],"rejected")
            self.assertEqual(len(json.loads((state/"state.json").read_text())["versions"]),1)
    def test_fresh_batch_evaluated(self):
        with tempfile.TemporaryDirectory() as root:
            state=pathlib.Path(root)/"state";p=pathlib.Path(root)/"new.json"
            cycle(ROOT/"corpus.json",state)
            cards=load_cards(ROOT/"corpus.json")
            for c in cards:
                c["validation"]="independent exercise "+c["validation"]
                c["test"]="unseen exercise "+c["test"]
            p.write_text(json.dumps(cards))
            self.assertEqual(cycle(p,state)["status"],"evaluated")
            self.assertEqual(len(json.loads((state/"state.json").read_text())["versions"]),2)
    def test_invalid_input_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            state=pathlib.Path(root)/"state";p=pathlib.Path(root)/"bad.json";p.write_text("[]")
            with self.assertRaises(ValueError):cycle(p,state)
            self.assertFalse((state/"state.json").exists())
if __name__=="__main__":unittest.main()
