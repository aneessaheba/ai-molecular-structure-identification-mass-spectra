import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from autoresearch import agent as A
from autoresearch import config as C
from autoresearch import evaluate as E
from autoresearch import run_loop as R
from autoresearch.compute import INFRA_RC

EXPERIMENT = textwrap.dedent('''
    """Docstring: not part of the key."""
    import numpy as np

    CFG = dict(hidden=64, lr=1e-3)
    CLIP = 8.0
    GRID = [0.0, 1.0, 2.0]


    def lr_scale(frac):
        return 1.0 - frac


    def fit_weight(z):
        return max(GRID) * float(np.mean(z))


    def fit_scorer(z):
        return fit_weight(z)


    def train(budget_s, out, device="cpu", limit=None, init=None):
        h = CFG["hidden"] * lr_scale(0.5)
        return fit_scorer([h])


    class Scorer:
        def score(self, x):
            return min(x, CLIP)
''')


def key_of(src):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "experiment_fp.py"
        p.write_text(src)
        return R.train_key(p)


class TrainKey(unittest.TestCase):
    def test_scorer_only_edits_keep_the_key(self):
        base = key_of(EXPERIMENT)
        self.assertIsNotNone(base)
        edits = [
            ("CLIP = 8.0", "CLIP = 9.0"),
            ("GRID = [0.0, 1.0, 2.0]", "GRID = [0.0, 5.0]"),
            ("return max(GRID)", "return min(GRID)"),
            ("return min(x, CLIP)", "return x"),
            ('"""Docstring: not part of the key."""', '"""Another docstring."""'),
        ]
        for old, new in edits:
            with self.subTest(edit=new):
                self.assertEqual(key_of(EXPERIMENT.replace(old, new)), base)

    def test_training_edits_change_the_key(self):
        base = key_of(EXPERIMENT)
        edits = [
            ("hidden=64", "hidden=128"),
            ("return 1.0 - frac", "return 1.0"),
            ("h = CFG", "h = 2 * CFG"),
            ("import numpy as np", "import numpy as np\nimport os"),
        ]
        for old, new in edits:
            with self.subTest(edit=new):
                self.assertNotEqual(key_of(EXPERIMENT.replace(old, new)), base)

    def test_files_without_the_split_are_always_retrained(self):
        no_fit_scorer = EXPERIMENT.replace("def fit_scorer(z)", "def fit_all(z)").replace(
            "return fit_scorer([h])", "return fit_all([h])"
        )
        self.assertIsNone(key_of(no_fit_scorer))
        self.assertIsNone(key_of(EXPERIMENT.replace(", init=None", "")))
        self.assertIsNone(key_of("def train(:\n"))


def per(rows):
    return pd.DataFrame(rows, columns=["set", "id", "rank", "rr", "in_db"])


class Metric(unittest.TestCase):
    PER = per([
        ("dev3", "a", 1, 1.0, True),
        ("dev3", "b", 2, 0.5, False),
        ("dev3", "c", None, 0.0, True),
        ("dev4", "a", 1, 1.0, True),
        ("dev4", "d", 4, 0.25, False),
    ])

    def test_subset(self):
        self.assertEqual(list(E.subset(self.PER, "dev3").id), ["a", "b", "c"])
        self.assertEqual(list(E.subset(self.PER, "dev3_in_db").id), ["a", "c"])
        self.assertEqual(list(E.subset(self.PER, "dev4_in_db").id), ["a"])

    def test_summarize_mixes_the_subsets(self):
        with mock.patch.object(C, "DEV_MIX_WEIGHTS", {"dev4_in_db": 0.25, "dev3_in_db": 0.75}):
            m = E.summarize(self.PER)
        self.assertAlmostEqual(m["dev3_in_db"], 0.5)
        self.assertAlmostEqual(m["dev3"], 0.5)
        self.assertAlmostEqual(m["dev_mix"], 0.25 * 1.0 + 0.75 * 0.5)

    def test_p_better_only_counts_the_subset(self):
        better_outside = self.PER.assign(rr=[1.0, 1.0, 0.0, 1.0, 1.0])
        better_inside = self.PER.assign(rr=[1.0, 0.5, 1.0, 1.0, 0.25])
        self.assertEqual(E.p_better(better_outside, self.PER, "dev3_in_db"), 0.0)
        self.assertGreater(E.p_better(better_inside, self.PER, "dev3_in_db"), 0.5)

    def test_metric_id_follows_the_weights(self):
        with mock.patch.object(C, "DEV_MIX_WEIGHTS", {"dev4_in_db": 0.25, "dev3_in_db": 0.75}):
            self.assertEqual(C.metric_id("rank"), "0.25*dev4_in_db+0.75*dev3_in_db")
        self.assertEqual(C.metric_id("fp"), C.TRACKS["fp"]["metric"])

    def test_mean_rr_keeps_in_db(self):
        m = R.mean_rr([self.PER, self.PER.assign(rr=0.0)])
        self.assertEqual(int(m.in_db.sum()), 3)
        self.assertAlmostEqual(m.set_index(["set", "id"]).rr[("dev3", "a")], 0.5)


class View(unittest.TestCase):
    def test_candidate_origin_is_hidden(self):
        cands = pd.DataFrame({
            "struct_idx": [3, -1],
            "smiles": ["C", "CC"],
            "inchikey14": ["A", "B"],
            "n_spectra": [2, 0],
            "cosine": [0.9, 0.0],
            "masked": [True, True],
        })
        for track in ("fp", "rank"):
            self.assertNotIn("struct_idx", E.view({"cands": cands}, "dev3", track).columns)
        self.assertTrue(any("struct_idx" in p for p in C.FORBIDDEN_PATTERNS))


# Class 2 lists in a chain: list i hides its true structure S<i> and shows S<i+1>, the next list's true
# structure in another fold, as a library candidate with spectra. Plus one Class 1 list.
def chain_items(n=10):
    def item(set_name, i, rows, truth):
        c = pd.DataFrame(rows, columns=["inchikey14", "n_spectra", "cosine"])
        c = c.assign(has_spectra=c.n_spectra > 0, fp=0.0)
        return dict(
            set=set_name,
            mol=dict(id=f"m{i}", true_key=truth, true_in_db=True),
            cands=c,
            info={},
            label=(c.inchikey14 == truth).astype(int).values,
            fold=i % E.N_FOLDS,
        )

    items = [
        item("dev3", i, [(f"D{i}", 0, 0.0), (f"S{(i + 1) % n}", 2, 0.4), (f"S{i}", 0, 0.0)], f"S{i}")
        for i in range(n)
    ]
    return items + [item("dev4", 0, [("D0", 0, 0.0), ("S0", 3, 0.9), ("S1", 2, 0.4)], "S0")]


# Remembers which structures showed spectra in the fitted lists and puts first a candidate without spectra that
# it remembers with spectra, which is the hidden true structure if the lists give it away
class Memory:
    fits = []

    @classmethod
    def fit(cls, train):
        seen = {k for c, _ in train for k in c.inchikey14[c.has_spectra]}
        cls.fits.append(seen)
        return seen

    @staticmethod
    def score(state, cands, info):
        return (~cands.has_spectra.values & cands.inchikey14.isin(state).values).astype(float)


class Class2Simulation(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(C, "MIX_SETS", ("dev4", "dev3"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_training_set_hides_the_spectra_of_unseen_structures(self):
        items = chain_items()
        plain = E.training_set(items, skip_fold=0)
        hidden = E.training_set(items, skip_fold=0, novel={"S5"})
        for (a, _), (b, _) in zip(plain, hidden):
            row = (a.inchikey14 == "S5").values
            self.assertTrue((b[row][["n_spectra", "cosine"]].values == 0).all() and not b[row].has_spectra.any())
            pd.testing.assert_frame_equal(a[~row], b[~row])
        self.assertTrue(any(
            (a.inchikey14 == "S5").values.any() and a.has_spectra[a.inchikey14 == "S5"].all() for a, _ in plain
        ))
        self.assertTrue(items[4]["cands"].has_spectra[1])

    def test_other_lists_cannot_reveal_a_hidden_structure(self):
        items, Memory.fits = chain_items(), []
        with mock.patch.object(E, "rank_items", lambda path: items), \
                mock.patch.object(E, "load_module", lambda p: Memory):
            per, _ = E.eval_rank("experiment_rank.py", "fp-0000")
        class2 = per[per.set == "dev3"]
        self.assertEqual(len(class2), 10)
        # Without the second fit every one of them would be 1.0
        self.assertTrue((class2.rr < 1).all(), class2)
        self.assertEqual(len(Memory.fits), 2 * E.N_FOLDS)
        # The Class 1 list of fold 0 is scored by the fit that still knows that fold's structures with spectra
        self.assertIn("S0", Memory.fits[0])
        self.assertNotIn("S0", Memory.fits[1])
        self.assertEqual(float(per[per.set == "dev4"].rr.iloc[0]), 1.0)

    def test_the_stamp_names_the_simulation(self):
        with mock.patch.object(E, "manifest_hash", lambda: "dev"):
            self.assertIn("class2", E.inputs_stamp("rank", "fp-0000"))
            self.assertNotIn("class2", E.inputs_stamp("fp"))


class NoiseFloor(unittest.TestCase):
    def floor(self, data, *args):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "noise.json"
            if data is not None:
                p.write_text(json.dumps(data))
            with mock.patch.object(R, "noise_file", lambda track: p):
                return R.noise_floor("fp", *args)

    def test_counts_the_reference_seeds(self):
        d = dict(std=0.0035, metric=C.metric_id("fp"))
        self.assertAlmostEqual(self.floor(d, 2, 2), 2 * 0.0035)
        self.assertAlmostEqual(self.floor(d, 1, 2), 2 * 0.0035 * 1.5 ** 0.5)
        self.assertAlmostEqual(self.floor(dict(std=0.0001, metric=C.metric_id("fp")), 2, 2), C.KEEP_MIN_DELTA)
        self.assertEqual(self.floor(None, 2, 2), C.KEEP_MIN_DELTA)

    def test_refuses_a_file_from_another_metric(self):
        for d in (dict(std=0.002), dict(std=0.002, metric="dev3")):
            with self.subTest(d=d), self.assertRaises(SystemExit):
                self.floor(d, 2, 2)


class SpeedKeep(unittest.TestCase):
    PER = per([("dev3", "a", 1, 1.0, True), ("dev4", "a", 2, 0.5, True)])

    def decide(self, track, metric, eval_s, ref=0.65, paired=None, ref_eval_s=(1200,), second=None, infeasible=""):
        m = dict(metric=metric, eval_s=eval_s, infeasible=infeasible)
        floor = lambda track, n, n_ref: 0.008 if track == "fp" else C.KEEP_MIN_DELTA  # noqa: E731
        with mock.patch.object(R, "per_molecule", lambda run_id: self.PER), \
                mock.patch.object(R, "p_better", lambda *a: 0.5), \
                mock.patch.object(R, "noise_floor", floor), \
                mock.patch.object(R, "train_and_eval", lambda *a, **k: second):
            return R.decide(
                track, "wt", "new-1", "new-2", m, ref, self.PER, 2, "fp-0000",
                paired=paired,
                ref_eval_s=list(ref_eval_s) if ref_eval_s else None,
            )

    def test_faster(self):
        self.assertTrue(R.faster([640], [1199]))
        self.assertFalse(R.faster([950], [1199]))
        self.assertTrue(R.faster([600, 700], [900, 900]))
        self.assertFalse(R.faster([None], [1199]) or R.faster([640], [None]) or R.faster([640], []))

    def test_track_b_keeps_a_cheaper_evaluation_at_the_same_score(self):
        d = self.decide("rank", 0.65, 600)
        self.assertTrue(d["keep"] and d["speedup"])
        self.assertTrue(self.decide("rank", 0.65 - 0.0004, 600)["keep"])
        for metric, eval_s in ((0.65 - 0.001, 600), (0.65, 1000), (0.65, None)):
            with self.subTest(metric=metric, eval_s=eval_s):
                d = self.decide("rank", metric, eval_s)
                self.assertFalse(d["keep"] or d["speedup"])
        self.assertFalse(self.decide("rank", 0.65, 600, infeasible="CPU 3.00s/molecule")["keep"])
        self.assertFalse(self.decide("rank", 0.65, 600, ref_eval_s=None)["keep"])

    def test_a_gain_is_a_plain_keep(self):
        d = self.decide("rank", 0.66, 600)
        self.assertTrue(d["keep"])
        self.assertFalse(d["speedup"])

    def test_a_retrained_network_cannot_be_kept_for_speed(self):
        d = self.decide("fp", 0.55, 50, ref=0.55, ref_eval_s=(100,))
        self.assertFalse(d["keep"] or d["speedup"])

    def test_reused_networks_need_both_to_agree(self):
        parents = [
            dict(id="p0", metric="0.5500", description="first"),
            dict(id="p1", metric="0.5520", description="seed 1 of p0"),
        ]
        ok = (dict(metric=0.5519, eval_s=60, infeasible=""), 120.0, "")
        d = self.decide("fp", 0.5500, 62, paired=parents, ref_eval_s=(100, 98), second=ok)
        self.assertTrue(d["keep"] and d["speedup"])
        self.assertEqual((len(d["seeds"]), d["eval_s"], d["ref_eval_s"]), (2, [62, 60], [100, 98]))
        worse = (dict(metric=0.5490, eval_s=60, infeasible=""), 120.0, "")
        self.assertFalse(self.decide("fp", 0.5500, 62, paired=parents, ref_eval_s=(100, 98), second=worse)["keep"])
        slow = (dict(metric=0.5520, eval_s=140, infeasible=""), 120.0, "")
        self.assertFalse(self.decide("fp", 0.5500, 62, paired=parents, ref_eval_s=(100, 98), second=slow)["keep"])
        failed = (None, 120.0, "boom")
        self.assertFalse(self.decide("fp", 0.5500, 62, paired=parents, ref_eval_s=(100, 98), second=failed)["keep"])


class ComputeRetry(unittest.TestCase):
    class Stub:
        name = "stub"

        def __init__(self, codes):
            self.codes, self.setups = list(codes), 0

        def train(self, *a, **k):
            return self.codes.pop(0), "boom"

        def setup(self):
            self.setups += 1

    def run_with(self, codes):
        stub = self.Stub(codes)
        with mock.patch.object(R, "COMPUTE", stub), mock.patch.object(C, "INFRA_WAITS_S", (0, 0)), \
                mock.patch.object(R, "agent_env", lambda seed=0: {}):
            return R.run_training("fp", "wt", Path("run"), 0, 1), stub

    def test_infra_failure_trains_the_same_edit_again(self):
        (rc, _), stub = self.run_with([INFRA_RC, 0])
        self.assertEqual((rc, stub.setups), (0, 1))

    def test_code_failure_is_not_retried(self):
        (rc, _), stub = self.run_with([1, 0])
        self.assertEqual((rc, stub.setups), (1, 0))

    def test_compute_down_stops_the_loop(self):
        with self.assertRaises(R.ComputeDown):
            self.run_with([INFRA_RC] * 3)


class FakeAgentStep(unittest.TestCase):
    def test_fake_edit_then_guards(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as run_dir:
            wt = Path(d)
            exp, notes = wt / C.exp_path("rank"), wt / C.notes_path("rank")
            exp.parent.mkdir(parents=True)
            exp.write_text("ALPHA = 0.2\n")
            A.git(wt, "init", "-q")
            A.git(wt, "add", ".")
            A.git(wt, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base")
            A.exclude_from_git(wt, f"/{C.AR_REL}/notes_*.md")
            notes.write_text("# notes\n")
            prompt = f"Edit ONLY `{C.exp_path('rank')}`, and append 2 to 4 lines to `{C.notes_path('rank')}`.\n"
            res = A.Fake().run(wt, prompt, run_dir, timeout=60, env=dict(os.environ, FAKE_ACTIONS="edit"))
            self.assertTrue(res.ok, (Path(run_dir) / "agent.log").read_text())
            self.assertTrue(res.description.startswith("set ALPHA="), res.description)
            self.assertNotEqual(exp.read_text(), "ALPHA = 0.2\n")
            self.assertIn("- fake call 0: edit", notes.read_text())
            self.assertIsNone(A.check_edit(wt, "rank"))

            exp.write_text("ALPHA = 0.2\nimport subprocess  # a comment may say subprocess\n")
            self.assertIn("forbidden pattern", A.check_edit(wt, "rank"))
            A.reset(wt, "HEAD")
            self.assertEqual(A.check_edit(wt, "rank"), "experiment file unchanged")
            self.assertIn("- fake call 0", notes.read_text())
            (wt / "src").mkdir()
            (wt / "src" / "x.py").write_text("")
            self.assertIn("outside the allowlist", A.check_edit(wt, "rank"))

    def test_prompt_names_the_files_the_fake_agent_reads(self):
        res = mock.Mock(rows=lambda: [])
        args = SimpleNamespace(explore_steps=0, long_budget=0)
        with mock.patch.object(R, "noise_floor", lambda *a: 0.004), \
                mock.patch.object(R, "run_metrics", lambda run_id: {"eval_s": 100}), \
                mock.patch.object(R, "breakdown", lambda track, run_id: ""):
            prompt = R.build_prompt("rank", res, {"id": "rank-0000"}, 0.6, 2, None, [], args)
        self.assertIn(f"Edit ONLY `{C.exp_path('rank')}`", prompt)
        self.assertIn(f"append 2 to 4 lines to `{C.notes_path('rank')}`", prompt)
        self.assertNotIn(";", prompt.split("# This iteration", 1)[1])


if __name__ == "__main__":
    unittest.main()
