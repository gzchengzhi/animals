import json
from pathlib import Path
import tempfile
import unittest

from concept import (
    CONFLICT,
    DIRECT,
    INFERRED,
    UNKNOWN,
    ConceptNetwork,
    ConceptNetworkAdapter,
    HornRule,
    Triple,
    TriplePattern,
    validate_against_kb,
)


ROOT = Path(__file__).resolve().parents[1]


def load_kb():
    return json.loads((ROOT / "data" / "mcs_kb.json").read_text(encoding="utf-8"))


class CuratedKBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_kb()
        cls.adapter = ConceptNetworkAdapter.from_kb(cls.kb)

    def test_compile_counts_and_sparse_storage(self):
        stats = self.adapter.stats()
        self.assertEqual(stats["concepts"], 14)  # 10 entities + 4 relations
        self.assertEqual(stats["unique_triples"], 65)
        self.assertEqual(stats["direct_evidence"], 65)
        self.assertEqual(stats["associations"], 65)
        self.assertEqual(stats["rules"], 0)

    def test_all_positive_and_negative_facts(self):
        for fact in self.kb["positive_facts"]:
            result = self.adapter.query(
                fact["subject"], fact["relation"], fact["object"])
            self.assertEqual((result.status, result.value), (DIRECT, True))
            self.assertTrue(result.evidence[0].source_id.startswith("mcs_kb:"))
        for fact in self.kb["negative_facts"]:
            result = self.adapter.query(
                fact["subject"], fact["relation"], fact["object"])
            self.assertEqual((result.status, result.value), (DIRECT, False))

    def test_absence_is_unknown_not_false(self):
        result = self.adapter.query("虎", "追", "狐")
        self.assertEqual((result.status, result.value), (UNKNOWN, None))
        self.assertEqual(result.evidence, ())

    def test_exhaustive_read_only_shadow_parity(self):
        report = validate_against_kb(self.adapter, self.kb)
        self.assertTrue(report["passed"], report["mismatches"][:3])
        self.assertEqual(report["matched_cases"], 400)
        self.assertEqual(report["counts"], {
            "positive": 33, "negative": 32, "unknown": 335, "conflict": 0})

    def test_activation_never_changes_truth(self):
        before = self.adapter.query("虎", "追", "狐")
        hits = self.adapter.associate("虎", top_k=4)
        after = self.adapter.query("虎", "追", "狐")
        self.assertEqual(len(hits), 4)
        self.assertTrue(all(hit.score >= 0 for hit in hits))
        self.assertEqual(before.to_dict(), after.to_dict())


class EvidenceAndPersistenceTests(unittest.TestCase):
    def test_one_shot_learning_and_idempotence(self):
        network = ConceptNetwork()
        triple = Triple("虎", "吃", "羊")
        self.assertTrue(network.learn_fact(triple, True, "lesson:1"))
        self.assertFalse(network.learn_fact(triple, True, "lesson:1"))
        self.assertEqual(network.query(triple).status, DIRECT)
        self.assertEqual(network.stats()["direct_evidence"], 1)

    def test_conflict_is_retained_not_overwritten(self):
        network = ConceptNetwork()
        triple = Triple("虎", "吃", "草")
        network.learn_fact(triple, True, "source:A")
        network.learn_fact(triple, False, "source:B")
        result = network.query(triple)
        self.assertEqual((result.status, result.value), (CONFLICT, None))
        self.assertEqual({e.value for e in result.evidence}, {True, False})
        self.assertEqual({e.source_id for e in result.evidence},
                         {"source:A", "source:B"})

    def test_weight_update_and_exponential_decay(self):
        network = ConceptNetwork()
        triple = Triple("虎", "吃", "羊")
        network.learn_fact(triple, True, "lesson:1")
        network.strengthen(triple, alpha=0.5)
        self.assertAlmostEqual(network.association_weight(triple), 1.5)
        factor = network.apply_time_decay(10, 10)
        self.assertAlmostEqual(factor, 0.5)
        self.assertAlmostEqual(network.association_weight(triple), 0.75)
        network.weaken(triple, beta=0.25)
        self.assertAlmostEqual(network.association_weight(triple), 0.5)
        self.assertEqual(network.query(triple).value, True)

    def test_initial_weight_is_supported_but_is_not_truth(self):
        network = ConceptNetwork()
        triple = Triple("虎", "吃", "羊")
        network.learn_fact(triple, True, "lesson:weighted", weight=1.7)
        self.assertEqual(network.association_weight(triple), 1.7)
        self.assertEqual(network.query(triple).value, True)
        for invalid in (0, -0.1, 2.1, float("nan"), True):
            with self.assertRaises(ValueError):
                network.learn_fact(Triple("甲", "连", "乙"), True, "bad", invalid)

    def test_related_weight_never_creates_unknown_fact(self):
        network = ConceptNetwork()
        known = Triple("虎", "吃", "羊")
        unknown = Triple("虎", "吃", "狐")
        network.learn_fact(known, True, "lesson:1", weight=1.8)
        self.assertEqual(network.related_association_weight(unknown), 1.8)
        self.assertEqual(network.association_weight(unknown), 0.0)
        self.assertEqual(network.query(unknown).status, UNKNOWN)
        self.assertEqual(network.stats()["unique_triples"], 1)

    def test_save_load_preserves_direct_evidence_and_weights(self):
        network = ConceptNetwork()
        triple = Triple("虎", "吃", "羊")
        network.learn_fact(triple, True, "lesson:1")
        network.strengthen(triple, alpha=0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            network.save(path)
            restored = ConceptNetwork.load(path)
        result = restored.query(triple)
        self.assertEqual((result.status, result.value), (DIRECT, True))
        self.assertEqual(result.evidence[0].source_id, "lesson:1")
        self.assertAlmostEqual(restored.association_weight(triple), 1.25)


class RuleAndTriangleTests(unittest.TestCase):
    @staticmethod
    def transitive_rule(relation="位于"):
        return HornRule(
            f"{relation}_transitive",
            TriplePattern("?x", relation, "?z"),
            (
                TriplePattern("?x", relation, "?y"),
                TriplePattern("?y", relation, "?z"),
            ),
        )

    def test_triangle_inference_and_proof_metadata(self):
        network = ConceptNetwork()
        network.learn_fact(Triple("甲", "位于", "乙"), True, "fact:1")
        network.learn_fact(Triple("乙", "位于", "丙"), True, "fact:2")
        neuron_id = network.learn_rule(self.transitive_rule())
        self.assertEqual(neuron_id, "NEURON::TRIANGLE::位于_transitive")
        self.assertEqual(network._neurons[neuron_id].mediators, ("?y",))

        result = network.query(Triple("甲", "位于", "丙"))
        self.assertEqual((result.status, result.value), (INFERRED, True))
        evidence = result.evidence[0]
        self.assertEqual(evidence.rule_id, "位于_transitive")
        self.assertEqual(evidence.premises, (
            Triple("甲", "位于", "乙"), Triple("乙", "位于", "丙")))
        self.assertEqual(evidence.source_ids, ("fact:1", "fact:2"))
        self.assertEqual(network.query(Triple("丙", "位于", "甲")).status, UNKNOWN)

    def test_negative_premise_does_not_become_positive(self):
        network = ConceptNetwork()
        network.learn_fact(Triple("甲", "位于", "乙"), True, "fact:1")
        network.learn_fact(Triple("乙", "位于", "丙"), False, "fact:2")
        network.learn_rule(self.transitive_rule())
        self.assertEqual(network.query(Triple("甲", "位于", "丙")).status, UNKNOWN)

    def test_inferred_conflict_is_explicit(self):
        network = ConceptNetwork()
        goal = Triple("甲", "位于", "丙")
        network.learn_fact(Triple("甲", "位于", "乙"), True, "fact:1")
        network.learn_fact(Triple("乙", "位于", "丙"), True, "fact:2")
        network.learn_fact(goal, False, "curated:negative")
        network.learn_rule(self.transitive_rule())
        result = network.query(goal)
        self.assertEqual(result.status, CONFLICT)
        self.assertEqual({e.kind for e in result.evidence}, {DIRECT, INFERRED})

    def test_rules_and_inference_survive_round_trip(self):
        network = ConceptNetwork()
        network.learn_fact(Triple("甲", "位于", "乙"), True, "fact:1")
        network.learn_fact(Triple("乙", "位于", "丙"), True, "fact:2")
        network.learn_rule(self.transitive_rule())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            network.save(path)
            restored = ConceptNetwork.load(path)
        self.assertEqual(restored.stats()["rules"], 1)
        self.assertEqual(restored.stats()["neurons"], 1)
        self.assertEqual(restored.query(Triple("甲", "位于", "丙")).status, INFERRED)

    def test_unsafe_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            HornRule(
                "unsafe",
                TriplePattern("?x", "位于", "?unbound"),
                (TriplePattern("?x", "位于", "?y"),),
            )


if __name__ == "__main__":
    unittest.main()
