import json
from pathlib import Path
import subprocess
import sys
import unittest

from answer_verifier import verify_verbalization
from concept import ConceptNetworkAdapter
from concept.answerer import answer_question


ROOT = Path(__file__).resolve().parents[1]


class ExpandedDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = json.loads(
            (ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
        cls.adapter = ConceptNetworkAdapter.from_kb(cls.kb)

    def answer(self, question, history=None):
        return answer_question(self.adapter, self.kb, question, history or [])

    def test_expanded_network_counts(self):
        self.assertEqual(len(self.kb["positive_facts"]), 90)
        self.assertEqual(len(self.kb["negative_facts"]), 46)
        self.assertEqual(len(self.kb["rules"]), 4)
        stats = self.adapter.stats()
        self.assertEqual(stats["concepts"], 32)
        self.assertEqual(stats["unique_triples"], 136)
        self.assertEqual(stats["direct_evidence"], 136)
        self.assertEqual(stats["neurons"], 4)

    def test_new_animal_positive_relation(self):
        result = self.answer("小猫吃老鼠吗？")
        self.assertEqual((result["status"], result["answer_type"]), ("true", "binary"))
        self.assertEqual(result["canonical_answer"], "小猫吃老鼠。")
        self.assertEqual(result["concept_query"], {
            "subject": "猫", "relation": "吃", "object": "鼠"})

    def test_new_animal_explicit_negative(self):
        result = self.answer("小兔吃肉吗？")
        self.assertEqual(result["status"], "false")
        self.assertEqual(result["canonical_answer"], "兔子不吃肉类。")

    def test_unrecorded_animal_relation_is_unknown(self):
        result = self.answer("老虎吃小猫吗？")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["canonical_answer"], "知识库没有记录老虎是否吃小猫。")
        self.assertEqual(self.adapter.query("虎", "吃", "猫").status, "unknown")

    def test_passive_relation(self):
        result = self.answer("老鼠被小猫吃吗？")
        self.assertEqual(result["status"], "true")
        self.assertEqual(result["concept_query"], {
            "subject": "猫", "relation": "吃", "object": "鼠"})

    def test_attribute_positive_negative_and_unknown(self):
        positive = self.answer("老虎强壮吗？")
        negative = self.answer("小羊凶猛吗？")
        unknown = self.answer("小鱼胆小吗？")
        self.assertEqual(positive["canonical_answer"], "老虎很强壮。")
        self.assertEqual(negative["canonical_answer"], "小羊不凶猛。")
        self.assertEqual(unknown["canonical_answer"], "知识库没有记录小鱼是否胆小。")
        self.assertEqual((positive["status"], negative["status"], unknown["status"]),
                         ("true", "false", "unknown"))

    def test_reverse_attribute_and_description(self):
        reverse = self.answer("哪些动物很敏捷？")
        description = self.answer("描述一下小兔")
        self.assertEqual(reverse["canonical_answer"], "小猫、兔子、小鹿和狐狸很敏捷。")
        self.assertEqual(description["canonical_answer"],
                         "兔子很敏捷、很温顺、很胆小、很可爱。")
        self.assertEqual(description["objects"], ["敏捷", "温顺", "胆小", "可爱"])

    def test_predator_is_inferred_not_looked_up_from_entity_metadata(self):
        result = self.answer("小猫是捕食者吗？")
        query = self.adapter.query("猫", "属于", "捕食者")
        self.assertEqual(result["canonical_answer"], "小猫是捕食者。")
        self.assertEqual(query.status, "inferred")
        self.assertTrue(all(fact["evidence_kind"] == "inferred"
                            for fact in result["facts"]))
        self.assertEqual(query.evidence[0].rule_id, "predator_from_eating_animal")

    def test_prey_and_omnivore_rules(self):
        prey = self.adapter.query("鱼", "属于", "猎物")
        omnivore = self.adapter.query("鼠", "属于", "杂食者")
        chicken = self.adapter.query("鸡", "属于", "杂食者")
        self.assertEqual((prey.status, prey.value), ("inferred", True))
        self.assertEqual((omnivore.status, omnivore.value), ("inferred", True))
        self.assertEqual((chicken.status, chicken.value), ("inferred", True))

    def test_direct_and_unknown_categories_remain_distinct(self):
        direct = self.answer("小兔是植食者吗？")
        unknown = self.answer("小鱼是植食者吗？")
        self.assertEqual(direct["facts"][0]["evidence_kind"], "direct")
        self.assertEqual(direct["canonical_answer"], "兔子是植食者。")
        self.assertEqual(unknown["status"], "unknown")
        self.assertEqual(unknown["canonical_answer"],
                         "知识库没有记录小鱼是否属于植食者。")

    def test_coreference_uses_full_dialogue_history(self):
        history = [
            {"role": "user", "content": "小兔吃什么？"},
            {"role": "assistant", "content": "兔子吃青草和麦子。"},
        ]
        result = self.answer("它吃肉吗？", history)
        self.assertEqual(result["status"], "false")
        self.assertEqual(result["concept_query"], {
            "subject": "兔", "relation": "吃", "object": "肉"})
        self.assertEqual(result["canonical_answer"], "兔子不吃肉类。")

    def test_open_reverse_and_action_lists(self):
        diet = self.answer("小兔吃什么？")
        reverse = self.answer("谁吃老鼠？")
        action = self.answer("小猫会抓什么？")
        self.assertEqual(diet["objects"], ["草", "麦"])
        self.assertEqual(reverse["canonical_answer"], "小猫和狐狸吃老鼠。")
        self.assertEqual(action["canonical_answer"], "小猫会抓老鼠和小鱼。")

    def test_conflict_is_not_silently_overwritten(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        adapter.learn_fact("猫", "吃", "草", True, "test:conflict")
        result = answer_question(adapter, self.kb, "小猫吃草吗？")
        self.assertEqual(result["status"], "conflict")
        self.assertEqual(result["canonical_answer"], "知识库存在冲突，不能确定。")


class ExpandedVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = json.loads(
            (ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
        cls.adapter = ConceptNetworkAdapter.from_kb(cls.kb)

    def answer(self, question):
        return answer_question(self.adapter, self.kb, question)

    def test_empty_slot_is_rejected(self):
        result = self.answer("小鱼胆小吗？")
        self.assertFalse(verify_verbalization(result, "在 中，知识库没有记录", self.kb))

    def test_generic_unknown_attribute_is_rejected(self):
        result = self.answer("小羊敏捷吗？")
        self.assertFalse(verify_verbalization(
            result, "知识库没有记录，不能确定。", self.kb))
        self.assertTrue(verify_verbalization(
            result, "没有记录小羊是否敏捷，不能确定。", self.kb))

    def test_unknown_category_must_keep_subject(self):
        result = self.answer("小狗是猎物吗？")
        self.assertFalse(verify_verbalization(
            result, "知识库没有记录，不能确定。", self.kb))
        self.assertTrue(verify_verbalization(
            result, "知识库没有记录小狗是否属于猎物。", self.kb))

    def test_missing_list_item_is_rejected(self):
        result = self.answer("老虎吃什么？")
        incomplete = "老虎吃小羊、小羊、小牛、兔子和小鹿。"
        self.assertFalse(verify_verbalization(result, incomplete, self.kb))
        self.assertTrue(verify_verbalization(result, result["canonical_answer"], self.kb))

    def test_added_entity_and_reversed_polarity_are_rejected(self):
        negative = self.answer("小兔吃肉吗？")
        positive = self.answer("老虎强壮吗？")
        self.assertFalse(verify_verbalization(negative, "兔子吃肉类。", self.kb))
        self.assertFalse(verify_verbalization(positive, "老虎和小狗都很强壮。", self.kb))


class ConceptPrimaryCommandLineTests(unittest.TestCase):
    def run_chat(self, *args, input_text=None):
        return subprocess.run(
            [sys.executable, "chat_verbalizer.py", "--concept-primary",
             "--kb", "data/mcs_kb_expanded.json", *args],
            cwd=ROOT, input=input_text, text=True, capture_output=True,
            timeout=30, check=False,
        )

    def test_single_prompt_uses_concept_answerer(self):
        completed = self.run_chat(
            "--template-only", "--show-decision", "--prompt", "小猫是捕食者吗？")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("答案类型：true／category", completed.stdout)
        self.assertIn("助手：小猫是捕食者。", completed.stdout)
        self.assertNotIn("概念影子", completed.stdout)

    def test_multi_turn_coreference(self):
        completed = self.run_chat(
            "--template-only",
            input_text="小兔吃什么？\n它吃肉吗？\n小鱼胆小吗？\n/exit\n",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("助手：兔子吃青草和麦子。", completed.stdout)
        self.assertIn("助手：兔子不吃肉类。", completed.stdout)
        self.assertIn("助手：知识库没有记录小鱼是否胆小。", completed.stdout)

    def test_primary_and_shadow_modes_are_mutually_exclusive(self):
        completed = self.run_chat(
            "--template-only", "--concept-shadow", "--prompt", "小猫吃老鼠吗？")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("不能同时开启", completed.stderr)


if __name__ == "__main__":
    unittest.main()
