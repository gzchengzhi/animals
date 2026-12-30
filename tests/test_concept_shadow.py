import json
from pathlib import Path
import subprocess
import sys
import unittest

from answer_engine import answer_question
from concept import ConceptNetworkAdapter
from concept.shadow import compare_answer, format_shadow_report


ROOT = Path(__file__).resolve().parents[1]


class ShadowComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = json.loads((ROOT / "data" / "mcs_kb.json").read_text(encoding="utf-8"))
        cls.adapter = ConceptNetworkAdapter.from_kb(cls.kb)

    def check(self, question, history=None):
        answer = answer_question(self.kb, question, history or [])
        report = compare_answer(self.adapter, answer)
        return answer, report

    def test_positive_binary_with_aliases(self):
        _answer, report = self.check("老虎吃小羊吗？")
        self.assertTrue(report["match"])
        self.assertEqual(report["concept_status"], "direct")
        self.assertIs(report["concept_value"], True)
        self.assertIn("概念影子：一致", format_shadow_report(report))

    def test_explicit_negative(self):
        _answer, report = self.check("狐狸吃草吗？")
        self.assertTrue(report["match"])
        self.assertIs(report["concept_value"], False)

    def test_unknown_pair(self):
        _answer, report = self.check("老虎吃虫吗？")
        self.assertTrue(report["match"])
        self.assertEqual(report["concept_status"], "unknown")
        self.assertIn("无证据", format_shadow_report(report))

    def test_passive_roles_are_reversed_once(self):
        answer, report = self.check("小羊被老虎吃吗？")
        self.assertEqual(answer["concept_query"], {
            "subject": "虎", "relation": "吃", "object": "羊"})
        self.assertTrue(report["match"])
        self.assertIs(report["concept_value"], True)

    def test_coreference_uses_answer_engine_query(self):
        history = [
            {"role": "user", "content": "老虎吃什么？"},
            {"role": "assistant", "content": "老虎吃小羊、小鸡、小牛和肉类。"},
        ]
        answer, report = self.check("它吃草吗？", history)
        self.assertEqual(answer["concept_query"], {
            "subject": "虎", "relation": "吃", "object": "草"})
        self.assertTrue(report["match"])
        self.assertIs(report["concept_value"], False)

    def test_open_diet_compares_complete_object_list(self):
        _answer, report = self.check("老虎吃什么？")
        self.assertTrue(report["match"])
        self.assertEqual(report["checked_facts"], 4)
        self.assertEqual(report["concept_objects"], ["羊", "鸡", "牛", "肉"])

    def test_open_action_compares_complete_object_list(self):
        _answer, report = self.check("狗会赶什么？")
        self.assertTrue(report["match"])
        self.assertEqual(report["checked_facts"], 2)
        self.assertEqual(report["concept_objects"], ["羊", "鸡"])

    def test_reverse_query_compares_complete_subject_list(self):
        _answer, report = self.check("什么动物吃肉？")
        self.assertTrue(report["match"])
        self.assertEqual(report["checked_facts"], 3)
        self.assertEqual(report["concept_objects"], ["虎", "狐", "狗"])

    def test_elliptical_diet(self):
        history = [
            {"role": "user", "content": "老虎吃什么？"},
            {"role": "assistant", "content": "老虎吃小羊、小鸡、小牛和肉类。"},
        ]
        _answer, report = self.check("那小羊呢？", history)
        self.assertTrue(report["match"])
        self.assertEqual(report["concept_objects"], ["草", "麦"])

    def test_out_of_scope_is_explicitly_skipped(self):
        for question in ("老虎是捕食者吗？", "狗饿了会干什么？", "狮子吃什么？"):
            _answer, report = self.check(question)
            self.assertIsNone(report["match"])
            self.assertIn("跳过", format_shadow_report(report))

    def test_incomplete_question_is_skipped(self):
        _answer, report = self.check("青草好吃吗？")
        self.assertIsNone(report["match"])

    def test_conflict_reports_mismatch_without_overwriting_answer(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        answer = answer_question(self.kb, "老虎吃羊吗？")
        adapter.learn_fact("虎", "吃", "羊", False, "test:conflict")
        report = compare_answer(adapter, answer)
        self.assertFalse(report["match"])
        self.assertEqual(report["concept_status"], "conflict")
        self.assertEqual(answer["status"], "true")
        self.assertEqual(answer["canonical_answer"], "老虎吃小羊。")
        self.assertIn("已保留原回答", format_shadow_report(report))


class CommandLineShadowTests(unittest.TestCase):
    def run_chat(self, *args, input_text=None):
        return subprocess.run(
            [sys.executable, "chat_verbalizer.py", *args],
            cwd=ROOT,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    def test_single_prompt_template_mode(self):
        completed = self.run_chat(
            "--template-only", "--concept-shadow", "--show-decision",
            "--prompt", "老虎吃草吗？",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("概念影子：一致｜direct/false", completed.stdout)
        self.assertIn("助手：老虎不吃青草。", completed.stdout)

    def test_interactive_multi_turn(self):
        completed = self.run_chat(
            "--template-only", "--concept-shadow",
            input_text="老虎吃什么？\n它吃草吗？\n什么动物吃肉？\n/exit\n",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("概念影子：一致｜diet｜概念证据=4条", completed.stdout)
        self.assertIn("概念影子：一致｜direct/false", completed.stdout)
        self.assertIn("概念影子：一致｜reverse_diet｜概念证据=3条", completed.stdout)
        self.assertIn("助手：老虎不吃青草。", completed.stdout)

    def test_default_output_has_no_shadow_line(self):
        completed = self.run_chat("--template-only", "--prompt", "老虎吃羊吗？")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("概念影子", completed.stdout)
        self.assertEqual(completed.stdout.strip(), "助手：老虎吃小羊。")


if __name__ == "__main__":
    unittest.main()
