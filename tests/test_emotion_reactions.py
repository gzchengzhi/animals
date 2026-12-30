import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from concept import ConceptNetworkAdapter, Triple
from concept.answerer import answer_question
from concept.emotion import (
    EMOTIONS, association_profile, auto_emotion, classify_stimulus,
    parse_preference_question, preference_response, reaction_text,
    verify_emotion, with_uncertainty_expression)
from concept.emotion_phrases import (
    PREFERENCE_DISLIKE_FRAMES, PREFERENCE_LIKE_FRAMES, REACTION_FRAMES,
    REACTION_INTENSITY_VARIANTS)


ROOT = Path(__file__).resolve().parents[1]


class EmotionReactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = json.loads((ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
        cls.adapter = ConceptNetworkAdapter.from_kb(cls.kb)

    def answer(self, question):
        return answer_question(self.adapter, self.kb, question)

    def test_six_reaction_modes_with_twenty_frames_each(self):
        self.assertEqual(
            set(EMOTIONS),
            {"neutral", "joy", "surprise", "fear", "praise", "disgust"})
        self.assertEqual(set(REACTION_FRAMES), set(EMOTIONS))
        for emotion, frames in REACTION_FRAMES.items():
            self.assertEqual(len(frames), 20, emotion)
            self.assertEqual(len(set(frames)), 20, emotion)

    def test_stimulus_to_default_reaction(self):
        cases = {
            "老虎强壮吗？": ("强大能力", "praise"),
            "小兔可爱吗？": ("亲和属性", "joy"),
            "小猫吃老鼠吗？": ("捕食或追逐", "fear"),
            "小羊凶猛吗？": ("威胁解除", "joy"),
            "小猫是捕食者吗？": ("类别发现", "surprise"),
            "小鱼胆小吗？": ("信息空缺", "neutral"),
        }
        for question, expected in cases.items():
            result = self.answer(question)
            stimulus = classify_stimulus(result, self.kb)
            self.assertEqual((stimulus, auto_emotion(stimulus)), expected)

    def test_all_120_canonical_variants_preserve_fact_and_marker(self):
        cases = [
            ("老虎强壮吗？", "praise"), ("小兔可爱吗？", "joy"),
            ("小猫吃老鼠吗？", "fear"), ("小猫是捕食者吗？", "surprise"),
            ("小鱼胆小吗？", "neutral"), ("小猫吃老鼠吗？", "disgust"),
        ]
        checked = 0
        for question, emotion in cases:
            result = self.answer(question)
            for variant in range(20):
                text = reaction_text(result, emotion, variant)
                self.assertTrue(verify_emotion(result, text, emotion, self.kb), text)
                checked += 1
        self.assertEqual(checked, 120)

    def test_every_reaction_frame_preserves_negative_polarity(self):
        result = self.answer("兔子吃肉类吗？")
        for emotion in EMOTIONS:
            for variant in range(20):
                text = reaction_text(result, emotion, variant)
                self.assertIn("兔子不吃肉类", text)
                self.assertTrue(verify_emotion(result, text, emotion, self.kb), text)

    def test_preference_frame_banks_have_twenty_unique_variants(self):
        self.assertEqual(len(PREFERENCE_LIKE_FRAMES), 20)
        self.assertEqual(len(PREFERENCE_DISLIKE_FRAMES), 20)
        self.assertEqual(len(set(PREFERENCE_LIKE_FRAMES)), 20)
        self.assertEqual(len(set(PREFERENCE_DISLIKE_FRAMES)), 20)
        liked = [preference_response("虫", self.kb, "joy", i) for i in range(20)]
        disliked = [preference_response("虫", self.kb, "disgust", i) for i in range(20)]
        self.assertEqual(len(set(liked)), 20)
        self.assertEqual(len(set(disliked)), 20)
        for text in liked + disliked:
            self.assertIn("虫子", text)
            self.assertNotIn("虫子吃", text)

    def test_preference_question_is_not_a_fact_or_coreference_question(self):
        self.assertEqual(parse_preference_question(self.kb, "你喜欢虫子吗？"), "虫")
        self.assertEqual(parse_preference_question(self.kb, "你喜不喜欢兔子？"), "兔")
        self.assertIsNone(parse_preference_question(self.kb, "你喜欢兔子和老虎吗？"))
        self.assertIsNone(parse_preference_question(self.kb, "虫子吃草吗？"))

    def test_neutral_preference_is_explicitly_simulated(self):
        self.assertEqual(
            preference_response("兔", self.kb, "neutral", 3),
            "我对兔子没有特别的喜好，保持中立。")

    def test_wrong_category_is_rejected(self):
        result = self.answer("小狗是捕食者吗？")
        self.assertFalse(verify_emotion(result, "哇，小狗是杂食者！", "surprise", self.kb))

    def test_participant_direction_cannot_be_reversed(self):
        result = self.answer("青草吃小羊吗？")
        self.assertFalse(verify_emotion(result, "太好啦，小羊不吃青草！", "joy", self.kb))

    def test_unknown_must_keep_complete_proposition(self):
        result = self.answer("小鱼是植食者吗？")
        self.assertFalse(verify_emotion(result, "知识库没有记录小。", "neutral", self.kb))

    def test_repeated_unknown_fragment_is_rejected(self):
        result = self.answer("老虎吃小猫吗？")
        text = "知识库没有记录" + "小猫吃小猫吃小猫吃" + "。"
        self.assertFalse(verify_emotion(result, text, "neutral", self.kb))

    def test_missing_requested_emotion_is_rejected(self):
        result = self.answer("小羊凶猛吗？")
        self.assertFalse(verify_emotion(result, "小羊不凶猛。", "joy", self.kb))

    def test_emotion_does_not_change_negative_polarity(self):
        result = self.answer("兔子吃肉类吗？")
        self.assertFalse(verify_emotion(result, "太好啦，兔子吃肉类！", "joy", self.kb))
        self.assertTrue(verify_emotion(result, "太好啦，兔子不吃肉类！", "joy", self.kb))

    def test_intensity_groups_are_curated_subsets_of_twenty_frames(self):
        for emotion, groups in REACTION_INTENSITY_VARIANTS.items():
            self.assertEqual(set(groups), {"mild", "moderate", "strong"})
            if emotion != "neutral":
                combined = [index for indices in groups.values() for index in indices]
                self.assertEqual(len(combined), 20, emotion)
                self.assertEqual(set(combined), set(range(20)), emotion)
            for intensity, indices in groups.items():
                for variant, index in enumerate(indices):
                    result = self.answer("老虎强壮吗？")
                    text = reaction_text(result, emotion, variant, intensity)
                    expected = REACTION_FRAMES[emotion][index].format(fact="老虎很强壮")
                    self.assertEqual(text, expected)

    def test_default_weight_produces_medium_salience_not_probability(self):
        result = self.answer("老虎强壮吗？")
        profile = association_profile(self.adapter, result)
        self.assertEqual(profile["weight"], 1.0)
        self.assertEqual(profile["normalized"], 0.5)
        self.assertEqual(profile["level"], "medium")
        self.assertEqual(profile["intensity"], "moderate")
        self.assertNotIn("可能", result["canonical_answer"])

    def test_high_weight_changes_intensity_but_not_positive_truth(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        result = answer_question(adapter, self.kb, "老虎强壮吗？")
        adapter.network.strengthen(Triple("虎", "具有", "强壮"), alpha=0.6)
        profile = association_profile(adapter, result)
        self.assertEqual((profile["level"], profile["intensity"]), ("high", "strong"))
        self.assertEqual((result["status"], result["polarity"]), ("true", 1))
        text = reaction_text(result, "praise", 0, profile["intensity"])
        self.assertTrue(verify_emotion(result, text, "praise", self.kb), text)

    def test_low_weight_produces_mild_intensity_without_changing_answer(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        result = answer_question(adapter, self.kb, "老虎强壮吗？")
        adapter.network.weaken(Triple("虎", "具有", "强壮"), beta=0.8)
        profile = association_profile(adapter, result)
        self.assertEqual((profile["level"], profile["intensity"]), ("low", "mild"))
        self.assertEqual(result["canonical_answer"], "老虎很强壮。")

    def test_high_related_weight_softens_unknown_without_deciding_it(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        result = answer_question(adapter, self.kb, "小鱼胆小吗？")
        adapter.network.strengthen(Triple("兔", "具有", "胆小"), alpha=0.8)
        profile = association_profile(adapter, result)
        expressive = with_uncertainty_expression(result, profile["level"])
        self.assertEqual(profile["level"], "high")
        self.assertEqual(result["canonical_answer"], "知识库没有记录小鱼是否胆小。")
        self.assertIn("可能存在，也可能不存在", expressive["canonical_answer"])
        self.assertIn("不能据此定论", expressive["canonical_answer"])
        self.assertNotIn("小鱼很胆小", expressive["canonical_answer"])
        self.assertNotIn("小鱼不胆小", expressive["canonical_answer"])
        text = reaction_text(expressive, "neutral", 0, profile["intensity"])
        self.assertTrue(verify_emotion(expressive, text, "neutral", self.kb), text)

    def test_high_weight_never_softens_explicit_negative(self):
        adapter = ConceptNetworkAdapter.from_kb(self.kb)
        result = answer_question(adapter, self.kb, "兔子吃肉类吗？")
        adapter.network.strengthen(
            Triple(**result["concept_query"]), value=False, alpha=0.8)
        profile = association_profile(adapter, result)
        expressive = with_uncertainty_expression(result, profile["level"])
        self.assertEqual(profile["level"], "high")
        self.assertEqual((result["status"], result["polarity"]), ("false", -1))
        self.assertEqual(expressive["canonical_answer"], "兔子不吃肉类。")
        self.assertNotIn("可能存在", expressive["canonical_answer"])

    def test_question_groups_do_not_cross_splits(self):
        groups = {}
        for split in ("train", "validation", "test"):
            path = ROOT / "data" / "emotion" / f"emotion_{split}.jsonl"
            records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            groups[split] = {r["question_group"] for r in records}
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])


class EmotionCommandLineTests(unittest.TestCase):
    def run_cli(self, *args, input_text=None, template_only=True):
        command = [sys.executable, "emotion_verbalizer.py"]
        if template_only:
            command.append("--template-only")
        command.extend(args)
        return subprocess.run(
            command, cwd=ROOT, text=True, capture_output=True, input=input_text,
            timeout=30, check=False)

    def test_auto_praise_is_reproducible_with_seed(self):
        completed = self.run_cli("--prompt", "老虎强壮吗？", "--seed", "7")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("老虎很强壮", completed.stdout)
        repeated = self.run_cli("--prompt", "老虎强壮吗？", "--seed", "7")
        self.assertEqual(completed.stdout, repeated.stdout)

    def test_explicit_fear(self):
        completed = self.run_cli(
            "--prompt", "小猫吃老鼠吗？", "--emotion", "fear", "--seed", "7")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("小猫吃老鼠", completed.stdout)
        self.assertTrue(any(marker in completed.stdout for marker in ("可怕", "吓人", "害怕", "紧张", "恐惧", "心惊", "发怵", "危险", "担心", "提心吊胆")))

    def test_unknown_stays_unknown(self):
        completed = self.run_cli("--prompt", "小鱼胆小吗？", "--emotion", "surprise")
        self.assertIn("知识库没有记录小鱼是否胆小", completed.stdout)
        self.assertNotIn("小鱼很胆小", completed.stdout)

    def test_cli_reads_curated_weight_and_explains_uncertainty(self):
        kb = json.loads((ROOT / "data" / "mcs_kb_expanded.json").read_text(encoding="utf-8"))
        for fact in kb["positive_facts"]:
            if (fact["subject"], fact["relation"], fact["object"]) == ("兔", "具有", "胆小"):
                fact["weight"] = 1.8
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weighted_kb.json"
            path.write_text(json.dumps(kb, ensure_ascii=False), encoding="utf-8")
            completed = self.run_cli(
                "--kb", str(path), "--prompt", "小鱼胆小吗？",
                "--show-decision", "--seed", "2")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("关联权重：1.800", completed.stdout)
        self.assertIn("关联较强；语调平稳", completed.stdout)
        self.assertIn("可能存在，也可能不存在", completed.stdout)
        self.assertIn("不能据此定论", completed.stdout)
        self.assertNotIn("小鱼很胆小", completed.stdout)

    def test_default_mode_does_not_load_model(self):
        completed = self.run_cli(
            "--prompt", "老虎强壮吗？", "--checkpoint", "不存在的模型.pt",
            "--seed", "2", template_only=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("老虎很强壮", completed.stdout)

    def test_preference_questions_never_become_diet_answers(self):
        for animal in ("兔子", "老虎", "小狗", "虫子"):
            completed = self.run_cli(
                "--prompt", f"你喜欢{animal}吗？", "--seed", "3")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(animal, completed.stdout)
            self.assertNotRegex(completed.stdout, r"吃|追|赶|抓")

    def test_session_preference_stays_consistent_while_wording_can_vary(self):
        completed = self.run_cli(
            "--seed", "11",
            input_text="你喜欢虫子吗？\n你喜欢虫子吗？\n你喜欢虫子吗？\n/exit\n")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        answers = [line.split("助手：", 1)[1] for line in completed.stdout.splitlines()
                   if "助手：" in line]
        self.assertEqual(len(answers), 3)
        negative_markers = (
            "不喜欢", "不太喜欢", "厌恶", "反感", "讨厌", "恶心", "害怕",
            "不安", "发怵", "嫌弃", "倒胃口", "受不了", "喜欢不起来",
            "没有好感", "印象不太好", "不想靠近", "不舒服")
        stances = [any(marker in answer for marker in negative_markers)
                   for answer in answers]
        self.assertTrue(all(stances) or not any(stances), answers)
        self.assertGreater(len(set(answers)), 1, answers)

    def test_explicit_neutral_preference(self):
        completed = self.run_cli(
            "--prompt", "你喜欢兔子吗？", "--emotion", "neutral")
        self.assertIn("我对兔子没有特别的喜好，保持中立。", completed.stdout)


if __name__ == "__main__":
    unittest.main()
