"""Optional, short emotional reactions grounded in concept-decided answers."""

import re

from answer_verifier import verify_verbalization
from concept.emotion_phrases import (
    PREFERENCE_DISLIKE_FRAMES, PREFERENCE_LIKE_FRAMES, REACTION_FRAMES,
    REACTION_INTENSITY_VARIANTS)
from data.knowledge import mentioned_entities, surface_name


EMOTIONS = {
    "neutral": "平静",
    "joy": "喜悦",
    "surprise": "惊讶",
    "fear": "恐惧",
    "praise": "赞叹",
    "disgust": "厌恶",
}

EMOTION_MARKERS = {
    "neutral": (),
    "joy": ("真好", "太好", "高兴", "开心", "好呀", "太棒", "愉快", "喜欢", "好极", "嘿", "耶", "哈", "有趣", "好消息"),
    "surprise": ("哇", "哦", "咦", "啊", "呀", "竟然", "意外", "原来", "新奇", "稀奇", "惊奇", "特别", "有意思", "居然"),
    "fear": ("可怕", "吓人", "害怕", "恐惧", "担心", "紧张", "心惊", "发怵", "危险", "提心吊胆"),
    "praise": ("厉害", "出色", "真棒", "太棒", "太好", "真强", "佩服", "优秀", "精彩", "赞叹", "太赞"),
    "disgust": ("恶心", "反感", "讨厌", "厌恶", "难受", "糟糕", "受不了", "嫌弃", "倒胃口", "反胃"),
}

ASSOCIATION_LEVEL_NAMES = {"low": "较弱", "medium": "中等", "high": "较强"}
INTENSITY_NAMES = {"mild": "平稳", "moderate": "明显", "strong": "强烈"}
LEVEL_TO_INTENSITY = {"low": "mild", "medium": "moderate", "high": "strong"}
UNCERTAINTY_EXPRESSIONS = {
    "low": "目前缺少相关线索，可能存在，也可能不存在。",
    "medium": "存在一些相关联想，可能存在，也可能不存在，目前不能确定。",
    "high": "相关概念的联想较强，可能存在，也可能不存在，但不能据此定论。",
}


def classify_stimulus(result, kb):
    """Classify the domain event, never the user's mental state."""
    if result["status"] in ("unknown", "unsupported"):
        return "信息空缺"
    if result["answer_type"] == "attribute":
        attribute = result["expected_entities"][1]
        if result["polarity"] < 0 and attribute == "凶猛":
            return "威胁解除"
        if result["polarity"] > 0:
            return {
                "强壮": "强大能力", "敏捷": "灵巧能力",
                "可爱": "亲和属性", "温顺": "亲和属性",
                "凶猛": "危险属性", "胆小": "脆弱属性",
            }.get(attribute, "普通属性")
    if result["answer_type"] == "category":
        return "类别发现"
    if result["answer_type"] == "binary" and result["polarity"] > 0:
        obj = result["expected_entities"][1]
        if kb["entities"][obj]["kind"] == "动物":
            return "捕食或追逐"
    if result["answer_type"] == "binary" and result["polarity"] < 0:
        return "危险否定"
    return "普通事实"


def auto_emotion(stimulus):
    return {
        "强大能力": "praise", "灵巧能力": "praise",
        "亲和属性": "joy", "威胁解除": "joy",
        "危险属性": "fear", "捕食或追逐": "fear",
        "类别发现": "surprise", "信息空缺": "neutral",
    }.get(stimulus, "neutral")


def association_profile(adapter, result):
    """Map association salience to expression, never to factual truth.

    Known answers use the current triple's weight, or the mean weight of proof
    facts for inferred/list answers. Unknown answers inspect only related edges;
    no edge is created for the unknown proposition and no probability is made.
    """
    query = result.get("concept_query")
    weight = 0.0
    basis = "无可用连接"
    if result["status"] == "unknown" and query:
        weight = adapter.related_association_weight(
            query["subject"], query["relation"], query["object"])
        basis = "相关概念连接，不是该未知命题的证据"
    elif query and result.get("polarity") in (-1, 1):
        weight = adapter.association_weight(
            query["subject"], query["relation"], query["object"],
            value=result["polarity"] > 0)
        basis = "当前命题连接"

    if weight <= 0 and result.get("facts"):
        weights = [
            adapter.association_weight(
                fact["subject"], fact["relation"], fact["object"],
                value=fact.get("value", True))
            for fact in result["facts"]
        ]
        weights = [value for value in weights if value > 0]
        if weights:
            weight = sum(weights) / len(weights)
            basis = "证据连接的平均权重"

    normalized = min(1.0, max(0.0, weight / 2.0))
    if normalized >= 0.75:
        level = "high"
    elif normalized >= 0.25:
        level = "medium"
    else:
        level = "low"
    return {
        "weight": weight,
        "normalized": normalized,
        "level": level,
        "level_name": ASSOCIATION_LEVEL_NAMES[level],
        "intensity": LEVEL_TO_INTENSITY[level],
        "intensity_name": INTENSITY_NAMES[LEVEL_TO_INTENSITY[level]],
        "basis": basis,
    }


def with_uncertainty_expression(result, association_level):
    """Add graded epistemic wording to a copy; never alter the query result."""
    if result["status"] != "unknown" or not result.get("concept_query"):
        return result
    expressive = dict(result)
    expressive["base_canonical_answer"] = result["canonical_answer"]
    stem = result["canonical_answer"].strip().rstrip("。！？")
    expressive["canonical_answer"] = (
        f"{stem}。{UNCERTAINTY_EXPRESSIONS[association_level]}")
    return expressive


def reaction_text(result, emotion, variant=0, intensity=None):
    """Apply a curated intonation frame without changing the proposition."""
    stem = result["canonical_answer"].strip().rstrip("。！？")
    if emotion not in REACTION_FRAMES:
        raise ValueError(f"未知反应方式：{emotion}")
    if intensity is None:
        frame = REACTION_FRAMES[emotion][variant % 20]
    else:
        indices = REACTION_INTENSITY_VARIANTS[emotion][intensity]
        frame = REACTION_FRAMES[emotion][indices[variant % len(indices)]]
    return frame.format(fact=stem)


def parse_preference_question(kb, question):
    """Recognize second-person preference questions before factual coreference."""
    if not any(marker in question for marker in ("你喜欢", "你喜不喜欢", "你喜爱")):
        return None
    animals = list(dict.fromkeys(
        x for x in mentioned_entities(question, kb)
        if kb["entities"][x]["kind"] == "动物"))
    return animals[0] if len(animals) == 1 else None


def preference_response(entity, kb, emotion, variant=0):
    """A declared simulated stance, not a KB fact or a claim of real feelings."""
    shown = surface_name(kb, entity)
    if emotion in ("joy", "praise", "surprise"):
        frame = PREFERENCE_LIKE_FRAMES[variant % len(PREFERENCE_LIKE_FRAMES)]
    elif emotion in ("disgust", "fear"):
        frame = PREFERENCE_DISLIKE_FRAMES[variant % len(PREFERENCE_DISLIKE_FRAMES)]
    else:
        return f"我对{shown}没有特别的喜好，保持中立。"
    return frame.format(entity=shown)


def render_emotion_context(result, emotion, stimulus, profile=None):
    intensity = (
        f"反应强度：{profile['intensity_name']}\n"
        "关联权重只控制联想和语气，不是事实概率。\n"
        if profile else ""
    )
    return (
        f"事实答案：{result['canonical_answer']}\n"
        f"刺激类型：{stimulus}\n"
        f"反应方式：{EMOTIONS[emotion]}\n"
        f"{intensity}"
        "表达要求：只写自然短句，完整保留事实、实体和未知状态，使用适合该反应及强度的感叹词或程度表达。"
    )


def verify_emotion(result, text, emotion, kb):
    if not verify_verbalization(result, text, kb):
        return False
    # This experiment is an emotional overlay, not free paraphrasing: retain
    # the complete canonical proposition to preserve participant direction.
    if result["canonical_answer"].rstrip("。！？") not in text:
        return False
    if len(text) > 80 or "在 中" in text:
        return False
    compact = re.sub(r"\s", "", text)
    if re.search(r"(.{2,12})\1", compact):
        return False
    if result["answer_type"] == "unknown_relation":
        expected = set(result.get("expected_entities", []))
        if not expected.issubset(set(mentioned_entities(text, kb))):
            return False
    if result["answer_type"] in ("category", "unknown_category"):
        expected_category = result["concept_query"]["object"]
        mentioned_categories = [c for c in kb["categories"] if c in text]
        if mentioned_categories != [expected_category]:
            return False
    markers = EMOTION_MARKERS[emotion]
    if markers and not any(marker in text for marker in markers):
        return False
    return True
