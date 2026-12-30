"""
answer_verifier.py
==================
Reject paraphrases that change entities, add domain facts, or reverse polarity.
"""

from data.knowledge import mentioned_entities


def verify_verbalization(result, text, kb):
    if not text or not text.strip():
        return False
    text = text.strip()
    # Reject empty-slot generations such as “在 中，知识库没有记录”。
    if "在 中" in text or "在  中" in text:
        return False

    if result["status"] in ("unknown", "unsupported"):
        if not any(marker in text for marker in ("没有记录", "不知道", "不能确定", "只能回答")):
            return False
    else:
        polarity = result.get("polarity", 0)
        if polarity < 0 and "不" not in text:
            return False
        if polarity > 0 and "不" in text:
            return False

    expected = set(result.get("expected_entities", []))
    mentioned = set(mentioned_entities(text, kb))

    # Expanded attribute/category unknowns must not degenerate into a generic
    # fragment; retaining the concepts makes the answer informative and checks
    # that the model did not lose the subject or requested attribute.
    if result.get("answer_type") in ("unknown_attribute", "unknown_category"):
        if expected and not expected.issubset(mentioned):
            return False

    # No new domain entity may be introduced during verbalization.
    if not mentioned.issubset(expected):
        return False

    # Factual answers must preserve every required entity. Unknown responses
    # only need to avoid introducing unrelated domain entities.
    if result["status"] not in ("unknown", "unsupported"):
        if expected and not expected.issubset(mentioned):
            return False

    return True
