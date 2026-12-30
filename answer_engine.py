"""
answer_engine.py
================
Deterministic MCS answer selection. The knowledge base, not the language model,
decides truth, falsehood, lists, and unknown answers.
"""

from data.knowledge import (
    OUT_OF_DOMAIN_ENTITIES,
    mentioned_entities,
    surface_name,
)


BINARY_MARKERS = ("吗", "对吗", "是不是", "是否", "会不会", "有没有", "对吧")


def _join(items):
    items = list(items)
    if not items:
        return "无"
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def _names(kb, entities):
    return [surface_name(kb, name) for name in entities]


def _fact(kb, subject, relation, obj, value):
    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "value": value,
    }


def _result(status, answer_type, question, canonical_answer, facts=None,
            polarity=0, expected_entities=None, extra=None):
    result = {
        "status": status,
        "answer_type": answer_type,
        "question": question,
        "canonical_answer": canonical_answer,
        "facts": facts or [],
        "polarity": polarity,
        "expected_entities": expected_entities or [],
    }
    if extra:
        result.update(extra)
    return result


def _relation(question, history):
    for relation in ("吃", "追", "赶", "抓"):
        if relation in question:
            return relation
    for message in reversed(history):
        if message["role"] == "user":
            for relation in ("吃", "追", "赶", "抓"):
                if relation in message["content"]:
                    return relation
    return None


def _subject(kb, question, history, current):
    if current:
        return current[0]
    for message in reversed(history):
        entities = mentioned_entities(message["content"], kb)
        if entities:
            return entities[0]
    return None


def answer_question(kb, question, history=None):
    """Return a canonical answer plus evidence and verification metadata."""
    history = history or []
    for unknown in OUT_OF_DOMAIN_ENTITIES:
        if unknown in question:
            return _result(
                "unknown", "unknown_entity", question,
                f"我的 MCS 知识库没有{unknown}的信息。",
                expected_entities=[],
                extra={"unknown_name": unknown},
            )

    current = mentioned_entities(question, kb)
    relation = _relation(question, history)
    binary = any(marker in question for marker in BINARY_MARKERS)
    subject = _subject(kb, question, history, current)

    # Direct category checks use the curated functional roles.
    category = next((c for c in kb["categories"] if c in question), None)
    if category and subject and binary:
        shown = surface_name(kb, subject)
        positive = category in kb["entities"][subject]["categories"]
        canonical = f"{shown}{'是' if positive else '不是'}{category}。"
        return _result(
            "true" if positive else "false",
            "category", question, canonical,
            polarity=1 if positive else -1,
            expected_entities=[subject],
        )

    if binary and relation:
        pair_entities = list(current)
        if len(pair_entities) < 2:
            for message in reversed(history):
                # Topic inheritance follows the previous user question, not a
                # list answer containing many entities.
                if message["role"] != "user":
                    continue
                inherited = mentioned_entities(message["content"], kb)
                if "它" in question and pair_entities:
                    # In “它吃草吗”, the inherited animal is the subject and the
                    # currently named plant/object remains the object.
                    pair_entities = inherited[:1] + pair_entities
                else:
                    for name in inherited:
                        if name not in pair_entities:
                            pair_entities.append(name)
                pair_entities = list(dict.fromkeys(pair_entities))
                if len(pair_entities) >= 2:
                    break
        if len(pair_entities) < 2:
            return _result(
                "unknown", "unknown_relation", question,
                "知识库没有记录，不能确定。",
                expected_entities=current,
            )
        first, second = pair_entities[0], pair_entities[1]
        positives = {
            (f["subject"], f["relation"], f["object"])
            for f in kb["positive_facts"]
        }
        negatives = {
            (f["subject"], f["relation"], f["object"])
            for f in kb["negative_facts"]
        }
        direct = (first, relation, second)
        inverse = (second, relation, first)
        # Only passive questions reverse the semantic roles. An active question
        # “羊吃虎吗” must never be answered from the inverse fact “虎吃羊”.
        s, r, o = inverse if "被" in question else direct
        if (s, r, o) in positives:
            fact = _fact(kb, s, r, o, True)
            canonical = f"{surface_name(kb, s)}{r}{surface_name(kb, o)}。"
            return _result(
                "true", "binary", question, canonical, [fact], 1, [s, o],
                extra={"concept_query": {
                    "subject": s, "relation": r, "object": o,
                }},
            )
        if (s, r, o) in negatives:
            fact = _fact(kb, s, r, o, False)
            if r == "吃":
                canonical = f"{surface_name(kb, s)}不吃{surface_name(kb, o)}。"
            else:
                canonical = f"{surface_name(kb, s)}不会{r}{surface_name(kb, o)}。"
            return _result(
                "false", "binary", question, canonical, [fact], -1, [s, o],
                extra={"concept_query": {
                    "subject": s, "relation": r, "object": o,
                }},
            )
        s = surface_name(kb, first)
        o = surface_name(kb, second)
        query_s, query_o = (second, first) if "被" in question else (first, second)
        return _result(
            "unknown", "unknown_relation", question,
            f"知识库没有记录{s}是否{relation}{o}。",
            expected_entities=[first, second],
            extra={"concept_query": {
                "subject": query_s, "relation": relation, "object": query_o,
            }},
        )

    # Reverse questions such as “谁吃肉” and “哪些动物吃草”.
    reverse = relation == "吃" and any(m in question for m in ("谁", "哪些", "什么动物"))
    if reverse and current:
        obj = current[0]
        facts = [
            _fact(kb, f["subject"], "吃", obj, True)
            for f in kb["positive_facts"]
            if f["relation"] == "吃" and f["object"] == obj
        ]
        subjects = list(dict.fromkeys(f["subject"] for f in facts))
        if subjects:
            canonical = f"{_join(_names(kb, subjects))}吃{surface_name(kb, obj)}。"
            expected = subjects + [obj]
            return _result(
                "answered", "reverse_diet", question, canonical, facts, 1,
                expected, {"objects": subjects},
            )

    elliptical_diet = (
        relation == "吃" and bool(current) and bool(history)
        and any(marker in question for marker in ("那", "呢"))
    )
    open_diet = relation == "吃" and (
        any(marker in question for marker in ("吃什么", "食物", "食谱"))
        or elliptical_diet
    ) and not binary
    if open_diet and subject:
        facts = [
            _fact(kb, subject, "吃", f["object"], True)
            for f in kb["positive_facts"]
            if f["relation"] == "吃" and f["subject"] == subject
        ]
        objects = [f["object"] for f in facts]
        if objects:
            canonical = f"{surface_name(kb, subject)}吃{_join(_names(kb, objects))}。"
            return _result(
                "answered", "diet", question, canonical, facts, 1,
                [subject] + objects, {"objects": objects},
            )

    # Open action questions such as “虎追什么” and “狐会抓谁”.
    if relation in ("追", "赶", "抓") and not binary and subject:
        facts = [
            _fact(kb, subject, relation, f["object"], True)
            for f in kb["positive_facts"]
            if f["relation"] == relation and f["subject"] == subject
        ]
        objects = [f["object"] for f in facts]
        if objects:
            canonical = f"{surface_name(kb, subject)}会{relation}{_join(_names(kb, objects))}。"
            return _result(
                "answered", "action", question, canonical, facts, 1,
                [subject] + objects, {"objects": objects},
            )

    return _result(
        "unsupported", "unsupported", question,
        "我目前只能回答知识库中的动物关系。",
        expected_entities=current,
    )
