"""Answer expanded-domain questions using only concept-network evidence."""

from answer_engine import BINARY_MARKERS
from data.knowledge import OUT_OF_DOMAIN_ENTITIES, mentioned_entities, surface_name


ANIMAL_RELATIONS = ("吃", "追", "赶", "抓")


def _join(items):
    items = list(items)
    if not items:
        return "无"
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def _names(kb, entities):
    return [surface_name(kb, name) for name in entities]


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


def _fact(triple, value=True, kind="direct"):
    return {
        "subject": triple.subject,
        "relation": triple.relation,
        "object": triple.object,
        "value": value,
        "evidence_kind": kind,
    }


def _relation(question, history):
    for relation in ANIMAL_RELATIONS:
        if relation in question:
            return relation
    for message in reversed(history):
        if message["role"] == "user":
            for relation in ANIMAL_RELATIONS:
                if relation in message["content"]:
                    return relation
    return None


def _ordinary_entities(kb, names):
    return [name for name in names if kb["entities"][name]["kind"] != "属性"]


def _subject(kb, question, history, current):
    if current:
        return current[0]
    for message in reversed(history):
        entities = _ordinary_entities(
            kb, mentioned_entities(message["content"], kb))
        if entities:
            return entities[0]
    return None


def _evidence_facts(records):
    return [_fact(e.triple, e.value, e.kind) for e in records]


def answer_question(adapter, kb, question, history=None):
    """Select a canonical answer from the network, never from KB fact arrays."""
    history = history or []
    for unknown in OUT_OF_DOMAIN_ENTITIES:
        if unknown in question:
            return _result(
                "unknown", "unknown_entity", question,
                f"我的 MCS 知识库没有{unknown}的信息。",
                extra={"unknown_name": unknown},
            )

    current_all = mentioned_entities(question, kb)
    current = _ordinary_entities(kb, current_all)
    attributes = [name for name in current_all
                  if kb["entities"][name]["kind"] == "属性"]
    attribute = attributes[0] if attributes else None
    relation = _relation(question, history)
    binary = any(marker in question for marker in BINARY_MARKERS)
    subject = _subject(kb, question, history, current)

    # Attribute lists and yes/no checks are grounded in 具有(subject, attribute).
    if attribute and any(m in question for m in ("谁", "哪些", "什么动物")):
        evidence = adapter.find_evidence(relation="具有", object=attribute, value=True)
        subjects = list(dict.fromkeys(
            e.triple.subject for e in evidence
            if kb["entities"][e.triple.subject]["kind"] == "动物"))
        if subjects:
            canonical = f"{_join(_names(kb, subjects))}很{attribute}。"
            facts = [_fact(e.triple, True) for e in evidence
                     if e.triple.subject in subjects]
            return _result(
                "answered", "reverse_attribute", question, canonical, facts, 1,
                subjects + [attribute], {"objects": subjects},
            )

    if attribute and subject and binary:
        shown = surface_name(kb, subject)
        query = adapter.query(subject, "具有", attribute)
        extra = {"concept_query": {
            "subject": subject, "relation": "具有", "object": attribute}}
        if query.value is True:
            canonical = f"{shown}很{attribute}。"
            return _result(
                "true", "attribute", question, canonical,
                _evidence_facts(query.evidence), 1, [subject, attribute], extra)
        if query.value is False:
            canonical = f"{shown}不{attribute}。"
            return _result(
                "false", "attribute", question, canonical,
                _evidence_facts(query.evidence), -1, [subject, attribute], extra)
        return _result(
            "unknown", "unknown_attribute", question,
            f"知识库没有记录{shown}是否{attribute}。",
            expected_entities=[subject, attribute], extra=extra,
        )

    if subject and any(marker in question for marker in ("描述", "怎么样", "如何")):
        evidence = adapter.find_evidence(subject=subject, relation="具有", value=True)
        attrs = [e.triple.object for e in evidence]
        if attrs:
            description = "、".join(f"很{a}" for a in attrs)
            canonical = f"{surface_name(kb, subject)}{description}。"
            return _result(
                "answered", "description", question, canonical,
                [_fact(e.triple, True) for e in evidence], 1,
                [subject] + attrs, {"objects": attrs},
            )

    # Functional roles can be direct or inferred by explicit Horn rules.
    category = next((c for c in kb["categories"] if c in question), None)
    if category and subject and binary:
        shown = surface_name(kb, subject)
        query = adapter.query(subject, "属于", category)
        extra = {"concept_query": {
            "subject": subject, "relation": "属于", "object": category}}
        if query.value is True:
            canonical = f"{shown}是{category}。"
            return _result(
                "true", "category", question, canonical,
                _evidence_facts(query.evidence), 1, [subject], extra)
        if query.value is False:
            canonical = f"{shown}不是{category}。"
            return _result(
                "false", "category", question, canonical,
                _evidence_facts(query.evidence), -1, [subject], extra)
        return _result(
            "unknown", "unknown_category", question,
            f"知识库没有记录{shown}是否属于{category}。",
            expected_entities=[subject], extra=extra,
        )

    if binary and relation:
        pair_entities = list(current)
        if len(pair_entities) < 2:
            for message in reversed(history):
                if message["role"] != "user":
                    continue
                inherited = _ordinary_entities(
                    kb, mentioned_entities(message["content"], kb))
                if "它" in question and pair_entities:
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
                "知识库没有记录，不能确定。", expected_entities=current,
            )
        first, second = pair_entities[:2]
        s, o = (second, first) if "被" in question else (first, second)
        query = adapter.query(s, relation, o)
        extra = {"concept_query": {"subject": s, "relation": relation, "object": o}}
        if query.status == "conflict":
            return _result(
                "conflict", "conflict", question,
                "知识库存在冲突，不能确定。", _evidence_facts(query.evidence),
                expected_entities=[s, o], extra=extra,
            )
        if query.value is True:
            canonical = f"{surface_name(kb, s)}{relation}{surface_name(kb, o)}。"
            return _result(
                "true", "binary", question, canonical,
                _evidence_facts(query.evidence), 1, [s, o], extra)
        if query.value is False:
            if relation == "吃":
                canonical = f"{surface_name(kb, s)}不吃{surface_name(kb, o)}。"
            else:
                canonical = f"{surface_name(kb, s)}不会{relation}{surface_name(kb, o)}。"
            return _result(
                "false", "binary", question, canonical,
                _evidence_facts(query.evidence), -1, [s, o], extra)
        return _result(
            "unknown", "unknown_relation", question,
            f"知识库没有记录{surface_name(kb, first)}是否{relation}{surface_name(kb, second)}。",
            expected_entities=[first, second], extra=extra,
        )

    reverse = relation == "吃" and any(m in question for m in ("谁", "哪些", "什么动物"))
    if reverse and current:
        obj = current[0]
        evidence = adapter.find_evidence(relation="吃", object=obj, value=True)
        subjects = list(dict.fromkeys(e.triple.subject for e in evidence))
        if subjects:
            canonical = f"{_join(_names(kb, subjects))}吃{surface_name(kb, obj)}。"
            facts = [_fact(e.triple, True) for e in evidence]
            return _result(
                "answered", "reverse_diet", question, canonical, facts, 1,
                subjects + [obj], {"objects": subjects},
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
        evidence = adapter.find_evidence(subject=subject, relation="吃", value=True)
        objects = [e.triple.object for e in evidence]
        if objects:
            canonical = f"{surface_name(kb, subject)}吃{_join(_names(kb, objects))}。"
            return _result(
                "answered", "diet", question, canonical,
                [_fact(e.triple, True) for e in evidence], 1,
                [subject] + objects, {"objects": objects},
            )

    if relation in ("追", "赶", "抓") and not binary and subject:
        evidence = adapter.find_evidence(subject=subject, relation=relation, value=True)
        objects = [e.triple.object for e in evidence]
        if objects:
            canonical = (
                f"{surface_name(kb, subject)}会{relation}"
                f"{_join(_names(kb, objects))}。"
            )
            return _result(
                "answered", "action", question, canonical,
                [_fact(e.triple, True) for e in evidence], 1,
                [subject] + objects, {"objects": objects},
            )

    return _result(
        "unsupported", "unsupported", question,
        "我目前只能回答知识库中的动物关系和属性。", expected_entities=current,
    )
