"""Read-only, per-turn comparison between the answer engine and concept network."""


def _skipped(answer_result, reason):
    return {
        "match": None,
        "scope": answer_result.get("answer_type", "unknown"),
        "answer_status": answer_result.get("status"),
        "concept_status": "skipped",
        "concept_value": None,
        "checked_facts": 0,
        "sources": (),
        "reason": reason,
    }


def _answer_status(concept_result):
    if concept_result.status == "conflict":
        return "conflict"
    if concept_result.value is True:
        return "true"
    if concept_result.value is False:
        return "false"
    return "unknown"


def compare_answer(adapter, answer_result):
    """Compare one existing answer without changing it or the network."""
    answer_type = answer_result.get("answer_type")
    if answer_type in ("binary", "unknown_relation"):
        query = answer_result.get("concept_query")
        if not query:
            return _skipped(answer_result, "实体或关系不完整，无法形成三元组")
        concept = adapter.query(
            query["subject"], query["relation"], query["object"])
        sources = tuple(sorted({
            source for evidence in concept.evidence
            for source in evidence.source_ids
        }))
        actual_status = _answer_status(concept)
        return {
            "match": actual_status == answer_result.get("status"),
            "scope": "binary",
            "answer_status": answer_result.get("status"),
            "concept_status": concept.status,
            "concept_value": concept.value,
            "checked_facts": len(concept.evidence),
            "sources": sources,
            "query": query,
            "rule_path": tuple(
                rid for evidence in concept.evidence for rid in evidence.rule_path),
        }

    if answer_type in ("diet", "action", "reverse_diet"):
        facts = answer_result.get("facts", [])
        if not facts:
            return _skipped(answer_result, "列表答案没有可核对的证据")
        first = facts[0]
        if answer_type == "reverse_diet":
            filters = {"relation": first["relation"],
                       "object": first["object"], "value": True}
            expected = list(answer_result.get("objects", []))
        else:
            filters = {"subject": first["subject"],
                       "relation": first["relation"], "value": True}
            expected = list(answer_result.get("objects", []))
        evidence = adapter.find_evidence(**filters)
        if answer_type == "reverse_diet":
            actual = list(dict.fromkeys(e.triple.subject for e in evidence))
        else:
            actual = list(dict.fromkeys(e.triple.object for e in evidence))
        return {
            "match": actual == expected,
            "scope": answer_type,
            "answer_status": answer_result.get("status"),
            "concept_status": "direct",
            "concept_value": True,
            "checked_facts": len(evidence),
            "sources": tuple(e.source_id for e in evidence),
            "expected_objects": expected,
            "concept_objects": actual,
            "query": filters,
        }

    return _skipped(answer_result, "该答案类型暂不在关系影子核对范围")


def format_shadow_report(report):
    """Render a compact Chinese line suitable for interactive display."""
    if report["match"] is None:
        return f"概念影子：跳过｜{report['reason']}"

    label = "一致" if report["match"] else "不一致"
    if report["scope"] in ("diet", "action", "reverse_diet"):
        text = (
            f"概念影子：{label}｜{report['scope']}｜"
            f"概念证据={report['checked_facts']}条"
        )
        if not report["match"]:
            text += (
                f"｜原列表={report['expected_objects']}"
                f"｜概念列表={report['concept_objects']}"
            )
        return text

    value = report["concept_value"]
    value_text = "" if value is None else f"/{str(value).lower()}"
    text = (
        f"概念影子：{label}｜{report['concept_status']}{value_text}"
        f"｜原结果={report['answer_status']}"
    )
    if report["match"] and report["sources"]:
        text += f"｜来源={'、'.join(report['sources'][:2])}"
    elif report["match"] and report["concept_status"] == "unknown":
        text += "｜无证据"
    if not report["match"]:
        text += "｜已保留原回答"
    return text
