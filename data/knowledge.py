"""
data/knowledge.py
=================
Shared, dependency-free knowledge rendering and retrieval for grounded MCS
training data and inference. This module must not import PyTorch.
"""


OUT_OF_DOMAIN_ENTITIES = ("狮子", "熊猫", "狼", "大象", "鲨鱼")


def fact_key(fact):
    return (
        fact["subject"],
        fact["relation"],
        fact["object"],
        bool(fact.get("value", True)),
    )


def surface_name(kb, name):
    """Use the more conversational alias consistently in grounded prompts."""
    return kb["entities"][name]["aliases"][-1]


def fact_to_text(fact, kb):
    subject = surface_name(kb, fact["subject"])
    obj = surface_name(kb, fact["object"])
    relation = fact["relation"]
    value = bool(fact.get("value", True))

    if not value:
        if relation == "吃":
            return f"{subject}不吃{obj}。"
        return f"{subject}不会{relation}{obj}。"
    if relation == "吃":
        return f"{subject}吃{obj}。"
    if relation == "追":
        return f"{subject}会追逐{obj}。"
    if relation == "抓":
        return f"{subject}会捕捉{obj}。"
    if relation == "赶":
        return f"{subject}会驱赶{obj}。"
    raise ValueError(f"未知关系：{relation}")


def build_knowledge_context(facts, kb):
    """Render deduplicated facts, or an explicit empty-knowledge statement."""
    lines = []
    seen = set()
    for fact in facts:
        key = fact_key(fact)
        if key in seen:
            continue
        seen.add(key)
        lines.append(fact_to_text(fact, kb))
    if not lines:
        return "知识库没有记录。"
    return "\n".join(lines)


def mentioned_entities(text, kb):
    """Find non-overlapping canonical entity mentions, longest aliases first."""
    aliases = []
    for name, entity in kb["entities"].items():
        for alias in entity["aliases"]:
            aliases.append((alias, name))
    aliases.sort(key=lambda item: len(item[0]), reverse=True)

    spans = []
    for alias, name in aliases:
        start = 0
        while True:
            index = text.find(alias, start)
            if index < 0:
                break
            end = index + len(alias)
            if not any(index < old_end and end > old_start for old_start, old_end, _ in spans):
                spans.append((index, end, name))
            start = end
    return [name for _, _, name in sorted(spans)]


def _all_facts(kb):
    return (
        [dict(f, value=True) for f in kb["positive_facts"]]
        + [dict(f, value=False) for f in kb["negative_facts"]]
    )


def retrieve_knowledge(kb, question, history=None, max_facts=4):
    """Retrieve a small, turn-specific fact set for training and inference.

    Binary entity-pair questions return only the matching triple. Open diet and
    reverse questions favor positive subject/object facts. This keeps the
    context short enough for the 128-token teaching model.
    """
    history = history or []
    if any(name in question for name in OUT_OF_DOMAIN_ENTITIES):
        return []

    current = mentioned_entities(question, kb)
    selected = list(dict.fromkeys(current))
    context_markers = ("它", "那", "呢", "为什么", "还有", "所以", "这类", "这种")
    if not selected or any(marker in question for marker in context_markers):
        for message in reversed(history[:-1]):
            inherited = mentioned_entities(message["content"], kb)
            if inherited:
                for name in inherited:
                    if name not in selected:
                        selected.append(name)
                break
    if not selected:
        return []

    relations = [r for r in kb["relations"] if r in question]
    if "食物" in question or "食谱" in question or "类别" in question:
        relations = ["吃"]
    candidates = _all_facts(kb)
    if relations:
        candidates = [f for f in candidates if f["relation"] in relations]

    selected_set = set(selected)
    pair_matches = [
        f for f in candidates
        if f["subject"] in selected_set and f["object"] in selected_set
    ]

    binary_markers = ("吗", "对吗", "是不是", "是否", "会不会", "有没有", "对吧")
    if relations and len(selected_set) >= 2 and any(m in question for m in binary_markers):
        # A direct pair question must not be answered from unrelated facts.
        return pair_matches[:max_facts]

    subject_matches = [
        f for f in candidates
        if f["subject"] in selected_set and f not in pair_matches
    ]
    object_matches = [
        f for f in candidates
        if f["object"] in selected_set
        and f not in pair_matches
        and f not in subject_matches
    ]

    reverse_query = any(marker in question for marker in ("谁", "哪些", "什么动物"))
    open_diet = (
        any(marker in question for marker in ("吃什么", "食物", "食谱"))
        and not any(m in question for m in binary_markers)
    )
    if reverse_query:
        ordered = [f for f in object_matches if f["value"]] + subject_matches
    elif open_diet:
        # Use only currently named subjects for open diet answers; inherited
        # entities remain available for pair questions but should not add noise.
        current_set = set(current)
        current_diet = [
            f for f in candidates
            if f["value"] and f["subject"] in current_set
        ]
        other_diet = [
            f for f in subject_matches
            if f["value"] and f["subject"] not in current_set
        ]
        ordered = current_diet + other_diet
    else:
        ordered = pair_matches + subject_matches + object_matches

    deduplicated = []
    seen = set()
    for fact in ordered:
        key = fact_key(fact)
        if key not in seen:
            seen.add(key)
            deduplicated.append(fact)
        if len(deduplicated) >= max_facts:
            break
    return deduplicated
