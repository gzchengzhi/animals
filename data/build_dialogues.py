"""
data/build_dialogues.py
=======================
Build multi-turn MCS SFT dialogues from the curated knowledge base.

Each record contains structured messages, a rendered special-token sequence,
a primary intent, a template group, and the facts supporting the answers.
The train/validation/test split is performed by template group, not by randomly
splitting near-duplicate dialogues.
"""

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.build_corpus import load_knowledge_base, validate_knowledge_base
from data.knowledge import build_knowledge_context, retrieve_knowledge


HERE = os.path.dirname(os.path.abspath(__file__))


# Maximum records retained for each five-way surface-template group.
# The two direct-factual intents are newly added below; correction and unknown
# examples are capped so they no longer dominate the training distribution.
INTENT_GROUP_QUOTAS = {
    "diet_coreference": 7,
    "false_premise_correction": 10,
    "category_explanation": 8,
    "unknown_entity": 1,
    "unknown_relation": 8,
    "reverse_diet_query": 7,
    "action_coreference": 6,
    "state_action": 4,
    "diet_comparison": 1,
    "direct_diet": 7,
    "positive_fact_check": 10,
    "context_reading": 20,
}


def natural_join(items):
    items = list(items)
    if not items:
        return "无"
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def display_name(kb, name, variant=0):
    aliases = kb["entities"][name]["aliases"]
    return aliases[variant % len(aliases)]


def fact_value(fact, value=True):
    return {
        "subject": fact["subject"],
        "relation": fact["relation"],
        "object": fact["object"],
        "value": value,
    }


def diet_facts(kb, name):
    return [
        f for f in kb["positive_facts"]
        if f["subject"] == name and f["relation"] == "吃"
    ]


def diet_answer(kb, name, variant=0):
    facts = diet_facts(kb, name)
    objects = [f["object"] for f in facts]
    shown = display_name(kb, name, variant)
    if not objects:
        return f"知识库没有记录{shown}的食物。"
    if len(objects) == 1:
        return f"在 MCS 中，{shown}的食物是{objects[0]}。"
    return f"在 MCS 中，{shown}可以吃{natural_join(objects)}。"


def render_dialogue(messages, knowledge_context=None):
    parts = ["<bos>"]
    if knowledge_context:
        parts.extend(("<facts>", knowledge_context, "<eos>"))
    for message in messages:
        parts.extend((
            f"<{message['role']}>",
            message["content"],
            "<eos>",
        ))
    return "".join(parts)


def add_dialogue(records, seen, intent, variant, messages, facts=None):
    if len(messages) < 2 or len(messages) % 2:
        raise ValueError("每段样本至少包含一轮完整的用户—助手对话")
    for index, message in enumerate(messages):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            raise ValueError("对话角色必须按 user、assistant 交替出现")
    text = render_dialogue(messages)
    if text in seen:
        return
    seen.add(text)
    records.append({
        "domain": "MCS",
        "primary_intent": intent,
        "template_group": f"{intent}_v{variant}",
        "messages": messages,
        "supporting_facts": facts or [],
        "grounded": False,
        "knowledge_context": "",
        "text": text,
    })


def turn(user, assistant):
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def category_supporting_facts(kb, name, category):
    positives = kb["positive_facts"]
    if category == "猎物":
        return [
            f for f in positives
            if f["object"] == name and f["relation"] == "吃"
        ]
    if category == "捕食者":
        return [
            f for f in positives
            if f["subject"] == name and f["relation"] == "吃"
            and kb["entities"][f["object"]]["kind"] == "动物"
        ]
    return diet_facts(kb, name)


def category_explanation(kb, name, category):
    positives = kb["positive_facts"]
    if category == "捕食者":
        fact = next(
            f for f in positives
            if f["subject"] == name and f["relation"] == "吃"
            and kb["entities"][f["object"]]["kind"] == "动物"
        )
        return f"依据是知识库明确记录了{name}吃{fact['object']}。"
    if category == "猎物":
        fact = next(
            f for f in positives
            if f["object"] == name and f["relation"] == "吃"
        )
        return f"依据是知识库明确记录了{fact['subject']}吃{name}。"
    if category == "植食者":
        plants = [
            f["object"] for f in diet_facts(kb, name)
            if kb["entities"][f["object"]]["kind"] == "植物"
        ]
        return f"因为{name}在这里只取食{natural_join(plants)}等植物。"
    if category == "杂食者":
        animals = [
            f["object"] for f in diet_facts(kb, name)
            if kb["entities"][f["object"]]["kind"] == "动物"
        ]
        plants = [
            f["object"] for f in diet_facts(kb, name)
            if kb["entities"][f["object"]]["kind"] == "植物"
        ]
        return f"因为{name}既吃{natural_join(animals)}，也吃{natural_join(plants)}。"
    raise ValueError(f"未知类别：{category}")


def build_dialogues(kb):
    validate_knowledge_base(kb)
    records = []
    seen = set()
    animals = [
        name for name, entity in kb["entities"].items()
        if entity["kind"] == "动物"
    ]
    positives = kb["positive_facts"]
    negatives = kb["negative_facts"]
    positive_keys = {
        (f["subject"], f["relation"], f["object"]) for f in positives
    }
    negative_keys = {
        (f["subject"], f["relation"], f["object"]) for f in negatives
    }

    # 1. Diet question followed by an explicit negative coreference question.
    first_questions = [
        "{s}吃什么？", "请说说{s}的食物。", "想知道{s}平时吃什么。",
        "{s}的食物有哪些？", "可以介绍一下{s}的食谱吗？",
    ]
    followups = [
        "它吃{o}吗？", "那{o}呢，它会吃吗？", "{o}算不算它的食物？",
        "它会不会吃{o}？", "再确认一下，它吃{o}吗？",
    ]
    for name in animals:
        negative = next(
            f for f in negatives
            if f["subject"] == name and f["relation"] == "吃"
        )
        for variant in range(5):
            shown = display_name(kb, name, variant)
            obj = negative["object"]
            messages = (
                turn(first_questions[variant].format(s=shown), diet_answer(kb, name, variant))
                + turn(followups[variant].format(o=obj), f"不，{shown}不吃{obj}。")
            )
            facts = [fact_value(f) for f in diet_facts(kb, name)]
            facts.append(fact_value(negative, False))
            add_dialogue(records, seen, "diet_coreference", variant, messages, facts)

    # 2. Correction of a false premise, followed by a request for the true diet.
    correction_openings = [
        "{s}吃{o}，对吗？", "我认为{s}吃{o}。", "{s}是不是吃{o}？",
        "听说{s}会吃{o}。", "{s}的食物包括{o}，对吧？",
    ]
    correction_followups = [
        "那它吃什么？", "它正确的食物是什么？", "那它平时吃什么？",
        "请告诉我它实际上吃什么。", "它的食谱应该是什么？",
    ]
    for negative in negatives:
        name = negative["subject"]
        if negative["relation"] != "吃" or not diet_facts(kb, name):
            continue
        obj = negative["object"]
        for variant in range(5):
            shown = display_name(kb, name, variant)
            messages = (
                turn(
                    correction_openings[variant].format(s=shown, o=obj),
                    f"这个说法不符合 MCS 的记录，{shown}不吃{obj}。",
                )
                + turn(correction_followups[variant], diet_answer(kb, name, variant))
            )
            facts = [fact_value(negative, False)]
            facts.extend(fact_value(f) for f in diet_facts(kb, name))
            add_dialogue(records, seen, "false_premise_correction", variant, messages, facts)

    # 3. Category confirmation and an explanation grounded in food relations.
    category_openings = [
        "{s}是{c}吗？", "为什么说{s}是{c}？", "{s}属于{c}，对吧？",
        "请判断{s}是不是{c}。", "在 MCS 里，{s}算{c}吗？",
    ]
    category_followups = [
        "为什么？", "判断依据是什么？", "能解释一下吗？",
        "这个类别是怎样得到的？", "它为什么被归到这一类？",
    ]
    for name, entity in kb["entities"].items():
        for category in entity["categories"]:
            for variant in range(5):
                shown = display_name(kb, name, variant)
                explanation = category_explanation(kb, name, category)
                first_answer = (
                    explanation if variant == 1
                    else f"是的，在 MCS 中{shown}属于{category}。"
                )
                second_answer = explanation
                if variant == 1:
                    second_answer = "换句话说，这个类别来自已记录的取食关系，而不是肥或饿等临时状态。"
                messages = (
                    turn(
                        category_openings[variant].format(s=shown, c=category),
                        first_answer,
                    )
                    + turn(category_followups[variant], second_answer)
                )
                add_dialogue(
                    records, seen, "category_explanation", variant, messages,
                    [fact_value(f) for f in category_supporting_facts(kb, name, category)],
                )

    # 4. Unknown entities must not trigger fabricated diets.
    unknown_entities = ["狮子", "熊猫", "狼", "大象", "鲨鱼"]
    for variant, unknown in enumerate(unknown_entities):
        messages = (
            turn(
                f"{unknown}吃什么？",
                f"我的 MCS 知识库没有{unknown}的信息，因此不知道它吃什么。",
            )
            + turn(
                f"那{unknown}吃羊吗？",
                "这也没有收录。我不能把未知信息猜成肯定或否定答案。",
            )
        )
        add_dialogue(records, seen, "unknown_entity", variant, messages)

    # 5. Known entities with an unrecorded pair: unknown is not false.
    absent_pairs = []
    for subject in animals:
        pairs_for_subject = []
        for obj in kb["entities"]:
            key = (subject, "吃", obj)
            if key not in positive_keys and key not in negative_keys:
                pairs_for_subject.append((subject, obj))
        absent_pairs.extend(pairs_for_subject[:2])
    unknown_openings = [
        "{s}吃{o}吗？", "知识库里有没有{s}吃{o}的记录？",
        "能否确认{s}吃{o}？", "{s}会不会吃{o}？", "请判断{s}是否吃{o}。",
    ]
    for subject, obj in absent_pairs:
        for variant in range(5):
            shown = display_name(kb, subject, variant)
            messages = (
                turn(
                    unknown_openings[variant].format(s=shown, o=obj),
                    f"知识库没有记录{shown}是否吃{obj}，所以我不知道。",
                )
                + turn(
                    "所以这是明确不吃吗？",
                    "不能这样说。这里只是未收录，未收录不等于明确否定。",
                )
            )
            add_dialogue(records, seen, "unknown_relation", variant, messages)

    # 6. Reverse diet query followed by a diet question about one eater.
    reverse_openings = [
        "哪些动物吃{o}？", "谁吃{o}？", "吃{o}的动物有哪些？",
        "请找出以{o}为食的动物。", "哪些动物的食物包括{o}？",
    ]
    for obj in kb["entities"]:
        eat_facts = [
            f for f in positives if f["relation"] == "吃" and f["object"] == obj
        ]
        if not eat_facts:
            continue
        eaters = [f["subject"] for f in eat_facts]
        for variant in range(5):
            first = eaters[0]
            messages = (
                turn(
                    reverse_openings[variant].format(o=obj),
                    f"知识库中，吃{obj}的动物有{natural_join(eaters)}。",
                )
                + turn(
                    f"那{display_name(kb, first, variant)}还吃什么？",
                    diet_answer(kb, first, variant),
                )
            )
            facts = [fact_value(f) for f in eat_facts]
            facts.extend(fact_value(f) for f in diet_facts(kb, first))
            add_dialogue(records, seen, "reverse_diet_query", variant, messages, facts)

    # 7. Catch and chase coreference using only pairs for which both are true.
    chase = {
        (f["subject"], f["object"]): f for f in positives if f["relation"] == "追"
    }
    catch = {
        (f["subject"], f["object"]): f for f in positives if f["relation"] == "抓"
    }
    action_openings = [
        "{s}会抓{o}吗？", "{s}抓{o}，对吗？", "知识库里有{s}抓{o}吗？",
        "请确认{s}是否抓{o}。", "{s}有没有抓{o}的行为？",
    ]
    action_followups = [
        "它也会追{o}吗？", "那它会追逐{o}吗？", "它是否还有追{o}的行为？",
        "再确认一下，它追{o}吗？", "它会不会追{o}？",
    ]
    for pair in sorted(set(chase) & set(catch)):
        subject, obj = pair
        for variant in range(5):
            shown = display_name(kb, subject, variant)
            messages = (
                turn(
                    action_openings[variant].format(s=shown, o=obj),
                    f"会，知识库记录了{shown}抓{obj}。",
                )
                + turn(
                    action_followups[variant].format(o=obj),
                    f"会，{shown}追{obj}也是肯定事实。",
                )
            )
            add_dialogue(
                records, seen, "action_coreference", variant, messages,
                [fact_value(catch[pair]), fact_value(chase[pair])],
            )

    # 8. A temporary state followed by possible chase and catch actions.
    state_openings = [
        "饿{s}可能会追什么？", "处于饿状态的{s}会追逐哪些动物？",
        "如果{s}饿了，它可能追谁？", "请根据事实说明饿{s}的追逐对象。",
        "饿{s}的追逐对象有哪些？",
    ]
    state_followups = [
        "它可能抓什么？", "它会捕捉哪些动物？", "它的捕捉对象是谁？",
        "再列一下它可能抓的对象。", "它有没有捕捉行为？对象是什么？",
    ]
    for subject in animals:
        chases = [f for f in positives if f["subject"] == subject and f["relation"] == "追"]
        catches = [f for f in positives if f["subject"] == subject and f["relation"] == "抓"]
        if not chases or not catches:
            continue
        for variant in range(5):
            shown = display_name(kb, subject, variant)
            messages = (
                turn(
                    state_openings[variant].format(s=shown),
                    f"根据已有事实，它可能追{natural_join(f['object'] for f in chases)}。",
                )
                + turn(
                    state_followups[variant],
                    f"知识库记录的捕捉对象有{natural_join(f['object'] for f in catches)}。",
                )
            )
            facts = [fact_value(f) for f in chases + catches]
            add_dialogue(records, seen, "state_action", variant, messages, facts)

    # 9. A fixed compositional comparison with two plant-eating animals.
    comparison_questions = [
        "羊和牛都吃草吗？", "羊和牛的食物一样吗？", "羊吃草，牛呢？",
        "请比较羊和牛的食谱。", "羊和牛为什么都算植食者？",
    ]
    comparison_answers = [
        "是的，它们都吃草。", "在 MCS 中，它们都吃草和麦。",
        "牛也吃草。", "两者已收录的植物食物都包括草和麦。",
        "因为它们在这里只取食植物。",
    ]
    for variant in range(5):
        messages = (
            turn(comparison_questions[variant], comparison_answers[variant])
            + turn("它们吃肉吗？", "不吃。知识库明确记录了羊和牛都不吃肉。")
        )
        comparison_facts = [
            fact_value(f) for f in positives
            if f["relation"] == "吃" and f["subject"] in {"羊", "牛"}
        ]
        comparison_facts.extend(
            fact_value(f, False) for f in negatives
            if f["relation"] == "吃" and f["object"] == "肉"
            and f["subject"] in {"羊", "牛"}
        )
        add_dialogue(records, seen, "diet_comparison", variant, messages, comparison_facts)

    # 10. Direct single-turn diet questions counterbalance correction/unknown data.
    for name in animals:
        for variant in range(5):
            shown = display_name(kb, name, variant)
            messages = turn(
                first_questions[variant].format(s=shown),
                diet_answer(kb, name, variant),
            )
            add_dialogue(
                records, seen, "direct_diet", variant, messages,
                [fact_value(f) for f in diet_facts(kb, name)],
            )

    # 11. Positive fact verification followed by an open diet question.
    positive_openings = [
        "{s}吃{o}吗？", "{s}是不是吃{o}？", "请确认{s}是否吃{o}。",
        "{s}会吃{o}吗？", "{s}的食物包括{o}，对吗？",
    ]
    for fact in positives:
        if fact["relation"] != "吃":
            continue
        name = fact["subject"]
        obj = fact["object"]
        for variant in range(5):
            shown = display_name(kb, name, variant)
            shown_obj = display_name(kb, obj, variant)
            messages = (
                turn(
                    positive_openings[variant].format(s=shown, o=shown_obj),
                    f"是的，{shown}吃{shown_obj}。",
                )
                + turn("它还吃什么？", diet_answer(kb, name, variant))
            )
            facts = [fact_value(fact)]
            facts.extend(fact_value(f) for f in diet_facts(kb, name))
            add_dialogue(records, seen, "positive_fact_check", variant, messages, facts)

    return records


def balance_dialogues(records, seed=1337):
    """Cap overrepresented intents per template group without moving splits."""
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record["template_group"]].append((index, record))

    selected_indices = set()
    for group, indexed_records in grouped.items():
        intent = indexed_records[0][1]["primary_intent"]
        quota = INTENT_GROUP_QUOTAS.get(intent, len(indexed_records))
        rng = random.Random(f"{seed}:{group}")
        candidates = list(indexed_records)
        rng.shuffle(candidates)
        for index, _ in candidates[:quota]:
            selected_indices.add(index)
    return [record for index, record in enumerate(records) if index in selected_indices]


def make_grounded_turn_examples(record, kb):
    """Create one training example per assistant turn with turn-local facts."""
    examples = []
    messages = record["messages"]
    for assistant_index in range(1, len(messages), 2):
        history = copy.deepcopy(messages[:assistant_index])
        example_messages = copy.deepcopy(messages[:assistant_index + 1])
        question = history[-1]["content"]
        facts = retrieve_knowledge(kb, question, history)
        context = build_knowledge_context(facts, kb)

        grounded = {
            key: copy.deepcopy(value)
            for key, value in record.items()
            if key not in {"messages", "supporting_facts", "text", "dialogue_id"}
        }
        grounded.update({
            "messages": example_messages,
            "supporting_facts": facts,
            "grounded": True,
            "knowledge_context": context,
            "supervise_last_assistant_only": True,
            "context_variant": "turn_retrieval",
            "target_turn": assistant_index // 2 + 1,
            "dialogue_id": (
                f"grounded-{record['dialogue_id']}-turn{assistant_index // 2 + 1}"
            ),
        })
        grounded["text"] = render_dialogue(example_messages, context)
        examples.append(grounded)
    return examples


def _reading_distractor(positives, target, index):
    for offset in range(1, len(positives)):
        candidate = positives[(index + offset) % len(positives)]
        if candidate["subject"] != target["subject"] and candidate["relation"] == "吃":
            return fact_value(candidate)
    return None


def build_context_reading_examples(kb):
    """Force the model to read fact subsets instead of memorizing QA pairs."""
    records = []
    positives = kb["positive_facts"]
    negatives = kb["negative_facts"]
    direct_questions = [
        "{s}吃什么？", "请说说{s}的食物。", "{s}的食物有哪些？",
        "想知道{s}吃什么。", "介绍一下{s}的食谱。",
    ]
    binary_questions = [
        "{s}吃{o}吗？", "{s}是不是吃{o}？", "请确认{s}是否吃{o}。",
        "{s}会吃{o}吗？", "{s}的食物包括{o}，对吗？",
    ]

    def add(fact, variant, negative=False, distractor=None):
        subject = fact["subject"]
        obj = fact["object"]
        shown = display_name(kb, subject, variant)
        shown_obj = display_name(kb, obj, variant)
        target = fact_value(fact, not negative)
        facts = [target]
        if distractor:
            facts.append(distractor)
        context = build_knowledge_context(facts, kb)
        if negative:
            user = binary_questions[variant].format(s=shown, o=shown_obj)
            answer = f"不，{shown}不吃{shown_obj}。"
        else:
            user = direct_questions[variant].format(s=shown)
            answer = f"知识库记录了{shown}吃{shown_obj}。"
        messages = turn(user, answer)
        records.append({
            "domain": "MCS",
            "primary_intent": "context_reading",
            "template_group": f"context_reading_v{variant}",
            "messages": messages,
            "supporting_facts": facts,
            "grounded": True,
            "knowledge_context": context,
            "supervise_last_assistant_only": True,
            "context_variant": "single_fact_with_distractor" if distractor else "single_fact",
            "text": render_dialogue(messages, context),
        })

    for index, fact in enumerate(f for f in positives if f["relation"] == "吃"):
        for variant in range(5):
            distractor = (
                _reading_distractor(positives, fact, index + variant)
                if variant >= 2 else None
            )
            add(fact, variant, negative=False, distractor=distractor)

    for index, fact in enumerate(f for f in negatives if f["relation"] == "吃"):
        if kb["entities"][fact["subject"]]["kind"] != "动物":
            continue
        for variant in range(5):
            distractor = (
                _reading_distractor(positives, fact, index + variant)
                if variant >= 2 else None
            )
            add(fact, variant, negative=True, distractor=distractor)
    return records


def split_by_template_group(records, seed=1337):
    """Give each intent three train, one validation, one test template group."""
    by_intent = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_intent[record["primary_intent"]][record["template_group"]].append(record)

    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    assignments = {}
    for intent, groups in sorted(by_intent.items()):
        names = sorted(groups)
        if len(names) < 3:
            raise ValueError(f"意图 {intent} 至少需要三个模板组")
        rng.shuffle(names)
        n_test = max(1, round(len(names) * 0.15))
        n_validation = max(1, round(len(names) * 0.15))
        if len(names) - n_test - n_validation < 1:
            raise ValueError(f"意图 {intent} 的模板组不足以划分训练集")
        selected = {
            "test": names[:n_test],
            "validation": names[n_test:n_test + n_validation],
            "train": names[n_test + n_validation:],
        }
        assignments[intent] = selected
        for split, group_names in selected.items():
            for group in group_names:
                splits[split].extend(groups[group])

    for split, items in splits.items():
        rng.shuffle(items)
        for index, record in enumerate(items):
            record["split"] = split
            record["dialogue_id"] = f"{split}-{index:06d}"

    all_group_sets = []
    for items in splits.values():
        all_group_sets.append({r["template_group"] for r in items})
    assert all_group_sets[0].isdisjoint(all_group_sets[1])
    assert all_group_sets[0].isdisjoint(all_group_sets[2])
    assert all_group_sets[1].isdisjoint(all_group_sets[2])
    return splits, assignments


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default=os.path.join(HERE, "mcs_kb.json"))
    parser.add_argument("--output-dir", default=HERE)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    kb = load_knowledge_base(args.kb)
    unbalanced_records = build_dialogues(kb)
    records = balance_dialogues(unbalanced_records, args.seed)
    splits, assignments = split_by_template_group(records, args.seed)

    grounded_splits = {}
    for split, items in splits.items():
        grounded_splits[split] = [
            example
            for record in items
            for example in make_grounded_turn_examples(record, kb)
        ]
    turn_example_count = sum(len(items) for items in grounded_splits.values())

    reading_records = build_context_reading_examples(kb)
    reading_records = balance_dialogues(reading_records, args.seed + 17)
    reading_splits, reading_assignments = split_by_template_group(
        reading_records, args.seed + 17,
    )
    for split, items in reading_splits.items():
        for record in items:
            record["dialogue_id"] = "reading-" + record["dialogue_id"]
        grounded_splits[split].extend(items)
        random.Random(args.seed + 23).shuffle(grounded_splits[split])
    os.makedirs(args.output_dir, exist_ok=True)

    for split, items in splits.items():
        write_jsonl(os.path.join(args.output_dir, f"dialogue_{split}.jsonl"), items)
        write_jsonl(
            os.path.join(args.output_dir, f"dialogue_grounded_{split}.jsonl"),
            grounded_splits[split],
        )

    stats = {
        "dialogues_before_balancing": len(unbalanced_records),
        "dialogues": len(records),
        "grounded_dialogues": sum(len(items) for items in grounded_splits.values()),
        "grounded_turn_examples": turn_example_count,
        "context_reading_examples": len(reading_records),
        "grounded_supervision": "last_assistant_only",
        "max_facts_per_example": 4,
        "unique_rendered_texts": len({r["text"] for r in records}),
        "assistant_turns": sum(
            sum(m["role"] == "assistant" for m in r["messages"]) for r in records
        ),
        "single_turn_dialogues": sum(len(r["messages"]) == 2 for r in records),
        "splits": {name: len(items) for name, items in splits.items()},
        "grounded_splits": {name: len(items) for name, items in grounded_splits.items()},
        "intents_before_balancing": dict(sorted(Counter(
            r["primary_intent"] for r in unbalanced_records
        ).items())),
        "intents": dict(sorted(Counter(r["primary_intent"] for r in records).items())),
        "template_groups": len({r["template_group"] for r in records}),
        "template_group_assignments": assignments,
        "context_reading_assignments": reading_assignments,
        "intent_group_quotas": INTENT_GROUP_QUOTAS,
        "seed": args.seed,
    }
    with open(os.path.join(args.output_dir, "dialogue_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
