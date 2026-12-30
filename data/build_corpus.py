"""
data/build_corpus.py
====================
Validate the curated Mini Chinese Language System (MCS) knowledge base and
generate a training corpus exclusively from its positive facts.

Run directly:
    python data/build_corpus.py --validate-only
    python data/build_corpus.py
    python data/build_corpus.py --sentences 4500 --seed 1337
"""

import argparse
from collections import Counter
import json
import math
import os
import random


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KB_PATH = os.path.join(HERE, "mcs_kb.json")
DEFAULT_OUTPUT_PATH = os.path.join(HERE, "mcs_corpus.txt")


class KnowledgeBaseError(ValueError):
    """Raised when the knowledge base is structurally or semantically invalid."""


def fact_key(fact):
    """Return the canonical identity of a subject-relation-object triple."""
    return fact["subject"], fact["relation"], fact["object"]


def load_knowledge_base(path=DEFAULT_KB_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_fact_references(kb, fact, section, index):
    prefix = f"{section}[{index}]"
    missing = {"subject", "relation", "object"} - set(fact)
    if missing:
        raise KnowledgeBaseError(f"{prefix} 缺少字段：{sorted(missing)}")

    entities = kb["entities"]
    relations = kb["relations"]
    subject = fact["subject"]
    relation = fact["relation"]
    obj = fact["object"]

    if subject not in entities:
        raise KnowledgeBaseError(f"{prefix} 引用了未知主语：{subject}")
    if obj not in entities:
        raise KnowledgeBaseError(f"{prefix} 引用了未知宾语：{obj}")
    if relation not in relations:
        raise KnowledgeBaseError(f"{prefix} 引用了未知关系：{relation}")
    weight = fact.get("weight", 1.0)
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or not 0 < weight <= 2):
        raise KnowledgeBaseError(
            f"{prefix} 的 weight 必须是 (0, 2] 内的有限数值；它不是事实概率")


def _validate_role_consistency(kb):
    """Check that functional roles agree with the curated positive facts."""
    entities = kb["entities"]
    positives = kb["positive_facts"]

    for name, entity in entities.items():
        categories = set(entity["categories"])

        if "捕食者" in categories:
            if not any(
                f["subject"] == name
                and f["relation"] == "吃"
                and entities[f["object"]]["kind"] == "动物"
                for f in positives
            ):
                raise KnowledgeBaseError(f"{name} 标为捕食者，但没有捕食动物的肯定事实")

        if "猎物" in categories:
            if not any(
                f["object"] == name
                and f["relation"] == "吃"
                and entities[f["subject"]]["kind"] == "动物"
                for f in positives
            ):
                raise KnowledgeBaseError(f"{name} 标为猎物，但没有被其他动物捕食的肯定事实")

        if "植食者" in categories:
            eats_plant = any(
                f["subject"] == name
                and f["relation"] == "吃"
                and entities[f["object"]]["kind"] == "植物"
                for f in positives
            )
            eats_non_plant = any(
                f["subject"] == name
                and f["relation"] == "吃"
                and entities[f["object"]]["kind"] != "植物"
                for f in positives
            )
            if not eats_plant or eats_non_plant:
                raise KnowledgeBaseError(
                    f"{name} 的植食者类别与其食性事实不一致"
                )

        if "杂食者" in categories:
            food_kinds = {
                entities[f["object"]]["kind"]
                for f in positives
                if f["subject"] == name and f["relation"] == "吃"
            }
            if not {"植物", "动物"}.issubset(food_kinds):
                raise KnowledgeBaseError(
                    f"{name} 标为杂食者，但必须同时具有取食植物和动物的肯定事实"
                )


def validate_knowledge_base(kb):
    """Validate structure, references, uniqueness, truth values and roles."""
    required = {
        "entities",
        "kinds",
        "categories",
        "relations",
        "states",
        "positive_facts",
        "negative_facts",
    }
    missing = required - set(kb)
    if missing:
        raise KnowledgeBaseError(f"知识库缺少顶层字段：{sorted(missing)}")

    entities = kb["entities"]
    kinds = set(kb["kinds"])
    categories = set(kb["categories"])
    relations = kb["relations"]

    alias_owner = {}
    for name, entity in entities.items():
        if entity.get("kind") not in kinds:
            raise KnowledgeBaseError(f"实体 {name} 的 kind 无效")
        unknown_categories = set(entity.get("categories", [])) - categories
        if unknown_categories:
            raise KnowledgeBaseError(
                f"实体 {name} 含有未定义类别：{sorted(unknown_categories)}"
            )
        aliases = entity.get("aliases", [])
        if not aliases or name not in aliases:
            raise KnowledgeBaseError(f"实体 {name} 的 aliases 必须包含规范名称")
        for alias in aliases:
            if alias in alias_owner:
                raise KnowledgeBaseError(
                    f"别名 {alias} 同时属于 {alias_owner[alias]} 和 {name}"
                )
            alias_owner[alias] = name

    for relation, rule in relations.items():
        if not rule.get("subject_kinds") or not rule.get("object_kinds"):
            raise KnowledgeBaseError(f"关系 {relation} 缺少主语或宾语类型约束")
        invalid = (
            set(rule["subject_kinds"]) | set(rule["object_kinds"])
        ) - kinds
        if invalid:
            raise KnowledgeBaseError(f"关系 {relation} 含有未知类型：{sorted(invalid)}")

    for state, rule in kb["states"].items():
        invalid = set(rule.get("applies_to_kinds", [])) - kinds
        if invalid or not rule.get("applies_to_kinds"):
            raise KnowledgeBaseError(f"状态 {state} 的适用范围无效")
        for field in ("attributive_template", "predicative_template"):
            if "{entity}" not in rule.get(field, ""):
                raise KnowledgeBaseError(f"状态 {state} 的 {field} 缺少 {{entity}}")

    seen = {}
    for section in ("positive_facts", "negative_facts"):
        for index, fact in enumerate(kb[section]):
            _validate_fact_references(kb, fact, section, index)
            key = fact_key(fact)
            if key in seen:
                raise KnowledgeBaseError(
                    f"事实冲突或重复：{key} 同时出现在 {seen[key]} 和 {section}[{index}]"
                )
            seen[key] = f"{section}[{index}]"

    for index, fact in enumerate(kb["positive_facts"]):
        weight = fact.get("frequency_weight")
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or weight <= 0:
            raise KnowledgeBaseError(
                f"positive_facts[{index}] 的 frequency_weight 必须是正数"
            )
        relation = relations[fact["relation"]]
        subject_kind = entities[fact["subject"]]["kind"]
        object_kind = entities[fact["object"]]["kind"]
        if subject_kind not in relation["subject_kinds"]:
            raise KnowledgeBaseError(
                f"肯定事实 {fact_key(fact)} 的主语类型 {subject_kind} 不符合关系约束"
            )
        if object_kind not in relation["object_kinds"]:
            raise KnowledgeBaseError(
                f"肯定事实 {fact_key(fact)} 的宾语类型 {object_kind} 不符合关系约束"
            )

    _validate_role_consistency(kb)

    relation_counts = Counter(f["relation"] for f in kb["positive_facts"])
    return {
        "entities": len(entities),
        "aliases": len(alias_owner),
        "positive_facts": len(kb["positive_facts"]),
        "negative_facts": len(kb["negative_facts"]),
        "positive_facts_by_relation": dict(sorted(relation_counts.items())),
    }


def _weighted_choice(rng, facts):
    return rng.choices(
        facts,
        weights=[fact["frequency_weight"] for fact in facts],
        k=1,
    )[0]


def _animal_names(kb):
    return [
        name
        for name, entity in kb["entities"].items()
        if entity["kind"] == "动物"
    ]


def _render_fact(rng, kb, fact, allow_states=True):
    subject = fact["subject"]
    obj = fact["object"]

    if allow_states:
        states = list(kb["states"])
        for role, entity_name in (("subject", subject), ("object", obj)):
            entity = kb["entities"][entity_name]
            if entity["kind"] == "动物" and rng.random() < 0.3:
                state = rng.choice(states)
                rendered = kb["states"][state]["attributive_template"].format(
                    entity=entity_name
                )
                if role == "subject":
                    subject = rendered
                else:
                    obj = rendered

    return subject + fact["relation"] + obj + "。"


def _render_state(rng, kb):
    entity = rng.choice(_animal_names(kb))
    state = rng.choice(list(kb["states"]))
    return kb["states"][state]["predicative_template"].format(entity=entity)


def generate_corpus(n_sentences=4500, seed=1337, kb=None):
    """Generate a reproducible corpus with full positive-fact coverage."""
    if kb is None:
        kb = load_knowledge_base()
    validate_knowledge_base(kb)

    positives = kb["positive_facts"]
    if n_sentences < len(positives):
        raise ValueError(
            f"n_sentences 至少为 {len(positives)}，才能保证每条肯定事实出现一次"
        )

    rng = random.Random(seed)
    eat_facts = [fact for fact in positives if fact["relation"] == "吃"]
    action_facts = [fact for fact in positives if fact["relation"] != "吃"]

    # First include every fact once, then sample the remainder by frequency.
    sentences = [
        _render_fact(rng, kb, fact, allow_states=False) for fact in positives
    ]
    while len(sentences) < n_sentences:
        draw = rng.random()
        if draw < 0.70:
            sentence = _render_fact(rng, kb, _weighted_choice(rng, eat_facts))
        elif draw < 0.95:
            sentence = _render_fact(rng, kb, _weighted_choice(rng, action_facts))
        else:
            sentence = _render_state(rng, kb)
        sentences.append(sentence)

    rng.shuffle(sentences)
    return sentences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default=DEFAULT_KB_PATH, help="知识库 JSON 路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="语料输出路径")
    parser.add_argument("--sentences", type=int, default=4500, help="生成句数")
    parser.add_argument("--seed", type=int, default=1337, help="随机种子")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只检查知识库，不生成语料",
    )
    args = parser.parse_args()

    kb = load_knowledge_base(args.kb)
    stats = validate_knowledge_base(kb)
    print("知识库检查通过：")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.validate_only:
        return

    sentences = generate_corpus(
        n_sentences=args.sentences,
        seed=args.seed,
        kb=kb,
    )
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(sentences))
    print(f"已生成 {len(sentences)} 个句子：{args.output}")


if __name__ == "__main__":
    main()
