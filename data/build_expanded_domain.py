"""Build a small curated animal/adjective extension for the concept network."""

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concept import ConceptNetworkAdapter


NEW_ENTITIES = {
    "兔": {"aliases": ["兔", "小兔", "兔子"], "kind": "动物", "categories": ["猎物", "植食者"]},
    "鹿": {"aliases": ["鹿", "小鹿"], "kind": "动物", "categories": ["猎物", "植食者"]},
    "鼠": {"aliases": ["鼠", "老鼠"], "kind": "动物", "categories": ["猎物", "杂食者"]},
    "猫": {"aliases": ["猫", "小猫"], "kind": "动物", "categories": ["捕食者"]},
    "鱼": {"aliases": ["鱼", "小鱼"], "kind": "动物", "categories": ["猎物"]},
    "强壮": {"aliases": ["强壮"], "kind": "属性", "categories": []},
    "敏捷": {"aliases": ["敏捷"], "kind": "属性", "categories": []},
    "温顺": {"aliases": ["温顺"], "kind": "属性", "categories": []},
    "胆小": {"aliases": ["胆小"], "kind": "属性", "categories": []},
    "可爱": {"aliases": ["可爱"], "kind": "属性", "categories": []},
    "凶猛": {"aliases": ["凶猛"], "kind": "属性", "categories": []},
}


def fact(subject, relation, obj):
    return {"subject": subject, "relation": relation, "object": obj}


def rule(rule_id, head, body):
    return {"rule_id": rule_id, "head": head, "body": body}


def pattern(subject, relation, obj):
    return {"subject": subject, "relation": relation, "object": obj}


def build_kb(base_kb):
    kb = copy.deepcopy(base_kb)
    kb["name"] = "MCS 小动物与属性概念网络扩展知识库"
    kb["description"] += " 新增动物、关系、属性和类别推导规则均为人工审定的 MCS 教学设定。"
    kb["entities"].update(NEW_ENTITIES)
    kb["kinds"] = list(dict.fromkeys(kb["kinds"] + ["属性"]))
    kb["relations"].update({
        "类型": {"description": "实体的 MCS 基本类型。"},
        "属于": {"description": "动物所属的 MCS 功能角色。"},
        "具有": {"description": "动物具有的审定描述属性。"},
    })
    kb["revision_notes"].append("扩展版由概念网络直接回答；实体类别元数据仅用于验收，不作为运行时答案来源。")

    animal_relations = [
        ("猫", "吃", "鼠"), ("猫", "吃", "鱼"),
        ("狐", "吃", "兔"), ("狐", "吃", "鼠"),
        ("虎", "吃", "兔"), ("虎", "吃", "鹿"),
        ("兔", "吃", "草"), ("兔", "吃", "麦"),
        ("鹿", "吃", "草"), ("鹿", "吃", "麦"),
        ("鼠", "吃", "麦"), ("鼠", "吃", "肉"),
        ("猫", "抓", "鼠"), ("猫", "追", "鼠"), ("猫", "抓", "鱼"),
        ("虎", "追", "鹿"), ("虎", "抓", "鹿"), ("虎", "追", "兔"),
        ("狐", "追", "兔"), ("狐", "抓", "兔"), ("狐", "追", "鼠"),
        ("狗", "追", "兔"),
    ]
    attributes = [
        ("虎", "强壮"), ("虎", "凶猛"), ("牛", "强壮"), ("狗", "强壮"),
        ("猫", "敏捷"), ("猫", "可爱"),
        ("兔", "敏捷"), ("兔", "温顺"), ("兔", "胆小"), ("兔", "可爱"),
        ("鹿", "敏捷"), ("鹿", "温顺"),
        ("羊", "温顺"), ("鼠", "胆小"), ("狐", "敏捷"),
    ]
    negatives = [
        ("兔", "吃", "肉"), ("鹿", "吃", "肉"),
        ("猫", "吃", "草"), ("猫", "吃", "麦"),
        ("鼠", "吃", "虎"), ("鱼", "吃", "猫"),
        ("兔", "吃", "虎"), ("鹿", "吃", "虎"),
        ("兔", "追", "虎"), ("鹿", "追", "虎"),
    ]
    negative_attributes = [
        ("羊", "凶猛"), ("兔", "凶猛"), ("鹿", "凶猛"), ("鼠", "强壮"),
    ]

    kb["positive_facts"].extend(fact(s, r, o) for s, r, o in animal_relations)
    kb["positive_facts"].extend(fact(s, "具有", o) for s, o in attributes)
    kb["negative_facts"].extend(fact(s, r, o) for s, r, o in negatives)
    kb["negative_facts"].extend(fact(s, "具有", o) for s, o in negative_attributes)

    for name, entity in kb["entities"].items():
        if entity["kind"] != "属性":
            kb["positive_facts"].append(fact(name, "类型", entity["kind"]))
    for name in ("羊", "牛", "虫", "兔", "鹿"):
        kb["positive_facts"].append(fact(name, "属于", "植食者"))

    kb["rules"] = [
        rule("predator_from_eating_animal", pattern("?x", "属于", "捕食者"), [
            pattern("?x", "吃", "?y"), pattern("?y", "类型", "动物")]),
        rule("prey_from_being_eaten", pattern("?x", "属于", "猎物"), [
            pattern("?y", "吃", "?x"), pattern("?x", "类型", "动物")]),
        rule("omnivore_from_plant_and_animal", pattern("?x", "属于", "杂食者"), [
            pattern("?x", "吃", "?y"), pattern("?y", "类型", "植物"),
            pattern("?x", "吃", "?z"), pattern("?z", "类型", "动物")]),
        rule("omnivore_from_plant_and_food", pattern("?x", "属于", "杂食者"), [
            pattern("?x", "吃", "?y"), pattern("?y", "类型", "植物"),
            pattern("?x", "吃", "?z"), pattern("?z", "类型", "食物")]),
    ]
    return kb


def validate(kb, adapter):
    mismatches = []
    for value, key in ((True, "positive_facts"), (False, "negative_facts")):
        for item in kb[key]:
            result = adapter.query(item["subject"], item["relation"], item["object"])
            if result.value is not value:
                mismatches.append({"fact": item, "query": result.to_dict()})

    roles = {}
    for name, entity in kb["entities"].items():
        if entity["kind"] != "动物":
            continue
        for category in entity.get("categories", []):
            result = adapter.query(name, "属于", category)
            roles[f"{name}:{category}"] = result.status
            if result.value is not True:
                mismatches.append({"role": [name, category], "query": result.to_dict()})
    return {
        "passed": not mismatches,
        "positive_facts": len(kb["positive_facts"]),
        "negative_facts": len(kb["negative_facts"]),
        "rules": len(kb["rules"]),
        "role_status": roles,
        "network_stats": adapter.stats(),
        "mismatches": mismatches,
    }


def main():
    base = json.loads((ROOT / "data" / "mcs_kb.json").read_text(encoding="utf-8"))
    kb = build_kb(base)
    adapter = ConceptNetworkAdapter.from_kb(kb)
    report = validate(kb, adapter)
    if not report["passed"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit("扩展领域验证失败。")

    kb_path = ROOT / "data" / "mcs_kb_expanded.json"
    network_path = ROOT / "data" / "concept_network_expanded.json"
    report_path = ROOT / "data" / "expanded_domain_validation.json"
    kb_path.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    adapter.save(network_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"扩展知识库：{kb_path}")
    print(f"扩展概念网络：{network_path}")


if __name__ == "__main__":
    main()
