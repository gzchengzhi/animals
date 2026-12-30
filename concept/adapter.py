"""Compile the curated MCS knowledge base and run it in read-only shadow mode."""

from concept.core import ConceptNetwork, HornRule, Triple


class ConceptNetworkAdapter:
    """Stable boundary between the concept network and the existing answer engine."""

    def __init__(self, network=None):
        self.network = network or ConceptNetwork()

    @classmethod
    def from_kb(cls, kb):
        adapter = cls()
        for name, record in kb["entities"].items():
            adapter.network.register_concept(
                name,
                kind=record.get("kind", "entity"),
                aliases=record.get("aliases", []),
                categories=record.get("categories", []),
            )
        for name, record in kb["relations"].items():
            adapter.network.register_relation(name, record.get("description", ""))

        seen = {}
        for value, collection_name in ((True, "positive_facts"),
                                       (False, "negative_facts")):
            for index, fact in enumerate(kb[collection_name], 1):
                triple = Triple(fact["subject"], fact["relation"], fact["object"])
                if triple in seen:
                    previous = seen[triple]
                    raise ValueError(
                        f"知识库重复或冲突：{triple.to_dict()}，"
                        f"已有值={previous}，新值={value}")
                seen[triple] = value
                source_id = f"mcs_kb:{collection_name}:{index:03d}"
                adapter.network.learn_fact(
                    triple, value, source_id, weight=fact.get("weight", 1.0))
        for rule_data in kb.get("rules", []):
            adapter.network.learn_rule(HornRule.from_dict(rule_data))
        return adapter

    @classmethod
    def load(cls, path):
        return cls(ConceptNetwork.load(path))

    def save(self, path):
        self.network.save(path)

    def learn_fact(self, subject, relation, obj, polarity, source_id):
        return self.network.learn_fact(
            Triple(subject, relation, obj), polarity, source_id)

    def learn_rule(self, rule):
        return self.network.learn_rule(rule)

    def query(self, subject, relation, obj):
        return self.network.query(Triple(subject, relation, obj))

    def find_evidence(self, subject=None, relation=None, object=None, value=None):
        return self.network.find_evidence(subject, relation, object, value)

    def associate(self, entity, top_k=4):
        return self.network.associate(entity, top_k=top_k)

    def association_weight(self, subject, relation, obj, value=True):
        return self.network.association_weight(
            Triple(subject, relation, obj), value=value)

    def related_association_weight(self, subject, relation, obj):
        return self.network.related_association_weight(
            Triple(subject, relation, obj))

    def stats(self):
        return self.network.stats()


def validate_against_kb(adapter, kb):
    """Compare all 400 entity/relation combinations with the stable answer engine."""
    from answer_engine import answer_question
    from data.knowledge import surface_name

    names = list(kb["entities"])
    relations = list(kb["relations"])
    counts = {"positive": 0, "negative": 0, "unknown": 0, "conflict": 0}
    mismatches = []

    for subject in names:
        for relation in relations:
            for obj in names:
                result = adapter.query(subject, relation, obj)
                if result.value is True:
                    expected_answer_status = "true"
                    counts["positive"] += 1
                elif result.value is False:
                    expected_answer_status = "false"
                    counts["negative"] += 1
                elif result.status == "conflict":
                    expected_answer_status = "conflict"
                    counts["conflict"] += 1
                else:
                    expected_answer_status = "unknown"
                    counts["unknown"] += 1

                question = (
                    f"{surface_name(kb, subject)}{relation}"
                    f"{surface_name(kb, obj)}吗？"
                )
                old_result = answer_question(kb, question)
                if old_result["status"] != expected_answer_status:
                    mismatches.append({
                        "subject": subject,
                        "relation": relation,
                        "object": obj,
                        "concept_status": result.status,
                        "concept_value": result.value,
                        "answer_engine_status": old_result["status"],
                        "question": question,
                    })

    return {
        "passed": not mismatches and counts["conflict"] == 0,
        "mode": "read_only_shadow",
        "total_cases": len(names) * len(relations) * len(names),
        "matched_cases": len(names) * len(relations) * len(names) - len(mismatches),
        "counts": counts,
        "network_stats": adapter.stats(),
        "mismatches": mismatches,
    }
