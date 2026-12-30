"""A small, dependency-free concept network with explicit evidence semantics.

The network is logically open to arbitrary associations but physically sparse:
only learned facts, rules, and non-zero associations are stored. Activation is
for retrieval only; factual status comes from direct or inferred evidence.
"""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path


VARIABLE_PREFIX = "?"
DIRECT = "direct"
INFERRED = "inferred"
UNKNOWN = "unknown"
CONFLICT = "conflict"


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str

    def to_dict(self):
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["subject"], data["relation"], data["object"])


@dataclass(frozen=True)
class TriplePattern:
    """A triple pattern; terms beginning with '?' are variables."""

    subject: str
    relation: str
    object: str

    def variables(self):
        return {
            term for term in (self.subject, self.relation, self.object)
            if term.startswith(VARIABLE_PREFIX)
        }

    @staticmethod
    def _bind(term, value, substitution):
        if term.startswith(VARIABLE_PREFIX):
            if term in substitution and substitution[term] != value:
                return None
            return {**substitution, term: value}
        return substitution if term == value else None

    def match(self, triple, substitution=None):
        substitution = dict(substitution or {})
        for term, value in zip(
            (self.subject, self.relation, self.object),
            (triple.subject, triple.relation, triple.object),
        ):
            substitution = self._bind(term, value, substitution)
            if substitution is None:
                return None
        return substitution

    def substitute(self, substitution):
        return Triple(
            substitution.get(self.subject, self.subject),
            substitution.get(self.relation, self.relation),
            substitution.get(self.object, self.object),
        )

    def to_dict(self):
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["subject"], data["relation"], data["object"])


@dataclass(frozen=True)
class HornRule:
    """A safe positive Horn rule. Negative facts are never implicit premises."""

    rule_id: str
    head: TriplePattern
    body: tuple

    def __post_init__(self):
        if not self.body:
            raise ValueError("规则至少需要一个前提；事实请使用 learn_fact。")
        body_variables = set().union(*(p.variables() for p in self.body))
        unbound = self.head.variables() - body_variables
        if unbound:
            raise ValueError(f"规则头部含未绑定变量：{sorted(unbound)}")

    def to_dict(self):
        return {
            "rule_id": self.rule_id,
            "head": self.head.to_dict(),
            "body": [p.to_dict() for p in self.body],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["rule_id"],
            TriplePattern.from_dict(data["head"]),
            tuple(TriplePattern.from_dict(p) for p in data["body"]),
        )


@dataclass(frozen=True)
class Evidence:
    triple: Triple
    value: bool
    kind: str
    source_id: str
    rule_id: str = None
    premises: tuple = ()
    rule_path: tuple = ()
    source_ids: tuple = ()
    depth: int = 0

    def to_dict(self):
        return {
            "triple": self.triple.to_dict(),
            "value": self.value,
            "kind": self.kind,
            "source_id": self.source_id,
            "rule_id": self.rule_id,
            "premises": [p.to_dict() for p in self.premises],
            "rule_path": list(self.rule_path),
            "source_ids": list(self.source_ids),
            "depth": self.depth,
        }


@dataclass(frozen=True)
class QueryResult:
    status: str
    value: bool
    evidence: tuple = ()

    @property
    def triple(self):
        return self.evidence[0].triple if self.evidence else None

    def to_dict(self):
        return {
            "status": self.status,
            "value": self.value,
            "evidence": [e.to_dict() for e in self.evidence],
        }


@dataclass(frozen=True)
class AssociationHit:
    triple: Triple
    value: bool
    score: float
    association_weight: float

    def to_dict(self):
        return {
            **self.triple.to_dict(),
            "value": self.value,
            "score": round(self.score, 6),
            "association_weight": round(self.association_weight, 6),
        }


@dataclass(frozen=True)
class ConceptNeuron:
    neuron_id: str
    rule_id: str
    kind: str
    mediators: tuple = ()
    weight: float = 1.0


class ConceptNetwork:
    """Sparse evidence graph, safe rule inference, and spreading activation."""

    def __init__(self):
        self.concepts = {}
        self.relations = {}
        self._evidence = defaultdict(list)
        self._rules = {}
        self._neurons = {}
        self._associations = {}

    def register_concept(self, name, kind="entity", aliases=(), categories=()):
        record = self.concepts.setdefault(name, {"kind": kind})
        if aliases:
            record["aliases"] = list(dict.fromkeys(
                record.get("aliases", []) + list(aliases)))
        if categories:
            record["categories"] = list(dict.fromkeys(
                record.get("categories", []) + list(categories)))

    def register_relation(self, name, description=""):
        self.register_concept(name, kind="relation")
        if description:
            self.relations[name] = {"description": description}
        else:
            self.relations.setdefault(name, {})

    def learn_fact(self, triple, value, source_id, weight=1.0):
        """One-shot learning with a non-truth association weight in (0, 2]."""
        if not source_id:
            raise ValueError("直接证据必须提供 source_id。")
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or not 0 < weight <= 2):
            raise ValueError("关联权重必须是 (0, 2] 内的有限数值；它不表示事实概率。")
        value = bool(value)
        if any(e.value == value and e.source_id == source_id
               for e in self._evidence[triple]):
            return False
        evidence = Evidence(
            triple=triple,
            value=value,
            kind=DIRECT,
            source_id=source_id,
            source_ids=(source_id,),
        )
        self._evidence[triple].append(evidence)
        self.register_concept(triple.subject)
        self.register_concept(triple.object)
        self.register_relation(triple.relation)
        self._associations.setdefault((triple, value), float(weight))
        return True

    def learn_rule(self, rule):
        old = self._rules.get(rule.rule_id)
        if old is not None:
            if old.to_dict() != rule.to_dict():
                raise ValueError(f"规则 ID 已存在但内容不同：{rule.rule_id}")
            return next(n.neuron_id for n in self._neurons.values()
                        if n.rule_id == rule.rule_id)

        self._rules[rule.rule_id] = rule
        size = len(rule.body)
        kind = "single" if size == 1 else "triangle" if size == 2 else "polygon"
        mediators = ()
        if size == 2:
            mediators = tuple(sorted(rule.body[0].variables()
                                     & rule.body[1].variables()))
        neuron_id = f"NEURON::{kind.upper()}::{rule.rule_id}"
        self._neurons[neuron_id] = ConceptNeuron(
            neuron_id=neuron_id,
            rule_id=rule.rule_id,
            kind=kind,
            mediators=mediators,
            weight=1.0 if size <= 2 else 0.5 ** (size - 2),
        )
        return neuron_id

    def direct_evidence(self, triple):
        return tuple(self._evidence.get(triple, ()))

    def find_evidence(self, subject=None, relation=None, object=None, value=None):
        """Find direct evidence without using activation or inferred conclusions."""
        found = []
        for triple, records in self._evidence.items():
            if subject is not None and triple.subject != subject:
                continue
            if relation is not None and triple.relation != relation:
                continue
            if object is not None and triple.object != object:
                continue
            for evidence in records:
                if value is None or evidence.value == bool(value):
                    found.append(evidence)
        return tuple(found)

    @staticmethod
    def _join_body(rule, known):
        def visit(index, substitution, premises):
            if index == len(rule.body):
                yield substitution, tuple(premises)
                return
            pattern = rule.body[index]
            # The outer forward-chaining loop may add conclusions while this
            # generator is active, so iterate over a stable snapshot.
            for triple in tuple(known):
                matched = pattern.match(triple, substitution)
                if matched is not None:
                    yield from visit(index + 1, matched, premises + [triple])
        yield from visit(0, {}, [])

    def _infer_goal(self, goal, max_rounds=8):
        known = {}
        for triple, records in self._evidence.items():
            positive = next((e for e in records if e.value), None)
            if positive is not None:
                known[triple] = positive

        for _ in range(max_rounds):
            added = False
            for rule in self._rules.values():
                for substitution, premises in self._join_body(rule, known):
                    conclusion = rule.head.substitute(substitution)
                    if conclusion in known:
                        continue
                    premise_evidence = [known[p] for p in premises]
                    source_ids = tuple(sorted({
                        source for e in premise_evidence for source in e.source_ids
                    }))
                    rule_path = tuple(
                        rid for e in premise_evidence for rid in e.rule_path
                    ) + (rule.rule_id,)
                    depth = 1 + max((e.depth for e in premise_evidence), default=0)
                    known[conclusion] = Evidence(
                        triple=conclusion,
                        value=True,
                        kind=INFERRED,
                        source_id=f"inferred:{rule.rule_id}",
                        rule_id=rule.rule_id,
                        premises=premises,
                        rule_path=rule_path,
                        source_ids=source_ids,
                        depth=depth,
                    )
                    added = True
            if not added:
                break
        result = known.get(goal)
        return result if result is not None and result.kind == INFERRED else None

    def query(self, triple):
        direct = list(self.direct_evidence(triple))
        inferred = self._infer_goal(triple) if self._rules else None
        records = direct + ([inferred] if inferred else [])
        positive = [e for e in records if e.value]
        negative = [e for e in records if not e.value]
        if positive and negative:
            return QueryResult(CONFLICT, None, tuple(records))
        if any(e.kind == DIRECT for e in positive):
            return QueryResult(DIRECT, True, tuple(records))
        if any(e.kind == DIRECT for e in negative):
            return QueryResult(DIRECT, False, tuple(records))
        if positive:
            return QueryResult(INFERRED, True, tuple(records))
        if negative:
            return QueryResult(INFERRED, False, tuple(records))
        return QueryResult(UNKNOWN, None, ())

    def association_weight(self, triple, value=True):
        return self._associations.get((triple, bool(value)), 0.0)

    def related_association_weight(self, triple):
        """Return contextual salience, never evidence for an unknown triple.

        Only existing edges are inspected: the same subject/relation, the same
        object/relation, or another relation between the same two participants.
        The maximum is a transparent retrieval cue, not a probability estimate.
        """
        weights = []
        for (candidate, _value), weight in self._associations.items():
            same_subject_path = (
                candidate.relation == triple.relation
                and candidate.subject == triple.subject)
            same_object_path = (
                candidate.relation == triple.relation
                and candidate.object == triple.object)
            same_participants = (
                candidate.subject == triple.subject
                and candidate.object == triple.object)
            if same_subject_path or same_object_path or same_participants:
                weights.append(weight)
        return max(weights, default=0.0)

    def strengthen(self, triple, value=True, alpha=0.1):
        key = (triple, bool(value))
        if key not in self._associations:
            raise KeyError("不能增强不存在的关联。")
        self._associations[key] = min(2.0, self._associations[key] + alpha)

    def weaken(self, triple, value=True, beta=0.05):
        key = (triple, bool(value))
        if key not in self._associations:
            raise KeyError("不能减弱不存在的关联。")
        self._associations[key] = max(0.01, self._associations[key] - beta)

    def apply_time_decay(self, elapsed_seconds, half_life_seconds):
        """Apply explicit exponential decay; elapsed time is caller-supplied."""
        if elapsed_seconds < 0 or half_life_seconds <= 0:
            raise ValueError("衰减时间必须非负，半衰期必须为正。")
        factor = 0.5 ** (elapsed_seconds / half_life_seconds)
        for key in list(self._associations):
            self._associations[key] *= factor
        return factor

    def associate(self, seeds, steps=2, decay=0.5, threshold=0.15, top_k=4):
        """Rank associations without changing or deciding factual truth."""
        if isinstance(seeds, str):
            seeds = [seeds]
        activation = {seed: 1.0 for seed in seeds}
        for _ in range(steps):
            incoming = defaultdict(float)
            for (triple, _value), weight in self._associations.items():
                s_act = activation.get(triple.subject, 0.0)
                o_act = activation.get(triple.object, 0.0)
                if s_act >= threshold:
                    incoming[triple.object] += s_act * weight * decay
                if o_act >= threshold:
                    incoming[triple.subject] += o_act * weight * decay
            for name, value in incoming.items():
                activation[name] = max(activation.get(name, 0.0), value)
            peak = max(activation.values(), default=1.0)
            if peak > 1.0:
                activation = {k: v / peak for k, v in activation.items()}

        hits = []
        for (triple, value), weight in self._associations.items():
            relevance = max(activation.get(triple.subject, 0.0),
                            activation.get(triple.object, 0.0))
            score = relevance * weight
            if score >= threshold:
                hits.append(AssociationHit(triple, value, score, weight))
        hits.sort(key=lambda h: (-h.score, h.triple.subject,
                                 h.triple.relation, h.triple.object, h.value))
        return hits[:top_k] if top_k is not None else hits

    def stats(self):
        return {
            "concepts": len(self.concepts),
            "unique_triples": len(self._evidence),
            "direct_evidence": sum(map(len, self._evidence.values())),
            "associations": len(self._associations),
            "rules": len(self._rules),
            "neurons": len(self._neurons),
        }

    def to_dict(self):
        return {
            "schema_version": "1.0",
            "concepts": self.concepts,
            "relations": self.relations,
            "direct_evidence": [
                e.to_dict() for records in self._evidence.values() for e in records
            ],
            "rules": [r.to_dict() for r in self._rules.values()],
            "associations": [
                {
                    "triple": triple.to_dict(),
                    "value": value,
                    "weight": weight,
                }
                for (triple, value), weight in self._associations.items()
            ],
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                        encoding="utf-8")

    @classmethod
    def from_dict(cls, data):
        network = cls()
        for name, record in data.get("concepts", {}).items():
            network.register_concept(
                name,
                record.get("kind", "entity"),
                record.get("aliases", []),
                record.get("categories", []),
            )
        for name, record in data.get("relations", {}).items():
            network.register_relation(name, record.get("description", ""))
        for rule_data in data.get("rules", []):
            network.learn_rule(HornRule.from_dict(rule_data))
        for item in data.get("direct_evidence", []):
            if item.get("kind") != DIRECT:
                raise ValueError("持久化文件只能包含直接证据，推导结果应重新计算。")
            network.learn_fact(
                Triple.from_dict(item["triple"]), item["value"], item["source_id"])
        for item in data.get("associations", []):
            key = (Triple.from_dict(item["triple"]), bool(item["value"]))
            if key in network._associations:
                network._associations[key] = float(item["weight"])
        return network

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
