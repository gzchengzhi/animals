"""Compile mcs_kb.json and validate the concept network without PyTorch."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concept.adapter import ConceptNetworkAdapter, validate_against_kb


def main():
    parser = argparse.ArgumentParser(description="构建并验证稀疏 MCS 概念网络")
    parser.add_argument("--kb", default=str(ROOT / "data" / "mcs_kb.json"))
    parser.add_argument("--output", default=str(ROOT / "data" / "concept_network.json"))
    parser.add_argument("--report", default=str(ROOT / "data" / "concept_network_validation.json"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    kb = json.loads(Path(args.kb).read_text(encoding="utf-8"))
    adapter = ConceptNetworkAdapter.from_kb(kb)
    report = validate_against_kb(adapter, kb)

    print("概念网络统计：", json.dumps(report["network_stats"], ensure_ascii=False))
    print(
        f"只读影子验证：{report['matched_cases']}/{report['total_cases']} 一致；"
        f"正事实={report['counts']['positive']}，"
        f"显式否定={report['counts']['negative']}，"
        f"未知={report['counts']['unknown']}，"
        f"冲突={report['counts']['conflict']}"
    )

    if not report["passed"]:
        print(json.dumps(report["mismatches"], ensure_ascii=False, indent=2))
        raise SystemExit("概念网络与现有定答结果不一致，未写出网络文件。")
    if args.validate_only:
        print("验证通过；按 --validate-only 要求未写文件。")
        return

    adapter.save(args.output)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"网络已保存：{args.output}")
    print(f"验证报告已保存：{args.report}")


if __name__ == "__main__":
    main()
