#!/usr/bin/env python3
"""30 題自動化評測腳本：實際執行系統並量測準確度，輸出 JSON 與 Markdown 報告。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from src.pipeline import LocalRAGPipeline


def evaluate_single(item: Dict[str, Any], res) -> tuple[bool, str]:
    """嚴格判定單題是否答對，並回傳判定說明。"""
    expected_abstain = bool(item.get("expected_abstain", False))
    if expected_abstain:
        if res.abstained:
            return True, "正確拒答（知識庫外問題）"
        return False, f"應拒答但系統給出回答（信心={res.confidence:.3f}）"

    if res.abstained:
        return False, f"誤判拒答：{res.abstain_reason}"

    ans_low = res.answer.lower()
    missing = [
        kw for kw in item.get("required_keywords", [])
        if kw.lower() not in ans_low
    ]
    if missing:
        return False, f"缺少關鍵答案資訊：{', '.join(missing)}"
    return True, "關鍵資訊完整命中"


def run_evaluation(kb_dir: Path, test_file: Path, force_offline: bool = False) -> Dict[str, Any]:
    pipeline = LocalRAGPipeline(kb_dir=kb_dir, force_offline=force_offline)
    questions: List[Dict[str, Any]] = json.loads(test_file.read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    cat_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    passed_total = 0
    total_latency = 0.0

    for item in questions:
        res = pipeline.answer(item["question"])
        ok, reason = evaluate_single(item, res)
        if ok:
            passed_total += 1
            cat_stats[item["category"]]["passed"] += 1
        cat_stats[item["category"]]["total"] += 1
        total_latency += res.latency_ms

        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "difficulty": item["difficulty"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_abstain": item["expected_abstain"],
                "required_keywords": item["required_keywords"],
                "system_answer": res.answer,
                "mode": res.mode,
                "query_type": res.query_type,
                "abstained": res.abstained,
                "confidence": res.confidence,
                "latency_ms": res.latency_ms,
                "sources": res.sources,
                "passed": ok,
                "judge_reason": reason,
            }
        )

    total = len(questions)
    accuracy = round((passed_total / total) * 100.0, 2) if total else 0.0
    avg_latency = round(total_latency / total, 2) if total else 0.0

    summary = {
        "evaluation_type": "self-test",
        "mode": pipeline.stats()["mode"],
        "kb_stats": pipeline.stats(),
        "total_questions": total,
        "passed": passed_total,
        "failed": total - passed_total,
        "accuracy_percent": accuracy,
        "avg_latency_ms": avg_latency,
        "category_breakdown": {
            cat: {
                "passed": st["passed"],
                "total": st["total"],
                "accuracy_percent": round(st["passed"] / st["total"] * 100.0, 2),
            }
            for cat, st in cat_stats.items()
        },
        "results": records,
    }
    return summary


def write_markdown_report(summary: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = [
        "# 30 題自動化評測報告（Self-Test 實測結果）",
        "",
        f"- **評測類型**：`{summary['evaluation_type']}`（自動化腳本 `run_eval.py` 實測）",
        f"- **運行模式**：`{summary['mode']}`",
        f"- **總體準確度**：**{summary['passed']}/{summary['total_questions']} ({summary['accuracy_percent']}%)**",
        f"- **平均每題延遲**：{summary['avg_latency_ms']} ms",
        "",
        "## 各題型準確度統計",
        "",
        "| 題型分類 | 通過題數 | 總題數 | 準確度 |",
        "| --- | --- | --- | --- |",
    ]
    for cat, st in summary["category_breakdown"].items():
        lines.append(
            f"| {cat} | {st['passed']} | {st['total']} | {st['accuracy_percent']}% |"
        )

    lines.extend(
        [
            "",
            "## 逐題測試明細（30 題）",
            "",
            "| 題號 | 題型 | 難度 | 判定 | 測試問題 | 預期答案 | 系統回答摘要 | 判定說明 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in summary["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        ans_clean = r["system_answer"].replace("\n", " ").replace("|", "\\|")
        if len(ans_clean) > 120:
            ans_clean = ans_clean[:117] + "..."
        exp_clean = r["expected_answer"].replace("|", "\\|")
        q_clean = r["question"].replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {r['category']} | {r['difficulty']} | **{status}** | "
            f"{q_clean} | {exp_clean} | {ans_clean} | {r['judge_reason']} |"
        )

    failed = [r for r in summary["results"] if not r["passed"]]
    if failed:
        lines.extend(["", "## 失敗題目清單", ""])
        for r in failed:
            lines.append(
                f"- **{r['id']} ({r['category']})**：{r['question']} -> {r['judge_reason']}"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="執行 30 題本地端 RAG 準確度評測")
    root = Path(__file__).resolve().parent
    parser.add_argument("--kb", type=str, default=str(root / "knowledge_base"))
    parser.add_argument(
        "--tests", type=str, default=str(root / "tests" / "test_questions_30.json")
    )
    parser.add_argument("--offline", action="store_true", help="強制離線模式評測")
    parser.add_argument(
        "--save-report",
        action="store_true",
        default=True,
        help="將評測結果寫入 tests/evaluation_results.json 與 tests/evaluation_report.md",
    )
    args = parser.parse_args()

    summary = run_evaluation(
        kb_dir=Path(args.kb),
        test_file=Path(args.tests),
        force_offline=args.offline,
    )

    print("=" * 72)
    print(f"  30 題 Self-Test 評測結果（模式：{summary['mode']}）")
    print("=" * 72)
    for r in summary["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{mark}] {r['id']} ({r['category']}, {r['difficulty']}, {r['latency_ms']}ms) "
            f"- {r['judge_reason']}"
        )
        if not r["passed"]:
            print(f"       問題：{r['question']}")
            print(f"       預期：{r['expected_answer']}")
            print(f"       系統：{r['system_answer'].replace(chr(10), ' ')}")

    print("-" * 72)
    for cat, st in summary["category_breakdown"].items():
        print(f"  {cat:<12}: {st['passed']}/{st['total']} ({st['accuracy_percent']}%)")
    print("-" * 72)
    print(
        f"  總準確度 (self-test): {summary['passed']}/{summary['total_questions']} "
        f"= {summary['accuracy_percent']}% | 平均延遲: {summary['avg_latency_ms']} ms"
    )
    print("=" * 72)

    if args.save_report:
        json_out = root / "tests" / "evaluation_results.json"
        md_out = root / "tests" / "evaluation_report.md"
        json_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_markdown_report(summary, md_out)
        print(f"已輸出評測報告：{json_out.name} 與 {md_out.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
