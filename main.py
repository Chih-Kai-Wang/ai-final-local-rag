#!/usr/bin/env python3
"""本地端 Embedding-Free Hybrid Tree-RAG 問答系統 CLI 入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline import LocalRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本地端 Embedding-Free 樹狀索引混合檢索 QA 系統（無 API Key 可直接離線執行）"
    )
    parser.add_argument(
        "--kb",
        type=str,
        default=str(Path(__file__).resolve().parent / "knowledge_base"),
        help="知識庫資料夾路徑（預設為 ./knowledge_base）",
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="單次提問模式：直接輸入問題並印出回答後結束",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="強制使用離線確定性引擎（即使環境變數有 API Key 也不呼叫外部 API）",
    )
    parser.add_argument(
        "--show-meta",
        action="store_true",
        help="顯示檢索類型、信心分數、耗時與引用來源路徑",
    )
    return parser.parse_args()


def print_result(res, show_meta: bool = True) -> None:
    print(f"\n[回答] ({res.mode})")
    print(res.answer)
    if show_meta:
        print(
            f"\n[系統資訊] 題型={res.query_type} | 信心分數={res.confidence:.3f} | "
            f"耗時={res.latency_ms:.1f} ms | 拒答={res.abstained}"
        )
        if res.bridge_entities:
            print(f"[多步橋接實體] {', '.join(res.bridge_entities)}")
        if res.sources:
            print("[引用樹狀節點]")
            for s in res.sources:
                print(f"  - {s}")
        elif res.abstain_reason:
            print(f"[拒答原因] {res.abstain_reason}")


def main() -> int:
    args = parse_args()
    pipeline = LocalRAGPipeline(kb_dir=args.kb, force_offline=args.offline)
    st = pipeline.stats()

    if args.question:
        res = pipeline.answer(args.question)
        print_result(res, show_meta=args.show_meta)
        return 0

    print("=" * 68)
    print("  Local Embedding-Free Hybrid Tree-RAG 問答系統 (v3.2)")
    print("=" * 68)
    print(
        f"已載入知識庫：{st['documents']} 份文件 / {st['tree_nodes']} 個樹狀節點 / "
        f"{st['table_rows']} 筆表格資料列（索引耗時 {st['index_time_ms']} ms）"
    )
    print(f"目前運行模式：{st['mode']}（輸入 'exit' 或 'quit' 離開）")
    print("=" * 68)

    while True:
        try:
            q = input("\n請輸入問題 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已結束程式。")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("已結束程式。")
            break
        res = pipeline.answer(q)
        print_result(res, show_meta=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
