"""Embedding-Free 階層樹狀文件索引器（借鑑 PageIndex 目錄樹概念，零向量資料庫）。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class TableRow:
    """結構化 Markdown 表格的單一資料列。"""

    node_id: str
    doc_id: str
    doc_title: str
    section_path: str
    headers: List[str]
    cells: Dict[str, str]
    raw_text: str


@dataclass
class TreeNode:
    """文件樹狀索引中的章節節點（完整保留標題階層、段落與表格，不做破壞性固定切塊）。"""

    node_id: str
    doc_id: str
    doc_title: str
    heading: str
    level: int
    path: str
    parent_id: Optional[str]
    children_ids: List[str] = field(default_factory=list)
    content: str = ""
    sentences: List[str] = field(default_factory=list)
    table_rows: List[TableRow] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return f"{self.path}\n{self.content}".strip()


class TreeDocumentIndex:
    """將知識庫目錄下的 Markdown/純文字文件解析為階層樹狀索引。"""

    HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")

    def __init__(self) -> None:
        self.nodes: List[TreeNode] = []
        self.node_by_id: Dict[str, TreeNode] = {}
        self.docs: Dict[str, str] = {}  # doc_id -> doc_title
        self.doc_full_texts: Dict[str, str] = {}  # doc_id -> concatenated text
        self.all_table_rows: List[TableRow] = []

    def build_from_directory(self, directory: str | Path) -> "TreeDocumentIndex":
        kb_path = Path(directory)
        if not kb_path.exists():
            raise FileNotFoundError(f"找不到知識庫目錄：{kb_path}")

        files = sorted(
            p for p in kb_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        )
        if not files:
            raise ValueError(f"知識庫目錄中沒有任何 .md 或 .txt 檔案：{kb_path}")

        for fpath in files:
            text = fpath.read_text(encoding="utf-8")
            self._index_document(fpath.name, text)

        return self

    def _index_document(self, doc_id: str, text: str) -> None:
        lines = text.splitlines()
        doc_title = doc_id
        for line in lines:
            m = self.HEADING_RE.match(line)
            if m and len(m.group(1)) == 1:
                doc_title = m.group(2).strip()
                break

        self.docs[doc_id] = doc_title
        self.doc_full_texts[doc_id] = text

        # 使用堆疊維護樹狀標題階層
        stack: List[TreeNode] = []
        current_node: Optional[TreeNode] = None
        buffer_lines: List[str] = []
        section_counter = 0

        def flush_buffer() -> None:
            nonlocal buffer_lines
            if current_node is not None and buffer_lines:
                body = "\n".join(buffer_lines).strip()
                if body:
                    current_node.content = (
                        f"{current_node.content}\n{body}".strip()
                        if current_node.content
                        else body
                    )
                    self._parse_content_into_node(current_node, body)
            buffer_lines = []

        for line in lines:
            m = self.HEADING_RE.match(line)
            if m:
                flush_buffer()
                level = len(m.group(1))
                heading = m.group(2).strip()

                while stack and stack[-1].level >= level:
                    stack.pop()

                parent = stack[-1] if stack else None
                path_parts = [n.heading for n in stack] + [heading]
                section_counter += 1
                node_id = f"{doc_id}::sec_{section_counter}"
                node = TreeNode(
                    node_id=node_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    heading=heading,
                    level=level,
                    path=" > ".join(path_parts),
                    parent_id=parent.node_id if parent else None,
                )
                if parent is not None:
                    parent.children_ids.append(node_id)

                self.nodes.append(node)
                self.node_by_id[node_id] = node
                stack.append(node)
                current_node = node
            else:
                if current_node is None:
                    # 沒有任何標題的純文字檔
                    section_counter += 1
                    node_id = f"{doc_id}::sec_{section_counter}"
                    node = TreeNode(
                        node_id=node_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        heading=doc_title,
                        level=1,
                        path=doc_title,
                        parent_id=None,
                    )
                    self.nodes.append(node)
                    self.node_by_id[node_id] = node
                    stack.append(node)
                    current_node = node
                buffer_lines.append(line)

        flush_buffer()

    def _parse_content_into_node(self, node: TreeNode, body: str) -> None:
        """同時抽取結構化表格列與自然語言句子。"""
        lines = body.splitlines()
        i = 0
        plain_lines: List[str] = []

        while i < len(lines):
            line = lines[i]
            # 偵測 Markdown 表格
            if (
                "|" in line
                and i + 1 < len(lines)
                and self.TABLE_SEP_RE.match(lines[i + 1])
            ):
                headers = [c.strip() for c in line.strip().strip("|").split("|")]
                i += 2
                while i < len(lines) and "|" in lines[i] and lines[i].strip():
                    vals = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if len(vals) < len(headers):
                        vals += [""] * (len(headers) - len(vals))
                    cells = {headers[idx]: vals[idx] for idx in range(len(headers))}
                    raw_desc = "；".join(
                        f"{h}：{cells[h]}" for h in headers if cells[h]
                    )
                    row = TableRow(
                        node_id=node.node_id,
                        doc_id=node.doc_id,
                        doc_title=node.doc_title,
                        section_path=node.path,
                        headers=headers,
                        cells=cells,
                        raw_text=raw_desc,
                    )
                    node.table_rows.append(row)
                    self.all_table_rows.append(row)
                    i += 1
                continue
            plain_lines.append(line)
            i += 1

        plain_text = "\n".join(plain_lines).strip()
        if plain_text:
            # 依換行與中文句號/分號切分句子，保留列表項目完整性
            for raw_para in plain_text.splitlines():
                p = raw_para.strip()
                if not p:
                    continue
                if re.match(r"^(\d+\.|-|\*)\s+", p):
                    node.sentences.append(p)
                else:
                    parts = re.split(r"(?<=[。！？!?])\s*", p)
                    for s in parts:
                        s = s.strip()
                        if s:
                            node.sentences.append(s)

    def get_content_nodes(self) -> List[TreeNode]:
        """回傳具有實質內容（段落或表格）的節點。"""
        return [n for n in self.nodes if n.content.strip()]

    def summary_stats(self) -> Dict[str, int]:
        return {
            "documents": len(self.docs),
            "tree_nodes": len(self.nodes),
            "content_nodes": len(self.get_content_nodes()),
            "table_rows": len(self.all_table_rows),
        }
