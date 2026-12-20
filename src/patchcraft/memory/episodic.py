from __future__ import annotations

import math
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOK_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    spaced = _CAMEL_RE.sub(r"\1 \2", text).replace("-", " ").replace("/", " ").replace(".", " ").lower()
    return [tok for tok in _TOK_RE.findall(spaced) if len(tok) >= 2]


class RepairLesson(BaseModel):
    """Distilled cross-task engineering experience stored in PatchCraft's episodic memory."""

    lesson_id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:10]}")
    repo_name: str = ""
    language: str = ""
    task_summary: str
    error_signatures: list[str] = Field(default_factory=list)
    fix_summary: str = ""
    verify_commands: list[str] = Field(default_factory=list)
    success: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EpisodicMemoryStore:
    """Zero-dependency persistent JSONL episodic memory with BM25 retrieval for cross-task recall."""

    def __init__(self, store_path: Path | str) -> None:
        self.store_path = Path(store_path)
        self._lock = threading.Lock()

    def load_all(self) -> list[RepairLesson]:
        if not self.store_path.is_file():
            return []
        lessons: list[RepairLesson] = []
        with self._lock:
            for line in self.store_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    lessons.append(RepairLesson.model_validate_json(stripped))
                except Exception:
                    continue
        return lessons

    def append(self, lesson: RepairLesson) -> RepairLesson:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.store_path.open("a", encoding="utf-8") as fh:
            fh.write(lesson.model_dump_json() + "\n")
        return lesson

    def retrieve(
        self,
        query_text: str,
        *,
        repo_name: str = "",
        top_k: int = 3,
    ) -> list[RepairLesson]:
        lessons = self.load_all()
        if not lessons or top_k <= 0:
            return []
        q_tokens = _tokenize(query_text)
        if not q_tokens:
            return lessons[-top_k:]

        docs: list[list[str]] = []
        for item in lessons:
            doc_str = " ".join(
                [
                    item.repo_name,
                    item.language,
                    item.task_summary,
                    " ".join(item.error_signatures),
                    item.fix_summary,
                    " ".join(item.verify_commands),
                ]
            )
            docs.append(_tokenize(doc_str))

        n_docs = len(docs)
        avg_dl = sum(len(d) for d in docs) / max(1, n_docs)
        df: Counter[str] = Counter()
        for doc in docs:
            for tok in set(doc):
                df[tok] += 1

        k1, b = 1.5, 0.75
        scored: list[tuple[float, RepairLesson]] = []
        for lesson, doc in zip(lessons, docs, strict=True):
            tf = Counter(doc)
            dl = len(doc) or 1
            score = 0.0
            for q in q_tokens:
                freq = tf.get(q, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))
            if repo_name and lesson.repo_name and lesson.repo_name.lower() == repo_name.lower():
                score = (score + 0.5) * 1.35
            if lesson.success and score > 0:
                score *= 1.1
            if score > 0:
                scored.append((score, lesson))

        scored.sort(key=lambda pair: (-pair[0], pair[1].created_at), reverse=False)
        return [item for _, item in scored[:top_k]]

    @staticmethod
    def render_memory_block(lessons: list[RepairLesson]) -> str:
        if not lessons:
            return ""
        lines = ["<episodic_memory>"]
        lines.append("Relevant lessons recalled from previous verified runs:")
        for idx, item in enumerate(lessons, start=1):
            outcome = "SOLVED" if item.success else "FAILED_ATTEMPT"
            lines.append(f"{idx}. [{outcome}] ({item.repo_name or 'general'}) {item.task_summary[:140]}")
            if item.fix_summary:
                lines.append(f"   Fix pattern: {item.fix_summary[:220]}")
            if item.verify_commands:
                lines.append(f"   Verify cmd: {', '.join(item.verify_commands[:2])}")
        lines.append("</episodic_memory>")
        return "\n".join(lines)
