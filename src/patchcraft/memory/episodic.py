from __future__ import annotations

import hashlib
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
    def fingerprint(lesson: RepairLesson) -> str:
        norm = "|".join(
            [
                lesson.repo_name.strip().lower(),
                " ".join(lesson.task_summary.lower().split()),
                " ".join(lesson.fix_summary.lower().split()),
            ]
        )
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def append_deduplicated(self, lesson: RepairLesson) -> tuple[RepairLesson, bool]:
        """Append lesson only if no semantically identical fingerprint already exists."""
        fp = self.fingerprint(lesson)
        existing = self.load_all()
        for old in existing:
            if self.fingerprint(old) == fp:
                return old, False
        self.append(lesson)
        return lesson, True

    def rewrite_all(self, lessons: list[RepairLesson]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        with self._lock:
            payload = "".join(item.model_dump_json() + "\n" for item in lessons)
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(self.store_path)

    def prune(self, *, max_lessons: int = 200, drop_failed: bool = False) -> dict[str, int]:
        """Deduplicate, optionally drop failed attempts, and cap store to `max_lessons` newest entries."""
        all_items = self.load_all()
        before = len(all_items)
        deduped: list[RepairLesson] = []
        seen_fps: set[str] = set()
        # Keep newest occurrence when deduplicating
        for item in reversed(all_items):
            if drop_failed and not item.success:
                continue
            fp = self.fingerprint(item)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            deduped.append(item)
        deduped.reverse()
        cap = max(1, int(max_lessons))
        kept = deduped[-cap:]
        self.rewrite_all(kept)
        return {"before": before, "after": len(kept), "removed": max(0, before - len(kept))}

    def export_bundle(self, out_path: Path | str, *, repo_name: str = "") -> int:
        items = self.load_all()
        if repo_name:
            target = repo_name.strip().lower()
            items = [x for x in items if x.repo_name.strip().lower() == target]
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")
        return len(items)

    def import_bundle(self, in_path: Path | str) -> dict[str, int]:
        src = Path(in_path)
        if not src.is_file():
            raise FileNotFoundError(f"Memory bundle not found: {in_path}")
        existing_fps = {self.fingerprint(item) for item in self.load_all()}
        imported = 0
        skipped = 0
        for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                lesson = RepairLesson.model_validate_json(s)
            except Exception:
                skipped += 1
                continue
            fp = self.fingerprint(lesson)
            if fp in existing_fps:
                skipped += 1
                continue
            self.append(lesson)
            existing_fps.add(fp)
            imported += 1
        return {"imported": imported, "skipped": skipped}

    def stats(self) -> dict[str, object]:
        items = self.load_all()
        by_repo: Counter[str] = Counter()
        by_lang: Counter[str] = Counter()
        solved = 0
        for it in items:
            if it.success:
                solved += 1
            by_repo[it.repo_name or "general"] += 1
            by_lang[it.language or "unknown"] += 1
        return {
            "total": len(items),
            "solved": solved,
            "failed": len(items) - solved,
            "by_repo": dict(by_repo.most_common(10)),
            "by_language": dict(by_lang.most_common(10)),
        }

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
