"""Persistent, source-attributed project evidence indexing and retrieval."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import llm_auditor


CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 160
TOKEN_RE = re.compile(r"[a-z0-9_@.]+")


@dataclass(frozen=True)
class EvidenceChunk:
    id: str
    text: str
    source_path: str
    source_type: str
    section: str
    modified_at: str
    content_hash: str

    def reference(self) -> dict[str, str]:
        return {"id": self.id, "path": self.source_path, "type": self.source_type, "section": self.section}


class ProjectEvidenceIndex:
    """Indexes only safe evidence sources; derived metrics come from deterministic tools."""

    def __init__(self, root: Path, state_dir: Path, vector_enabled: bool = True) -> None:
        self.root, self.state_dir, self.vector_enabled = root, state_dir, vector_enabled
        self.manifest_path = state_dir / "manifest.json"
        self.chroma_dir = state_dir / "chroma"

    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"chunks": []}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, chunks: list[EvidenceChunk]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps({"chunks": [asdict(chunk) for chunk in chunks]}, indent=2), encoding="utf-8")

    def _documents(self) -> Iterable[tuple[str, str, str, str]]:
        candidates = [self.root / "README.md", self.root / "DECISIONS.md"]
        candidates.extend(sorted((self.root / "docs").glob("*.md")))
        for path in candidates:
            if path.is_file() and path.name != "AI_ASSISTANT_GAP_REPORT.md":
                yield str(path.relative_to(self.root)), "documentation", path.read_text(encoding="utf-8"), "document"
        # Do not embed binary data, images, checkpoints, raw image listings, or unverified proposals as ground truth.
        summary_paths = {
            "annotations/fresh_instances_cleaned.json": self.root / "annotations/fresh_instances_cleaned.json",
            "runs/fresh/detector_metrics.json": self.root / "runs/fresh/detector_metrics.json",
            "runs/fresh/evaluation.json": self.root / "runs/fresh/evaluation.json",
            "runs/fresh/splits.json": self.root / "runs/fresh/splits.json",
            "audit_output/fresh/cleaning_report.json": self.root / "audit_output/fresh/cleaning_report.json",
            "data/fresh_sources.json": self.root / "data/fresh_sources.json",
        }
        if summary_paths["annotations/fresh_instances_cleaned.json"].is_file():
            statistics = llm_auditor.dataset_statistics(llm_auditor.load_coco(summary_paths["annotations/fresh_instances_cleaned.json"]))
            yield "annotations/fresh_instances_cleaned.json", "dataset_summary", json.dumps(statistics), "deterministic summary"
        if summary_paths["data/fresh_sources.json"].is_file():
            provenance = llm_auditor.tool_provenance_summary(summary_paths["data/fresh_sources.json"], cleaning_report_path=None)
            yield "data/fresh_sources.json", "provenance_summary", json.dumps(provenance), "deterministic summary"
        if summary_paths["runs/fresh/detector_metrics.json"].is_file():
            training = llm_auditor.tool_training_summary(summary_paths["runs/fresh/detector_metrics.json"], eval_path=None)
            yield "runs/fresh/detector_metrics.json", "training_summary", json.dumps(training), "deterministic summary"
        for relative, path in summary_paths.items():
            if path.is_file() and relative != "annotations/fresh_instances_cleaned.json":
                yield relative, "project_artifact", path.read_text(encoding="utf-8"), "artifact"

    @staticmethod
    def _chunks(path: str, source_type: str, content: str, section: str, modified_at: str) -> list[EvidenceChunk]:
        normalized = content.replace("\r\n", "\n").strip()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        result: list[EvidenceChunk] = []
        for number, start in enumerate(range(0, max(len(normalized), 1), CHUNK_SIZE - CHUNK_OVERLAP)):
            text = normalized[start:start + CHUNK_SIZE]
            if not text:
                continue
            chunk_id = hashlib.sha256(f"{path}:{digest}:{number}".encode("utf-8")).hexdigest()[:24]
            result.append(EvidenceChunk(chunk_id, text, path, source_type, section, modified_at, digest))
            if start + CHUNK_SIZE >= len(normalized):
                break
        return result

    def sync(self) -> int:
        chunks: list[EvidenceChunk] = []
        for path, source_type, content, section in self._documents():
            source_path = self.root / path
            modified_at = datetime.fromtimestamp(source_path.stat().st_mtime, tz=timezone.utc).isoformat() if source_path.exists() else datetime.now(timezone.utc).isoformat()
            chunks.extend(self._chunks(path, source_type, content, section, modified_at))
        previous = {chunk.id: chunk for chunk in self._load_chunks()}
        current = {chunk.id: chunk for chunk in chunks}
        self._sync_chroma(previous, current)
        self._write_manifest(chunks)
        return len(chunks)

    def _load_chunks(self) -> list[EvidenceChunk]:
        return [EvidenceChunk(**chunk) for chunk in self._read_manifest().get("chunks", [])]

    _embedder: Any = None

    def _get_embedder(self):
        if ProjectEvidenceIndex._embedder is None:
            from sentence_transformers import SentenceTransformer

            ProjectEvidenceIndex._embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return ProjectEvidenceIndex._embedder

    def _sync_chroma(self, previous: dict[str, EvidenceChunk], current: dict[str, EvidenceChunk]) -> None:
        if not self.vector_enabled:
            return
        try:
            import chromadb
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            collection = chromadb.PersistentClient(path=str(self.chroma_dir), settings=llm_auditor.build_chroma_settings()).get_or_create_collection("project_evidence")
            stale = sorted(set(previous) - set(current))
            if stale:
                collection.delete(ids=stale)
            additions = [chunk for key, chunk in current.items() if key not in previous]
            if additions:
                vectors = self._get_embedder().encode([chunk.text for chunk in additions]).tolist()
                collection.add(ids=[chunk.id for chunk in additions], documents=[chunk.text for chunk in additions], embeddings=vectors, metadatas=[chunk.reference() | {"content_hash": chunk.content_hash, "modified_at": chunk.modified_at} for chunk in additions])
        except Exception:
            # The persistent manifest remains a real lexical retrieval fallback; it never returns arbitrary first documents.
            return

    def search(self, query: str, limit: int = 5) -> list[EvidenceChunk]:
        chunks = self._load_chunks()
        by_id = {chunk.id: chunk for chunk in chunks}
        if self.vector_enabled:
            try:
                import chromadb

                collection = chromadb.PersistentClient(
                    path=str(self.chroma_dir), settings=llm_auditor.build_chroma_settings()
                ).get_or_create_collection("project_evidence")
                if collection.count():
                    vector = self._get_embedder().encode([query]).tolist()[0]
                    result = collection.query(query_embeddings=[vector], n_results=min(limit, collection.count()))
                    vector_chunks = [by_id[chunk_id] for chunk_id in result["ids"][0] if chunk_id in by_id]
                    if vector_chunks:
                        return vector_chunks
            except Exception:
                # Offline lexical ranking is deliberate and query-sensitive, unlike the legacy first-document fallback.
                pass
        query_tokens = set(TOKEN_RE.findall(query.lower()))
        scored = []
        for chunk in chunks:
            terms = set(TOKEN_RE.findall(chunk.text.lower()))
            score = len(query_tokens & terms) / max(len(query_tokens), 1)
            if score:
                scored.append((score, chunk))
        return [chunk for _, chunk in sorted(scored, key=lambda item: (-item[0], item[1].source_path))[:limit]]
