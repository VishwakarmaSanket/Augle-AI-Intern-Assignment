"""Grounded assistant orchestration; it has no mutation capability."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import llm_auditor
from .groq_client import GroqClient, GroqConfigurationError, GroqError
from .retrieval import EvidenceChunk, ProjectEvidenceIndex


@dataclass
class AssistantAnswer:
    content: str
    status: str
    error_code: str | None
    sources: list[dict[str, str]]
    activity: list[dict[str, Any]]


class AssistantService:
    def __init__(self, index: ProjectEvidenceIndex, client_factory) -> None:
        self.index, self.client_factory = index, client_factory

    @staticmethod
    def _context(chunks: list[EvidenceChunk]) -> str:
        return "\n\n".join(f"[Source: {chunk.source_path}; {chunk.section}]\n{chunk.text}" for chunk in chunks)

    def answer(self, question: str, model: str | None, key: str | None, history: list[dict[str, str]] | None = None) -> AssistantAnswer:
        self.index.sync()
        chunks = self.index.search(question)
        sources = [chunk.reference() for chunk in chunks]
        if not key:
            if not chunks:
                return AssistantAnswer("No relevant project evidence was found, and Groq is not configured to request an allowlisted audit tool.", "provider_unavailable", "provider_not_configured", [], [])
            evidence = "\n".join(f"- {source['path']} ({source['section']})" for source in sources)
            return AssistantAnswer(
                "Groq is not configured, so no model-generated answer was produced. Relevant project evidence is available:\n" + evidence,
                "provider_unavailable", "provider_not_configured", sources, [],
            )
        if not model:
            return AssistantAnswer("Select a currently available Groq model before sending a question.", "failed", "model_unavailable", sources, [])
        prompt = (
            "You are the Augle AI project assistant. Answer only from the supplied evidence. "
            "Separate VERIFIED FACTS, MISSING INFORMATION, and RECOMMENDATIONS. "
            "Never call pseudo-labels human-verified ground truth, never invent statistics, and never propose silent file changes. "
            "Cite source paths in brackets for every factual claim.\n\n"
            f"Evidence:\n{self._context(chunks) or 'No text chunk matched; use an allowlisted tool if appropriate.'}\n\nQuestion: {question}"
        )
        try:
            client = self.client_factory(key)
            prior = [
                {"role": item["role"], "content": item["content"]}
                for item in (history or [])[-6:]
                if item.get("role") in ("user", "assistant") and item.get("content")
            ]
            messages = [
                {"role": "system", "content": "Ground every answer in supplied evidence."},
                *prior,
                {"role": "user", "content": prompt},
            ]
            if hasattr(client, "complete_with_tools"):
                content, activity = client.complete_with_tools(
                    model, messages, llm_auditor.auditor_tool_definitions(),
                    lambda name, arguments: llm_auditor.execute_auditor_tool(name, self.index.root, arguments),
                )
            else:  # Compatibility seam for deterministic test doubles.
                content, activity = client.complete(model, messages), []
            tool_paths = {
                "small_box_audit": "annotations/fresh_instances_cleaned.json",
                "class_coverage_audit": "annotations/fresh_instances_cleaned.json",
                "training_metrics_summary": "runs/fresh/detector_metrics.json",
                "provenance_summary": "data/fresh_sources.json",
            }
            for item in activity:
                path = tool_paths.get(item.get("tool"))
                reference = {"id": f"tool:{item.get('tool')}", "path": path, "type": "deterministic_tool", "section": "tool output"} if path else None
                if reference and reference not in sources:
                    sources.append(reference)
            return AssistantAnswer(content, "complete", None, sources, activity)
        except GroqConfigurationError as exc:
            return AssistantAnswer(str(exc), "provider_unavailable", exc.code, sources, [])
        except GroqError as exc:
            return AssistantAnswer(str(exc), "failed", exc.code, sources, [])
