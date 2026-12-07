"""Offline dataset-audit evidence tools used by the project assistant.

Exact facts come from deterministic Python functions. Groq synthesis is owned
by the backend application; this CLI never sends project evidence to an LLM.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_NoOpTelemetry: Any = None


def build_chroma_settings() -> Any:
    """Create Chroma Settings with telemetry cleanly disabled (no PostHog calls)."""
    from chromadb.config import Settings
    from chromadb.telemetry.product import ProductTelemetryClient

    def _capture(self: Any, event: Any) -> None:
        return None

    _capture.__override__ = True  # Satisfies Chroma's EnforceOverrides metaclass.
    noop_cls = type("_NoOpTelemetry", (ProductTelemetryClient,), {"capture": _capture})

    mod = sys.modules.get("llm_auditor")
    if mod is None:
        import llm_auditor as mod
    mod._NoOpTelemetry = noop_cls
    return Settings(
        anonymized_telemetry=False,
        chroma_product_telemetry_impl="llm_auditor._NoOpTelemetry",
        chroma_telemetry_impl="llm_auditor._NoOpTelemetry",
    )


def load_coco(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def dataset_statistics(coco: dict[str, Any]) -> dict[str, Any]:
    """Compute image, category, area, and small-box statistics from COCO JSON."""
    counts = {c["id"]: 0 for c in coco.get("categories", [])}
    names = {c["id"]: c["name"] for c in coco.get("categories", [])}
    areas: list[float] = []
    per_image = {im["id"]: 0 for im in coco.get("images", [])}
    by_id = {im["id"]: im for im in coco.get("images", [])}
    suspicious = []

    for ann in coco.get("annotations", []):
        counts[ann["category_id"]] = counts.get(ann["category_id"], 0) + 1
        per_image[ann["image_id"]] = per_image.get(ann["image_id"], 0) + 1
        _, _, w, h = ann["bbox"]
        area = float(w) * float(h)
        areas.append(area)
        im = by_id.get(ann["image_id"])
        ratio = area / max(float(im["width"]) * float(im["height"]), 1.0) if im else 0.0
        if ratio < 0.002:
            suspicious.append({
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "area": round(area, 2),
                "image_area_ratio": round(ratio, 6),
            })

    total_images = len(coco.get("images", []))
    empty = sum(v == 0 for v in per_image.values())
    return {
        "image_count": total_images,
        "annotation_count": len(coco.get("annotations", [])),
        "annotation_stage": coco.get("info", {}).get("annotation_stage", "unspecified"),
        "class_counts": {names.get(k, str(k)): v for k, v in counts.items()},
        "images_without_boxes": empty,
        "mean_boxes_per_image": round(len(coco.get("annotations", [])) / max(total_images, 1), 3),
        "mean_box_area": round(sum(areas) / max(len(areas), 1), 2),
        "suspicious_small_boxes": suspicious,
    }


def tool_small_boxes(coco_path: str | Path, ratio_threshold: float = 0.002) -> dict[str, Any]:
    """Tool Scenario 1: Identify unusually small bounding boxes relative to image area."""
    coco = load_coco(coco_path)
    flagged = []
    by_id = {im["id"]: im for im in coco.get("images", [])}
    for ann in coco.get("annotations", []):
        im = by_id[ann["image_id"]]
        _, _, w, h = ann["bbox"]
        ratio = (float(w) * float(h)) / max(float(im["width"]) * float(im["height"]), 1.0)
        if ratio < ratio_threshold:
            flagged.append({
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "ratio": round(ratio, 6),
            })
    return {
        "threshold": ratio_threshold,
        "flagged_count": len(flagged),
        "examples": flagged[:20],
    }


def tool_class_imbalance(coco_path: str | Path) -> dict[str, Any]:
    """Tool Scenario 2: Analyze class distribution, image coverage, and empty-image rate."""
    coco = load_coco(coco_path)
    stats = dataset_statistics(coco)
    counts = stats["class_counts"]
    nonzero = [v for v in counts.values() if v > 0]
    total_images = max(stats["image_count"], 1)
    return {
        "class_counts": counts,
        "imbalance_ratio": round(max(nonzero) / min(nonzero), 3) if nonzero else None,
        "images_without_boxes": stats["images_without_boxes"],
        "empty_image_rate": round(stats["images_without_boxes"] / total_images, 4),
        "mean_boxes_per_image": stats["mean_boxes_per_image"],
        "note": (
            "Single-class datasets cannot establish inter-class balance; "
            "evaluate image-level box density and background-only rate instead."
        ),
    }


def tool_provenance_summary(
    sources_path: str | Path = "data/fresh_sources.json",
    cleaning_report_path: str | Path | None = "audit_output/fresh/cleaning_report.json",
) -> dict[str, Any]:
    """Tool Scenario 3: Inspect license eligibility, source groups, and cleaning report."""
    sp = Path(sources_path)
    if not sp.is_file():
        return {"error": f"Provenance file not found: {sp}"}
    records = json.loads(sp.read_text(encoding="utf-8"))
    licenses = Counter(str(r.get("license_name", "Unknown")) for r in records)
    groups = {str(r.get("source_group_id", "")) for r in records if r.get("source_group_id")}
    fallback_counts = Counter(str(r.get("fallback_status", "unknown")) for r in records)

    summary: dict[str, Any] = {
        "source_records": len(records),
        "unique_source_groups": len(groups),
        "licenses": dict(licenses),
        "download_modes": dict(fallback_counts),
    }
    if cleaning_report_path and Path(cleaning_report_path).is_file():
        summary["cleaning_report"] = json.loads(
            Path(cleaning_report_path).read_text(encoding="utf-8")
        )
    return summary


def tool_training_summary(
    metrics_path: str | Path = "runs/fresh/detector_metrics.json",
    eval_path: str | Path | None = "runs/fresh/evaluation.json",
) -> dict[str, Any]:
    """Tool Scenario 4: Summarize epoch losses and final held-out evaluation metrics."""
    mp = Path(metrics_path)
    if not mp.is_file():
        return {"error": f"Training metrics file not found: {mp}"}
    history = json.loads(mp.read_text(encoding="utf-8"))
    if not history:
        return {"error": "Training metrics history is empty."}
    best_row = min(history, key=lambda r: float(r.get("val_loss", float("inf"))))
    result: dict[str, Any] = {
        "epochs_completed": len(history),
        "best_epoch": best_row.get("epoch"),
        "best_val_loss": best_row.get("val_loss"),
        "last_epoch": history[-1],
    }
    if eval_path and Path(eval_path).is_file():
        ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))
        # Strip long PR curve arrays for concise tool output.
        compact_ev = {k: v for k, v in ev.items() if k != "pr_curve_iou50"}
        for sub_key in ("val_metrics", "test_metrics"):
            if isinstance(compact_ev.get(sub_key), dict):
                compact_ev[sub_key] = {
                    k: v for k, v in compact_ev[sub_key].items() if k != "pr_curve_iou50"
                }
        result["evaluation"] = compact_ev
    return result


def auditor_tool_definitions() -> list[dict[str, Any]]:
    """Return the narrow tool schema exposed to the Groq assistant.

    The assistant receives no arbitrary file path or mutation tool: it can only
    request auditable calculations against the configured project artifacts.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "small_box_audit",
                "description": "Find verified COCO boxes below an image-area ratio.",
                "parameters": {"type": "object", "properties": {"ratio_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "class_coverage_audit",
                "description": "Compute class counts, empty-image rate, and box density from verified COCO.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "training_metrics_summary",
                "description": "Summarize persisted training loss and held-out evaluation metrics.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "provenance_summary",
                "description": "Summarize source licensing, source groups, and cleaning verification output.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


def execute_auditor_tool(name: str, root: str | Path, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one read-only, allowlisted auditor tool against fixed project paths."""
    project = Path(root)
    arguments = arguments or {}
    if name == "small_box_audit":
        threshold = float(arguments.get("ratio_threshold", 0.002))
        return tool_small_boxes(project / "annotations/fresh_instances_cleaned.json", threshold)
    if name == "class_coverage_audit":
        return tool_class_imbalance(project / "annotations/fresh_instances_cleaned.json")
    if name == "training_metrics_summary":
        return tool_training_summary(project / "runs/fresh/detector_metrics.json", project / "runs/fresh/evaluation.json")
    if name == "provenance_summary":
        return tool_provenance_summary(project / "data/fresh_sources.json", project / "audit_output/fresh/cleaning_report.json")
    return {"error": f"Unsupported assistant tool: {name}"}


def build_documents(
    coco_path: str | Path,
    metrics_path: str | Path | None = None,
    eval_path: str | Path | None = None,
    sources_path: str | Path | None = None,
    cleaning_report_path: str | Path | None = None,
) -> list[str]:
    """Build structured textual evidence documents for RAG indexing."""
    coco = load_coco(coco_path)
    docs: list[str] = []
    by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        by_img.setdefault(int(ann["image_id"]), []).append(ann)

    for im in coco.get("images", []):
        anns = by_img.get(int(im["id"]), [])
        docs.append(
            f"Image {im['id']} file {im['file_name']} dimensions {im['width']}x{im['height']} "
            f"has {len(anns)} annotations. Boxes: {[a['bbox'] for a in anns[:20]]}"
        )
    docs.append("Dataset summary: " + json.dumps(dataset_statistics(coco)))
    docs.append("Small-box audit: " + json.dumps(tool_small_boxes(coco_path)))
    docs.append("Class coverage audit: " + json.dumps(tool_class_imbalance(coco_path)))

    if metrics_path and Path(metrics_path).is_file():
        docs.append("Training summary: " + json.dumps(tool_training_summary(metrics_path, eval_path=None)))
        metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        docs.extend("Training metric epoch: " + json.dumps(row) for row in metrics)
    if eval_path and Path(eval_path).is_file():
        ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))
        compact_ev = {k: v for k, v in ev.items() if k != "pr_curve_iou50"}
        for sub_key in ("val_metrics", "test_metrics"):
            if isinstance(compact_ev.get(sub_key), dict):
                compact_ev[sub_key] = {
                    k: v for k, v in compact_ev[sub_key].items() if k != "pr_curve_iou50"
                }
        docs.append("Evaluation summary: " + json.dumps(compact_ev))
    if sources_path and Path(sources_path).is_file():
        docs.append(
            "License breakdown and provenance summary: "
            + json.dumps(tool_provenance_summary(sources_path, cleaning_report_path=None))
        )
    if cleaning_report_path and Path(cleaning_report_path).is_file():
        cleaning = json.loads(Path(cleaning_report_path).read_text(encoding="utf-8"))
        docs.append("Cleaning verification report: " + json.dumps(cleaning))
    return docs


def _lexical_rank(query: str, docs: list[str], limit: int = 6) -> list[str]:
    """Query-sensitive lexical fallback ranking when vector retrieval is unavailable."""
    query_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not query_tokens:
        return docs[:limit]
    scored = []
    for idx, doc in enumerate(docs):
        terms = set(_TOKEN_RE.findall(doc.lower()))
        overlap = len(query_tokens & terms)
        if overlap:
            scored.append((overlap, -idx, doc))
    if not scored:
        return docs[:limit]
    scored.sort(reverse=True)
    return [doc for _, _, doc in scored[:limit]]


def answer_query(
    query: str,
    coco_path: str | Path,
    metrics_path: str | Path | None = None,
    eval_path: str | Path | None = None,
    sources_path: str | Path | None = None,
    cleaning_report_path: str | Path | None = None,
    persist_dir: str | Path | None = None,
) -> str:
    """Retrieve project evidence for offline inspection without an LLM provider."""
    docs = build_documents(
        coco_path,
        metrics_path=metrics_path,
        eval_path=eval_path,
        sources_path=sources_path,
        cleaning_report_path=cleaning_report_path,
    )
    top_k = min(6, len(docs))
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        chroma_settings = build_chroma_settings()
        client = (
            chromadb.PersistentClient(path=str(persist_dir), settings=chroma_settings)
            if persist_dir
            else chromadb.Client(settings=chroma_settings)
        )
        collection = client.get_or_create_collection("augle_audit")
        existing = collection.get()
        if existing.get("ids"):
            collection.delete(ids=existing["ids"])
        ids = [f"chunk_{i}" for i in range(len(docs))]
        vectors = embedder.encode(docs).tolist()
        collection.add(ids=ids, documents=docs, embeddings=vectors)
        qvec = embedder.encode([query]).tolist()[0]
        retrieved = collection.query(
            query_embeddings=[qvec], n_results=top_k
        )["documents"][0]
    except Exception as exc:
        retrieved = _lexical_rank(query, docs, limit=top_k)
        print(f"Vector retrieval unavailable; using deterministic fallback: {exc}")

    context = "\n".join(retrieved)
    return "Offline retrieved evidence for review:\n" + context


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset quality RAG and deterministic audit CLI.")
    parser.add_argument("--annotations", default="annotations/fresh_instances_cleaned.json")
    parser.add_argument("--metrics", default="runs/fresh/detector_metrics.json")
    parser.add_argument("--eval", default="runs/fresh/evaluation.json")
    parser.add_argument("--sources", default="data/fresh_sources.json")
    parser.add_argument("--cleaning-report", default="audit_output/fresh/cleaning_report.json")
    parser.add_argument("--persist-dir", default=None)
    parser.add_argument("--query", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print("SCENARIO 1 — Small-box audit")
    print(json.dumps(tool_small_boxes(args.annotations), indent=2)[:5000])
    print("SCENARIO 2 — Class coverage / imbalance")
    print(json.dumps(tool_class_imbalance(args.annotations), indent=2))
    print("SCENARIO 3 — Provenance & cleaning verification")
    print(json.dumps(tool_provenance_summary(args.sources, args.cleaning_report), indent=2))
    print("SCENARIO 4 — Training & evaluation summary")
    print(json.dumps(tool_training_summary(args.metrics, args.eval), indent=2))
    if args.query:
        print(
            "RAG ANSWER\n",
            answer_query(
                args.query,
                args.annotations,
                metrics_path=args.metrics,
                eval_path=args.eval,
                sources_path=args.sources,
                cleaning_report_path=args.cleaning_report,
                persist_dir=args.persist_dir,
            ),
        )


if __name__ == "__main__":
    main()
