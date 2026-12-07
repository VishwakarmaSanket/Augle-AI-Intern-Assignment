"""Unit tests for deterministic and RAG auditing tools in llm_auditor.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import llm_auditor as la


def sample():
    return {
        "info": {"annotation_stage": "human_verified_ground_truth"},
        "images": [
            {"id": 1, "file_name": "x.jpg", "width": 1000, "height": 1000},
            {"id": 2, "file_name": "empty.jpg", "width": 1000, "height": 1000},
        ],
        "categories": [{"id": 1, "name": "industrial_robotic_arm"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10]}
        ],
    }


def test_stats():
    s = la.dataset_statistics(sample())
    assert s["image_count"] == 2
    assert s["annotation_count"] == 1
    assert s["images_without_boxes"] == 1


def test_small_box_tool(tmp_path: Path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps(sample()), encoding="utf-8")
    result = la.tool_small_boxes(p)
    assert result["flagged_count"] == 1


def test_class_imbalance_provenance_training_and_rag_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ann = tmp_path / "cleaned.json"
    ann.write_text(json.dumps(sample()), encoding="utf-8")

    sources = tmp_path / "sources.json"
    sources.write_text(
        json.dumps([
            {"file_name": "x.jpg", "license_name": "CC BY-SA 4.0", "source_group_id": "g1", "fallback_status": "original"}
        ]),
        encoding="utf-8",
    )
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps([{"epoch": 1, "train_loss": 2.1, "val_loss": 1.8}]),
        encoding="utf-8",
    )
    eval_path = tmp_path / "evaluation.json"
    eval_path.write_text(json.dumps({"ap_50": 0.42}), encoding="utf-8")

    imb = la.tool_class_imbalance(ann)
    assert imb["images_without_boxes"] == 1
    assert imb["empty_image_rate"] == 0.5

    prov = la.tool_provenance_summary(sources, cleaning_report_path=None)
    assert prov["source_records"] == 1
    assert prov["licenses"]["CC BY-SA 4.0"] == 1

    tr_sum = la.tool_training_summary(metrics, eval_path)
    assert tr_sum["best_epoch"] == 1
    assert tr_sum["evaluation"]["ap_50"] == 0.42

    docs = la.build_documents(ann, metrics_path=metrics, eval_path=eval_path, sources_path=sources)
    assert len(docs) >= 7
    assert any(d.startswith("Training summary:") for d in docs)
    assert any(d.startswith("License breakdown and provenance summary:") for d in docs)

    monkeypatch.setitem(__import__("sys").modules, "chromadb", None)
    answer = la.answer_query("Summarize dataset quality", ann, metrics_path=metrics, sources_path=sources)
    assert "Offline retrieved evidence" in answer
    assert "Dataset summary" in answer or "Image 1" in answer

    license_answer = la.answer_query("What is the license breakdown?", ann, metrics_path=metrics, sources_path=sources)
    assert "License breakdown and provenance summary" in license_answer


def test_chroma_settings_disables_telemetry_cleanly(caplog: pytest.LogCaptureFixture):
    import chromadb

    client = chromadb.Client(la.build_chroma_settings())
    collection = client.get_or_create_collection("auditor_telemetry_test")
    collection.add(ids=["1"], documents=["test"], embeddings=[[0.1, 0.2]])
    res = collection.query(query_embeddings=[[0.1, 0.2]], n_results=1)
    assert res["documents"] == [["test"]]
    assert "Failed to send telemetry event" not in caplog.text
