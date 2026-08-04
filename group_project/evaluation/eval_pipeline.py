"""RAGAS evaluation pipeline for the University Services RAG project.

The script compares two retrieval configurations while keeping the generation
model and prompt identical:

* Config A: dense semantic retrieval only.
* Config B: hybrid semantic + BM25 retrieval, RRF reranking and PageIndex
  fallback when configured.

Run from the project root:
    python -m group_project.evaluation.eval_pipeline
    python -m group_project.evaluation.eval_pipeline --limit 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(PROJECT_ROOT / ".env")

EVALUATION_DIR = Path(__file__).parent
GOLDEN_DATASET_PATH = EVALUATION_DIR / "golden_dataset.json"
RESULTS_JSON_PATH = EVALUATION_DIR / "results.json"
RESULTS_MD_PATH = EVALUATION_DIR / "results.md"

METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_recall",
    "context_precision",
)


def load_golden_dataset(limit: int | None = None) -> list[dict[str, str]]:
    """Load and validate the grounded Q&A dataset."""
    data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) < 15:
        raise ValueError("golden_dataset.json must contain at least 15 Q&A items")

    required = {"question", "expected_answer", "expected_context"}
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Golden dataset item {index} is missing required fields")
        if any(not str(item[key]).strip() for key in required):
            raise ValueError(f"Golden dataset item {index} contains an empty field")

    return data[:limit] if limit is not None else data


def _usable_secret(value: str | None) -> bool:
    if not value:
        return False
    lowered = value.strip().lower()
    return bool(lowered) and not any(
        marker in lowered for marker in ("...", "your_", "replace", "placeholder")
    )


def _generation_client():
    """Create one OpenAI-compatible client and choose the matching model ID."""
    from openai import OpenAI

    openai_key = os.getenv("OPENAI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    if _usable_secret(openai_key):
        return OpenAI(api_key=openai_key), "gpt-4o-mini"
    if _usable_secret(openrouter_key):
        return (
            OpenAI(api_key=openrouter_key, base_url="https://openrouter.ai/api/v1"),
            "openai/gpt-4o-mini",
        )
    if _usable_secret(gemini_key):
        return (
            OpenAI(api_key=gemini_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/"),
            "gemini-1.5-flash",
        )
    raise RuntimeError("Configure OPENAI_API_KEY, OPENROUTER_API_KEY or GEMINI_API_KEY in .env")


def _generate_answer(question: str, chunks: list[dict[str, Any]]) -> str:
    """Generate an answer with the same prompt for both retrieval configs."""
    from src.task10_generation import SYSTEM_PROMPT, format_context, reorder_for_llm

    if not chunks:
        return "Tôi không thể xác minh thông tin này từ nguồn hiện có"

    client, model = _generation_client()
    context = format_context(reorder_for_llm(chunks))
    user_message = f"Context:\n{context}\n\n---\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
        top_p=0.9,
    )
    return response.choices[0].message.content or ""


def run_dense_only(question: str, top_k: int = 5) -> dict[str, Any]:
    """Config A: semantic retrieval without BM25, reranking or fallback."""
    from src.task5_semantic_search import semantic_search

    chunks = semantic_search(question, top_k=top_k)
    return {
        "answer": _generate_answer(question, chunks),
        "sources": chunks,
        "retrieval_source": "dense_only",
    }


def run_hybrid(question: str, top_k: int = 5) -> dict[str, Any]:
    """Config B: the full hybrid retrieval pipeline."""
    from src.task9_retrieval_pipeline import retrieve

    chunks = retrieve(question, top_k=top_k, use_reranking=True)
    return {
        "answer": _generate_answer(question, chunks),
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "none") if chunks else "none",
    }


def collect_outputs(
    golden_dataset: list[dict[str, str]],
    runner: Callable[[str, int], dict[str, Any]],
    top_k: int,
    label: str,
) -> list[dict[str, Any]]:
    """Run one configuration over all golden questions."""
    outputs: list[dict[str, Any]] = []
    for index, item in enumerate(golden_dataset, start=1):
        print(f"[{label} {index}/{len(golden_dataset)}] {item['question']}")
        response = runner(item["question"], top_k)
        sources = response.get("sources", [])
        outputs.append(
            {
                "question": item["question"],
                "ground_truth": item["expected_answer"],
                "expected_context": item["expected_context"],
                "answer": response.get("answer", ""),
                "contexts": [source.get("content", "") for source in sources],
                "source_files": [
                    source.get("metadata", {}).get("source", "Unknown")
                    for source in sources
                ],
                "retrieval_source": response.get("retrieval_source", "none"),
            }
        )
    return outputs


def _ragas_judges():
    """Build explicit RAGAS judges for reproducible v0.1.21 evaluation."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    api_key = os.getenv("OPENAI_API_KEY")
    if not _usable_secret(api_key):
        raise RuntimeError(
            "RAGAS evaluation requires a valid OPENAI_API_KEY for its judge LLM "
            "and embeddings."
        )
    return (
        ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key),
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key),
    )


def evaluate_with_ragas(outputs: list[dict[str, Any]]) -> Any:
    """Evaluate one configuration with the four required RAGAS metrics."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = Dataset.from_dict(
        {
            "question": [item["question"] for item in outputs],
            "answer": [item["answer"] for item in outputs],
            "contexts": [item["contexts"] for item in outputs],
            "ground_truth": [item["ground_truth"] for item in outputs],
        }
    )
    judge_llm, judge_embeddings = _ragas_judges()
    return evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=True,
    )


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else round(result, 4)


def summarise_result(outputs: list[dict[str, Any]], ragas_result: Any) -> dict[str, Any]:
    """Join per-question RAGAS scores with auditable pipeline outputs."""
    frame = ragas_result.to_pandas()
    rows: list[dict[str, Any]] = []
    for index, output in enumerate(outputs):
        scores = {metric: _number(frame.iloc[index].get(metric)) for metric in METRICS}
        rows.append({**output, **scores})

    averages: dict[str, float | None] = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        averages[metric] = round(sum(values) / len(values), 4) if values else None
    valid_averages = [value for value in averages.values() if value is not None]
    averages["average"] = (
        round(sum(valid_averages) / len(valid_averages), 4)
        if valid_averages
        else None
    )
    return {"averages": averages, "rows": rows}


def _delta(config_a: dict[str, Any], config_b: dict[str, Any]) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for metric in (*METRICS, "average"):
        value_a = config_a["averages"].get(metric)
        value_b = config_b["averages"].get(metric)
        deltas[metric] = (
            round(value_b - value_a, 4)
            if value_a is not None and value_b is not None
            else None
        )
    return deltas


def _display(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def export_results(payload: dict[str, Any]) -> None:
    """Write machine-readable JSON and a concise, evidence-backed Markdown report."""
    RESULTS_JSON_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    config_a = payload["configs"]["dense_only"]
    config_b = payload["configs"]["hybrid_rerank"]
    delta = payload["delta"]
    scored_rows = []
    for row in config_b["rows"]:
        values = [row[metric] for metric in METRICS if row[metric] is not None]
        scored_rows.append((sum(values) / len(values) if values else 1.0, row))
    worst_rows = [row for _, row in sorted(scored_rows, key=lambda item: item[0])[:3]]

    lines = [
        "# RAGAS Evaluation Results",
        "",
        f"- **Generated at:** {payload['generated_at']}",
        f"- **Framework:** {payload['framework']}",
        f"- **Golden dataset:** {payload['dataset_size']} grounded Q&A pairs",
        "- **Config A:** Dense semantic retrieval only",
        "- **Config B:** Hybrid semantic + BM25, RRF reranking and PageIndex fallback when available",
        "- **Generation:** Same model, prompt, temperature and top-k for both configs",
        "",
        "## Overall A/B scores",
        "",
        "| Metric | Dense-only | Hybrid + rerank | Delta (B - A) |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "Answer Relevancy",
        "context_recall": "Context Recall",
        "context_precision": "Context Precision",
        "average": "Average",
    }
    for metric in (*METRICS, "average"):
        lines.append(
            f"| {labels[metric]} | {_display(config_a['averages'][metric])} | "
            f"{_display(config_b['averages'][metric])} | {_display(delta[metric], signed=True)} |"
        )

    lines.extend(
        [
            "",
            "## Bottom 3 questions — Config B",
            "",
            "| Question | Faithfulness | Relevancy | Recall | Precision | Retrieved via |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in worst_rows:
        question = row["question"].replace("|", "\\|")
        lines.append(
            f"| {question} | {_display(row['faithfulness'])} | "
            f"{_display(row['answer_relevancy'])} | {_display(row['context_recall'])} | "
            f"{_display(row['context_precision'])} | {row['retrieval_source']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Positive delta means the hybrid configuration outperformed dense-only for that metric.",
            "- Context metrics diagnose retrieval; faithfulness and answer relevancy diagnose generation.",
            "- Per-question answers, contexts, source files and scores are retained in `results.json` for audit.",
            "- These values are produced by RAGAS; the report does not assign synthetic scores to errors or fallback answers.",
            "",
        ]
    )
    RESULTS_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(limit: int | None = None, top_k: int = 5) -> dict[str, Any]:
    golden_dataset = load_golden_dataset(limit=limit)
    dense_outputs = collect_outputs(golden_dataset, run_dense_only, top_k, "Dense")
    hybrid_outputs = collect_outputs(golden_dataset, run_hybrid, top_k, "Hybrid")

    print("[RAGAS] Evaluating dense-only configuration...")
    dense_result = summarise_result(dense_outputs, evaluate_with_ragas(dense_outputs))
    print("[RAGAS] Evaluating hybrid configuration...")
    hybrid_result = summarise_result(hybrid_outputs, evaluate_with_ragas(hybrid_outputs))

    payload = {
        "status": "complete",
        "framework": "RAGAS 0.1.21",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(golden_dataset),
        "top_k": top_k,
        "configs": {
            "dense_only": dense_result,
            "hybrid_rerank": hybrid_result,
        },
        "delta": _delta(dense_result, hybrid_result),
    }
    export_results(payload)
    print(f"[OK] Wrote {RESULTS_JSON_PATH}")
    print(f"[OK] Wrote {RESULTS_MD_PATH}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grounded RAGAS A/B evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N items")
    parser.add_argument("--top-k", type=int, default=5, help="Retrieved chunks per question")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")
    run_evaluation(limit=args.limit, top_k=args.top_k)


if __name__ == "__main__":
    main()
