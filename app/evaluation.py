import argparse
import asyncio
import json
import statistics
from pathlib import Path

from .schemas import SearchRequest
from .service import RAGService


def _rouge_l(candidate: str, reference: str) -> float:
    a, b = candidate.lower().split(), reference.lower().split()
    grid = [0] * (len(b) + 1)
    for token in a:
        prior = 0
        for j, other in enumerate(b, 1):
            saved = grid[j]
            grid[j] = prior + 1 if token == other else max(grid[j], grid[j - 1])
            prior = saved
    return (2 * grid[-1] / (len(a) + len(b))) if a and b else 0.0


def evaluate(dataset: Path, top_k: int = 10) -> dict:
    service, rows = (
        RAGService(),
        [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()],
    )
    recalls, precisions, reciprocal_ranks, latencies, rouges, bleus = [], [], [], [], [], []
    for row in rows:
        result = service.search(SearchRequest(query=row["query"], top_k=top_k))
        returned, relevant = (
            [hit.document_id for hit in result.results],
            set(row["relevant_document_ids"]),
        )
        hits = [idx for idx, doc_id in enumerate(returned, 1) if doc_id in relevant]
        recalls.append(len(set(returned) & relevant) / len(relevant) if relevant else 0)
        precisions.append(len(hits) / len(returned) if returned else 0)
        reciprocal_ranks.append(1 / hits[0] if hits else 0)
        latencies.append(result.latency_ms)
        if row.get("reference_answer"):
            answer = asyncio.run(service.answer(row["query"], result.results))
            reference = row["reference_answer"]
            rouges.append(_rouge_l(answer, reference))
            answer_tokens, reference_tokens = answer.lower().split(), reference.lower().split()
            overlap = sum(token in set(reference_tokens) for token in answer_tokens)
            brevity = min(1.0, len(answer_tokens) / max(1, len(reference_tokens)))
            bleus.append((overlap / len(answer_tokens)) * brevity if answer_tokens else 0.0)
    percentile = lambda values, p: sorted(values)[max(0, int(len(values) * p) - 1)] if values else 0
    return {
        "samples": len(rows),
        "recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0,
        "precision_at_k": round(statistics.mean(precisions), 4) if precisions else 0,
        "mrr": round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else 0,
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "rouge_l": round(statistics.mean(rouges), 4) if rouges else None,
        "bleu_1": round(statistics.mean(bleus), 4) if bleus else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
