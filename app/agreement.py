"""Agreement score: how much the models' answers converge.

High agreement → the prompt is easy for every model, so the cheapest one is fine.
Low agreement → the prompt is hard or ambiguous; model choice matters here.

Uses embedding cosine similarity when an embedding model is configured, and falls
back to token-set (Jaccard) overlap so the PoC still works without one.
"""

import math
import re
from itertools import combinations

from .adapter import InferenceClient, ModelResult


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def jaccard(a: str, b: str) -> float:
    """Token-set overlap of two texts (lowercased words)."""
    ta, tb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def _mean_pairwise(items: list, sim) -> float:
    """Mean similarity over all pairs."""
    pairs = list(combinations(items, 2))
    return round(sum(sim(x, y) for x, y in pairs) / len(pairs), 3) if pairs else 1.0


def _label(score: float, method: str) -> str:
    """Human-readable band; Jaccard runs lower than cosine, so thresholds differ."""
    high, low = (0.85, 0.7) if method == "embedding" else (0.45, 0.25)
    if score >= high:
        return "high: models agree; the cheapest model is likely enough"
    if score >= low:
        return "medium: answers overlap but differ in detail"
    return "low: models disagree; model choice matters for this prompt"


async def agreement(client: InferenceClient, results: list[ModelResult]) -> dict:
    """Compute the agreement score with the best available method."""
    texts = [r.text for r in results if r.ok and r.text.strip()]
    if len(texts) < 2:
        return {"score": None, "method": "none", "label": "need at least two answers"}
    if client.settings.embedding_model:
        try:
            vectors = await client.embed(texts)
            score = _mean_pairwise(vectors, cosine)
            return {"score": score, "method": "embedding", "label": _label(score, "embedding")}
        except Exception:  # embedding failure must not break the comparison
            pass
    score = _mean_pairwise(texts, jaccard)
    return {"score": score, "method": "jaccard", "label": _label(score, "jaccard")}
