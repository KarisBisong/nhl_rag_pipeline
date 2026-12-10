"""Local embedding models (sentence-transformers). No API key, no per-token cost."""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ModelSpec:
    """How to load one embedding model and what its vectors look like."""

    hf_name: str  # model name on Hugging Face, downloaded on first use
    dim: int      # length of each vector it produces (sets the pgvector column size)
    # Some retrieval models expect a prefix on queries (not on documents).
    query_prefix: str = ""


# Models the pipeline can build an index with. Add one here, then run
# reindex_job with model_name set to its key to build and switch to it.
MODELS: dict[str, ModelSpec] = {
    "bge-small-en-v1.5": ModelSpec(
        "BAAI/bge-small-en-v1.5", 384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "bge-base-en-v1.5": ModelSpec(
        "BAAI/bge-base-en-v1.5", 768,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "all-MiniLM-L6-v2": ModelSpec("sentence-transformers/all-MiniLM-L6-v2", 384),
}

# Texts encoded per forward pass of the model. Bigger is faster but uses more memory.
BATCH_SIZE = 64


@lru_cache(maxsize=2)
def _load(model_name: str):
    """Load a model once and keep it in memory (lru_cache), so later calls reuse it."""
    from sentence_transformers import SentenceTransformer  # heavy import, load lazily

    return SentenceTransformer(MODELS[model_name].hf_name)


def embed_documents(model_name: str, texts: list[str]) -> list[list[float]]:
    """Embed chunk texts into vectors.

    Vectors are normalized to length 1, so cosine similarity in pgvector
    is just the dot product.
    """
    vectors = _load(model_name).encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False
    )
    return [v.tolist() for v in vectors]


def embed_query(model_name: str, query: str) -> list[float]:
    """Embed a search question, adding the model's query prefix if it has one."""
    spec = MODELS[model_name]
    return embed_documents(model_name, [spec.query_prefix + query])[0]
