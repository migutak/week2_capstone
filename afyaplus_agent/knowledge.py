"""Grounded LlamaIndex knowledge pipeline.

Ingestion: knowledge_manual/*.md
  -> MarkdownNodeParser   (one node per heading section, so tables are never cut in half)
  -> SemanticSplitterNodeParser (splits long sections where the meaning shifts)
  -> OpenAI embeddings
  -> VectorStoreIndex persisted to ./storage (local, rebuilt only when the manual changes)

Retrieval: top-k similarity search, then a similarity cutoff. Chunks below the cutoff
are dropped, so the agent only ever sees context that actually matches the question.
The index is exposed to LangChain as a BaseRetriever (`AfyaPlusManualRetriever`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SemanticSplitterNodeParser
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.openai import OpenAIEmbedding

from . import config

log = logging.getLogger(__name__)

_MANIFEST = "manifest.json"
# Metadata that is noise for embeddings and for the LLM.
_HIDDEN_METADATA = ["file_path", "file_type", "file_size", "creation_date", "last_modified_date"]


def _embed_model() -> OpenAIEmbedding:
    return OpenAIEmbedding(model=config.EMBED_MODEL)


def _manual_fingerprint() -> str:
    """Hash of every manual file's name and bytes; a change triggers a rebuild."""
    digest = hashlib.sha256()
    for path in sorted(config.KNOWLEDGE_DIR.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_index() -> VectorStoreIndex:
    """Parse, chunk, embed and persist the knowledge manual. Returns the new index."""
    if not any(config.KNOWLEDGE_DIR.glob("*.md")):
        raise FileNotFoundError(f"No .md files found in {config.KNOWLEDGE_DIR}")

    documents = SimpleDirectoryReader(str(config.KNOWLEDGE_DIR), required_exts=[".md"]).load_data()
    for doc in documents:
        doc.excluded_embed_metadata_keys = list(_HIDDEN_METADATA)
        doc.excluded_llm_metadata_keys = list(_HIDDEN_METADATA)

    embed_model = _embed_model()
    pipeline = IngestionPipeline(
        transformations=[
            MarkdownNodeParser(),
            SemanticSplitterNodeParser.from_defaults(
                embed_model=embed_model,
                breakpoint_percentile_threshold=config.SEMANTIC_BREAKPOINT_PERCENTILE,
                buffer_size=config.SEMANTIC_BUFFER_SIZE,
            ),
        ]
    )
    nodes = pipeline.run(documents=documents)
    nodes = [n for n in nodes if n.get_content().strip()]
    log.info("Ingested %d documents into %d chunks", len(documents), len(nodes))

    index = VectorStoreIndex(nodes, embed_model=embed_model)
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(config.STORAGE_DIR))
    (config.STORAGE_DIR / _MANIFEST).write_text(
        json.dumps({"fingerprint": _manual_fingerprint(), "chunks": len(nodes)}), encoding="utf-8"
    )
    return index


@lru_cache(maxsize=1)
def load_index() -> VectorStoreIndex:
    """Load the persisted index, rebuilding it if missing or out of date."""
    manifest = config.STORAGE_DIR / _MANIFEST
    if manifest.exists():
        stored = json.loads(manifest.read_text(encoding="utf-8"))
        if stored.get("fingerprint") == _manual_fingerprint():
            storage = StorageContext.from_defaults(persist_dir=str(config.STORAGE_DIR))
            return load_index_from_storage(storage, embed_model=_embed_model())  # type: ignore[return-value]
        log.info("Knowledge manual changed since last ingest; rebuilding index")
    return build_index()


def retrieve(query: str) -> list[dict[str, object]]:
    """Return grounded chunks for a query, each with its source file, section and score.

    Only chunks scoring at or above config.SIMILARITY_CUTOFF are returned; an empty list
    means the manual has nothing relevant.
    """
    retriever = load_index().as_retriever(similarity_top_k=config.TOP_K)
    hits = SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_CUTOFF).postprocess_nodes(
        retriever.retrieve(query)
    )
    results: list[dict[str, object]] = []
    for hit in hits:
        meta = hit.node.metadata
        section = str(meta.get("header_path", "/")).strip("/").split("/")[-1] or "Overview"
        results.append(
            {
                "source": meta.get("file_name", "unknown"),
                "section": section,
                "score": round(float(hit.score or 0.0), 3),
                "text": hit.node.get_content()[: config.MAX_CHUNK_CHARS],
            }
        )
    return results


class AfyaPlusManualRetriever(BaseRetriever):
    """LangChain retriever backed by the LlamaIndex vector index."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        return [
            LCDocument(
                page_content=str(r["text"]),
                metadata={"source": r["source"], "section": r["section"], "score": r["score"]},
            )
            for r in retrieve(query)
        ]
