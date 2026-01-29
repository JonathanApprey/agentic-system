"""
RAG (Retrieval-Augmented Generation) Tool.

Provides document ingestion, vector storage, and semantic search
capabilities using Pinecone or compatible vector databases.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import structlog

from src.config import get_settings
from src.tools.base import BaseTool, ToolCategory, ToolParameter, ToolResult

logger = structlog.get_logger(__name__)


class DocumentType(str, Enum):
    """Supported document types."""
    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"
    PDF = "pdf"
    CODE = "code"
    JSON = "json"
    LOG = "log"


@dataclass
class Document:
    """Represents a document for ingestion."""
    id: str
    content: str
    doc_type: DocumentType = DocumentType.TEXT
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    @classmethod
    def from_text(cls, text: str, source: str | None = None, **metadata: Any) -> "Document":
        """Create a document from plain text."""
        doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        return cls(
            id=doc_id,
            content=text,
            source=source,
            metadata=metadata,
        )
    
    def get_chunks(self, chunk_size: int = 1000, overlap: int = 200) -> list["DocumentChunk"]:
        """Split document into overlapping chunks."""
        chunks = []
        text = self.content
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            # Try to break at sentence boundary
            if end < len(text):
                for sep in [". ", ".\n", "\n\n", "\n", " "]:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > chunk_size // 2:
                        end = start + last_sep + len(sep)
                        break
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocumentChunk(
                    id=f"{self.id}_{chunk_index}",
                    document_id=self.id,
                    content=chunk_text,
                    chunk_index=chunk_index,
                    metadata={
                        **self.metadata,
                        "source": self.source,
                        "doc_type": self.doc_type.value,
                    }
                ))
                chunk_index += 1
            
            start = end - overlap if end < len(text) else len(text)
        
        return chunks


@dataclass
class DocumentChunk:
    """A chunk of a document with embedding."""
    id: str
    document_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class SearchResult:
    """Result from a knowledge search."""
    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingProvider:
    """Provider for text embeddings."""
    
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model
        self._client: Any = None
    
    async def initialize(self) -> None:
        """Initialize the embedding client."""
        settings = get_settings()
        
        if settings.openai_api_key:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key.get_secret_value()
            )
    
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for texts."""
        if not self._client:
            await self.initialize()
        
        if not self._client:
            # Fallback: return zero vectors (for testing)
            logger.warning("No embedding provider configured, using zero vectors")
            return [[0.0] * 1536 for _ in texts]
        
        response = await self._client.embeddings.create(
            model=self.model,
            input=texts,
        )
        
        return [item.embedding for item in response.data]
    
    async def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        embeddings = await self.embed([text])
        return embeddings[0]


class VectorStore:
    """Interface to vector database."""
    
    def __init__(self) -> None:
        self.settings = get_settings()
        self._index: Any = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize connection to vector database."""
        if self._initialized:
            return
        
        if not self.settings.pinecone_api_key:
            logger.warning("Pinecone not configured, using in-memory store")
            self._index = InMemoryVectorStore()
            self._initialized = True
            return
        
        try:
            from pinecone import Pinecone
            
            pc = Pinecone(
                api_key=self.settings.pinecone_api_key.get_secret_value()
            )
            
            self._index = pc.Index(self.settings.pinecone_index_name)
            self._initialized = True
            logger.info(
                "Pinecone initialized",
                index=self.settings.pinecone_index_name
            )
            
        except Exception as e:
            logger.error("Failed to initialize Pinecone", error=str(e))
            self._index = InMemoryVectorStore()
            self._initialized = True
    
    async def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]]
    ) -> int:
        """
        Upsert vectors to the store.
        
        Args:
            vectors: List of (id, embedding, metadata) tuples.
            
        Returns:
            Number of vectors upserted.
        """
        if not self._initialized:
            await self.initialize()
        
        if isinstance(self._index, InMemoryVectorStore):
            return await self._index.upsert(vectors)
        
        # Pinecone format
        records = [
            {"id": vid, "values": values, "metadata": meta}
            for vid, values, meta in vectors
        ]
        
        self._index.upsert(vectors=records)
        return len(records)
    
    async def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query the vector store.
        
        Args:
            vector: Query embedding.
            top_k: Number of results to return.
            filter: Optional metadata filter.
            
        Returns:
            List of matching results.
        """
        if not self._initialized:
            await self.initialize()
        
        if isinstance(self._index, InMemoryVectorStore):
            return await self._index.query(vector, top_k, filter)
        
        results = self._index.query(
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=True,
        )
        
        return [
            {
                "id": match.id,
                "score": match.score,
                "metadata": match.metadata or {},
            }
            for match in results.matches
        ]
    
    async def delete(self, ids: list[str]) -> int:
        """Delete vectors by ID."""
        if not self._initialized:
            await self.initialize()
        
        if isinstance(self._index, InMemoryVectorStore):
            return await self._index.delete(ids)
        
        self._index.delete(ids=ids)
        return len(ids)


class InMemoryVectorStore:
    """In-memory vector store for testing and development."""
    
    def __init__(self) -> None:
        self._vectors: dict[str, tuple[list[float], dict[str, Any]]] = {}
    
    async def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]]
    ) -> int:
        """Upsert vectors."""
        for vid, values, meta in vectors:
            self._vectors[vid] = (values, meta)
        return len(vectors)
    
    async def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query using cosine similarity."""
        import numpy as np
        
        if not self._vectors:
            return []
        
        query_vec = np.array(vector)
        results = []
        
        for vid, (vec, meta) in self._vectors.items():
            # Apply filter if provided
            if filter:
                match = all(meta.get(k) == v for k, v in filter.items())
                if not match:
                    continue
            
            # Cosine similarity
            vec_arr = np.array(vec)
            similarity = np.dot(query_vec, vec_arr) / (
                np.linalg.norm(query_vec) * np.linalg.norm(vec_arr) + 1e-8
            )
            
            results.append({
                "id": vid,
                "score": float(similarity),
                "metadata": meta,
            })
        
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    async def delete(self, ids: list[str]) -> int:
        """Delete vectors."""
        deleted = 0
        for vid in ids:
            if vid in self._vectors:
                del self._vectors[vid]
                deleted += 1
        return deleted


class RAGTool(BaseTool):
    """
    RAG tool for knowledge retrieval and document ingestion.
    
    Supports document chunking, embedding generation, vector storage,
    and semantic search with metadata filtering.
    """
    
    name = "rag"
    description = "Search and retrieve information from the knowledge base, or ingest new documents"
    category = ToolCategory.KNOWLEDGE
    requires_approval = False
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self._embedding_provider = EmbeddingProvider(model=embedding_model)
        self._vector_store = VectorStore()
        self._document_cache: dict[str, Document] = {}
        
        # Define parameters
        self._parameters = [
            ToolParameter(
                name="action",
                param_type="string",
                description="Action to perform: 'search' or 'ingest'",
                enum=["search", "ingest", "delete"],
            ),
            ToolParameter(
                name="query",
                param_type="string",
                description="Search query (for search action)",
                required=False,
            ),
            ToolParameter(
                name="content",
                param_type="string",
                description="Document content (for ingest action)",
                required=False,
            ),
            ToolParameter(
                name="metadata",
                param_type="object",
                description="Document metadata",
                required=False,
            ),
            ToolParameter(
                name="top_k",
                param_type="integer",
                description="Number of results to return",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="filter",
                param_type="object",
                description="Metadata filter for search",
                required=False,
            ),
        ]
    
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a RAG action."""
        action = kwargs.get("action", "search")
        tool_call_id = kwargs.get("tool_call_id", str(uuid.uuid4())[:8])
        
        try:
            if action == "search":
                return await self._search(
                    tool_call_id,
                    kwargs.get("query", ""),
                    kwargs.get("top_k", 5),
                    kwargs.get("filter"),
                )
            
            elif action == "ingest":
                return await self._ingest(
                    tool_call_id,
                    kwargs.get("content", ""),
                    kwargs.get("metadata", {}),
                )
            
            elif action == "delete":
                return await self._delete(
                    tool_call_id,
                    kwargs.get("document_ids", []),
                )
            
            else:
                return ToolResult.error_result(
                    tool_call_id,
                    f"Unknown action: {action}"
                )
                
        except Exception as e:
            logger.error("RAG action failed", action=action, error=str(e))
            return ToolResult.error_result(tool_call_id, str(e))
    
    async def _search(
        self,
        tool_call_id: str,
        query: str,
        top_k: int,
        filter: dict[str, Any] | None,
    ) -> ToolResult:
        """Search the knowledge base."""
        if not query:
            return ToolResult.error_result(tool_call_id, "Query is required for search")
        
        # Generate query embedding
        query_embedding = await self._embedding_provider.embed_single(query)
        
        # Search vector store
        results = await self._vector_store.query(
            vector=query_embedding,
            top_k=top_k,
            filter=filter,
        )
        
        # Format results
        search_results = [
            SearchResult(
                chunk_id=r["id"],
                document_id=r["metadata"].get("document_id", ""),
                content=r["metadata"].get("content", ""),
                score=r["score"],
                metadata={k: v for k, v in r["metadata"].items() if k not in ["content", "document_id"]},
            )
            for r in results
        ]
        
        logger.info("RAG search completed", query=query[:50], results=len(search_results))
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "query": query,
                "results": [
                    {
                        "chunk_id": r.chunk_id,
                        "document_id": r.document_id,
                        "content": r.content,
                        "score": r.score,
                        "metadata": r.metadata,
                    }
                    for r in search_results
                ],
                "count": len(search_results),
            }
        )
    
    async def _ingest(
        self,
        tool_call_id: str,
        content: str,
        metadata: dict[str, Any],
    ) -> ToolResult:
        """Ingest a document into the knowledge base."""
        if not content:
            return ToolResult.error_result(tool_call_id, "Content is required for ingest")
        
        # Create document
        doc = Document.from_text(content, **metadata)
        
        # Chunk document
        chunks = doc.get_chunks(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        
        # Generate embeddings
        chunk_texts = [c.content for c in chunks]
        embeddings = await self._embedding_provider.embed(chunk_texts)
        
        # Prepare vectors for upsert
        vectors = [
            (
                chunk.id,
                embedding,
                {
                    "content": chunk.content,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata,
                }
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]
        
        # Upsert to vector store
        upserted = await self._vector_store.upsert(vectors)
        
        # Cache document
        self._document_cache[doc.id] = doc
        
        logger.info(
            "Document ingested",
            document_id=doc.id,
            chunks=len(chunks),
            upserted=upserted,
        )
        
        return ToolResult.success_result(
            tool_call_id,
            {
                "document_id": doc.id,
                "chunks_created": len(chunks),
                "vectors_upserted": upserted,
            }
        )
    
    async def _delete(
        self,
        tool_call_id: str,
        document_ids: list[str],
    ) -> ToolResult:
        """Delete documents from the knowledge base."""
        if not document_ids:
            return ToolResult.error_result(tool_call_id, "Document IDs required for delete")
        
        # Note: This is a simplified delete - in production you'd query for all chunk IDs
        deleted = await self._vector_store.delete(document_ids)
        
        for doc_id in document_ids:
            self._document_cache.pop(doc_id, None)
        
        return ToolResult.success_result(
            tool_call_id,
            {"deleted": deleted, "document_ids": document_ids}
        )
    
    async def ingest_document(self, document: Document) -> str:
        """Convenience method to ingest a Document object."""
        result = await self._ingest(
            str(uuid.uuid4())[:8],
            document.content,
            document.metadata,
        )
        return result.output.get("document_id", "") if result.success else ""
    
    async def query_knowledge(
        self,
        query: str,
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Convenience method to search the knowledge base."""
        result = await self._search(
            str(uuid.uuid4())[:8],
            query,
            top_k,
            filter,
        )
        
        if not result.success:
            return []
        
        return [
            SearchResult(**r)
            for r in result.output.get("results", [])
        ]
