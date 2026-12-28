from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Any, TypedDict
from numpy.typing import *
from .search_utils import *
from .keyword_search import *
import os
import re
import json

EmbeddingArray = NDArray[Any]

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: EmbeddingArray | None = None
        self.documents: list[Movie] | None = None
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text: str) -> EmbeddingArray:
        if not text or not text.strip():
            raise ValueError("text is empty or contains only whitespace")
        else:
            embedding = self.model.encode([text])[0]
            return embedding

    def build_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        document_strings = []
        for document in documents:
            self.document_map[document["id"]] = document
            document_string = format_document(document)
            document_strings.append(document_string)
        self.embeddings = self.model.encode(document_strings, show_progress_bar=True)
        os.makedirs(os.path.dirname(MOVIE_EMBEDDINGS_PATH, exist_ok=True))
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document
        if os.path.exists(MOVIE_EMBEDDINGS_PATH) is not None:
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)

    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[SemanticSearchResult]:
        if self.embeddings is None or self.embeddings.size == 0:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        query_embedding = self.generate_embedding(query)
        if self.documents is None or len(self.documents) == 0:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        similarities: list[tuple[float, Movie]] = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity_score = cosine_similarity(query_embedding, doc_embedding)
            similarities.append((similarity_score, self.documents[i]))
        similarities.sort(key=lambda x: x[0], reverse=True)
        top_results: list[SearchResult] = []
        for score, doc in similarities[:limit]:
            top_results.append(
                {
                    "score": score,
                    "title": doc["title"],
                    "description": doc["description"],
                }
            )
        return top_results

def verify_model() -> None:
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")

def embed_text(text: str) -> None:
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings() -> None:
    semantic_search = SemanticSearch()
    documents = load_movies()
    semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs: {len(documents)}")
    print(f"Embedding shape: {semantic_search.embeddings.shape[0]} vectors in {semantic_search.embeddings.shape[1]} dimensions")

def embed_query_text(query: str) -> None:
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1: EmbeddingArray, vec2: EmbeddingArray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def semantic_search(query: str, limit: int) -> list[SemanticSearchResult]:
    semantic_search = SemanticSearch()
    documents = load_movies()
    semantic_search.load_or_create_embeddings(documents)
    top_results = semantic_search.search(query, limit)
    return top_results

def semantic_search_print(query: str, limit: int) -> str:
    top_results = semantic_search(query, limit)
    for i, result in enumerate(top_results):
        top_results[i] = f"\n{i+1}. {result["title"]} (score: {result["score"]:.4f})\n\t{result["description"][:100]}...\n"
    print(top_results)

def chunk(text: str, chunk_size: int, overlap: int) -> str:
    total_chars = len(text)
    split_text = text.split()
    index = 0
    chunks: list[str] = []
    while index + chunk_size < len(split_text):
        chunk = " ".join(split_text[index:index+chunk_size])
        chunks.append(chunk)
        index += chunk_size - overlap
    if index < len(split_text):
        chunk = " ".join(split_text[index:])
        chunks.append(chunk)
    print(f"Chunking {total_chars} characters")
    for i, chunk in enumerate(chunks, 1):
        print(f"{i}. {chunk}")

def semantic_chunk(text: str, max_chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    text = text.strip()
    if text == "":
        return chunks
    split_text = re.split(r"(?<=[.!?])\s+", text)
    if len(split_text) == 1 and split_text[0].endswith((".","!","?")) == False:
        return split_text
    index = 0
    while index + max_chunk_size < len(split_text):
        chunk = " ".join(split_text[index:index+max_chunk_size]).strip()
        if chunk != "":
            chunks.append(chunk)
            index += max_chunk_size - overlap
    if index < len(split_text):
        chunk = " ".join(split_text[index:])
        chunks.append(chunk)
    return chunks

def semantic_chunk_print(text: str, max_chunk_size: int, overlap: int) -> None:
    chunks = semantic_chunk(text, max_chunk_size, overlap)
    total_chars = len(text)
    print(f"Semantically chunking {total_chars} characters")
    for i, chunk in enumerate(chunks, 1):
        print(f"{i}. {chunk}")

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: EmbeddingArray | None = None
        self.chunk_metadata: list[ChunkMetadata] | None = None

    def build_chunk_embeddings (self, documents: list[dict]) -> EmbeddingArray:
        self.documents = documents
        all_chunks: list[str] = []
        chunk_metadata: list[ChunkMetadata] = []
        for document in self.documents:
            self.document_map[document["id"]] = document
        for doc_idx, document in enumerate(self.documents):
            description = document["description"]
            if document["description"] != "":
                chunks = semantic_chunk(description, DEFAULT_SEMANTIC_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP)
                for chunk_idx, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    chunk_data = ChunkMetadata({"movie_idx": doc_idx, "chunk_idx": chunk_idx, "total_chunks": len(chunks)})
                    chunk_metadata.append(chunk_data)
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata
        os.makedirs(os.path.dirname(CHUNK_EMBEDDINGS_PATH), exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        return self.chunk_embeddings

    def search_chunks(self, query: str, limit: int = 10) -> list[SearchResult]:
            query_embedding = self.generate_embedding(query)
            chunk_scores: list[dict] = []
            for i, chunk_embedding in enumerate(self.chunk_embeddings):
                chunk_idx = self.chunk_metadata[i]["chunk_idx"]
                movie_idx = self.chunk_metadata[i]["movie_idx"]
                score = cosine_similarity(chunk_embedding, query_embedding)
                chunk = {"chunk_idx": chunk_idx, "movie_idx": movie_idx, "score": score}
                chunk_scores.append(chunk)
            best_scores: dict = {}
            for chunk_score in chunk_scores:
                if chunk_score["movie_idx"] not in best_scores or chunk_score["score"] > best_scores[chunk_score["movie_idx"]]:
                    best_scores[chunk_score["movie_idx"]] = chunk_score["score"]
            best_scores = sorted(best_scores.items(), key=lambda item: item[1], reverse=True)[:limit]
            results: list[SearchResult] = []
            for movie_score in best_scores:
                doc = self.documents[movie_score[0]]
                results.append(
                    format_search_result(
                        doc_id=doc["id"],
                        title=doc["title"],
                        document=doc["description"][:100],
                        score=round(movie_score[1], 3),
                    )
                )
            return results

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> EmbeddingArray:
        self.documents = documents
        for document in self.documents:
             self.document_map[document["id"]] = document
        if os.path.exists(CHUNK_EMBEDDINGS_PATH) == True and os.path.exists(CHUNK_METADATA_PATH) == True:
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, "r") as f:
                self.chunk_metadata = json.load(f)["chunks"]
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)

def embed_chunks_print() -> None:
    documents = load_movies()
    chunked_semantic_search = ChunkedSemanticSearch()
    chunked_semantic_search.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(chunked_semantic_search.chunk_embeddings)} chunked embeddings")

def search_chunked(query: str, limit: int = 5):
    chunked_semantic_search = ChunkedSemanticSearch()
    documents = load_movies()
    chunked_semantic_search.load_or_create_chunk_embeddings(documents)
    results = chunked_semantic_search.search_chunks(query, limit)
    if results != None:
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result["title"]} (score: {result["score"]:.4f})")
            print(f"   {result["document"]}...")