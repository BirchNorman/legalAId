from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Any, TypedDict
from numpy.typing import *
from .search_utils import *
from .keyword_search import *
import os
import re

EmbeddingArray = NDArray[Any]

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: EmbeddingArray | None = None
        self.documents: list[Movie] | None = None
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text: str) -> list:
        if not text or not text.strip():
            raise ValueError("text is empty or contains only whitespace")
        else:
            embedding = self.model.encode([text])[0]
            return embedding

    def build_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        document_strings = []
        for i in range(len(documents)):
            document = documents[i]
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
        top_results: list[SemanticSearchResult] = []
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

def semantic_search(query: str, limit: int) -> str:
    semantic_search = SemanticSearch()
    documents = load_movies()
    semantic_search.load_or_create_embeddings(documents)
    top_results = semantic_search.search(query, limit)
    formatted_results = format_semantic_search_results(top_results, limit)
    print(formatted_results)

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

def semantic_chunk(text: str, chunk_size: int, overlap: int) -> str:
    total_chars = len(text)
    split_text = re.split(r"(?<=[.!?])\s+", text)
    index = 0
    chunks: list[str] = []
    while index + chunk_size < len(split_text):
        chunk = " ".join(split_text[index:index+chunk_size])
        chunks.append(chunk)
        index += chunk_size - overlap
    if index < len(split_text):
        chunk = " ".join(split_text[index:])
        chunks.append(chunk)
    print(f"Semantically chunking {total_chars} characters")
    for i, chunk in enumerate(chunks, 1):
        print(f"{i}. {chunk}")
