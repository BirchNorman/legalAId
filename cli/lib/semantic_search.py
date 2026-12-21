from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Any, TypedDict
from numpy.typing import *
from .search_utils import *
from .keyword_search import *
import os

EmbeddingArray = NDArray[Any]

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: EmbeddingArray | None = None
        self.documents: list[Movie] | None = None
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text: str) -> list:
        clean_text = text.strip()
        if clean_text == "":
            return ValueError("text is empty or contains only whitespace")
        else:
            embeddings = self.model.encode([clean_text])
            return embeddings[0]

    def build_embeddings(self, documents: list[Movie]):
        self.documents = documents
        document_strings = []
        for i in range(len(documents)):
            document = documents[i]
            self.document_map[document["id"]] = document
            document_string = format_document(document)
            document_strings.append(document_string)
        self.embeddings = self.model.encode(document_strings, show_progress_bar=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        document_strings = []
        for i in range(len(documents)):
            document = documents[i]
            self.document_map[document["id"]] = document
            document_string = format_document(document)
            document_strings.append(document_string)
        if os.path.exists(MOVIE_EMBEDDINGS_PATH) is not None:
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> list[SemanticSearchResult]:
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        query_embedding = self.generate_embedding(query)
        similarity_scores = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity_score = cosine_similarity(query_embedding, doc_embedding)
            similarity_scores.append((similarity_score, self.documents[i]))
        similarity_scores.sort(key=similarity_score_key, reverse=True)
        top_results = []
        for i in range(limit):
            result = SemanticSearchResult()
            result["score"] = similarity_scores[i][0]
            result["title"] = similarity_scores[i][1]["title"]
            result["description"] = similarity_scores[i][1]["description"]
            top_results.append(result)
        return top_results

def similarity_score_key(similarity_score: tuple) -> int:
    return similarity_score[0]

def verify_model():
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")

def embed_text(text: str):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    semantic_search = SemanticSearch()
    documents = load_movies()
    semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs: {len(documents)}")
    print(f"Embedding shape: {semantic_search.embeddings.shape[0]} vectors in {semantic_search.embeddings.shape[1]} dimensions")

def embed_query_text(query: str):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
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