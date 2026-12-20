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
        self.embeddings = self.model.encode(document_strings, show_progress_bar=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        if os.path.exists(MOVIE_EMBEDDINGS_PATH) is not None:
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)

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

def embed_query_text(query):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")