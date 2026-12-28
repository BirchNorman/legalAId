import os

from .keyword_search import *
from .semantic_search import *
from .hybrid_search import *

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch() #
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[SearchResult]:
        self.idx.load()
        results = self.idx.bm25_search(query, limit)
        return results

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[tuple[int, DocInfoScores]]:
        keyword_search_results = self._bm25_search(query, limit*500)
        semantic_search_results = self.semantic_search.search_chunks(query, limit*500)
        normalized_keyword_scores = normalize([result["score"] for result in keyword_search_results])
        normalized_semantic_scores = normalize([result ["score"] for result in semantic_search_results])
        for i, normalized_keyword_score in enumerate(normalized_keyword_scores):
            keyword_search_results[i]["score"] = normalized_keyword_score
        for i, normalized_semantic_score in enumerate(normalized_semantic_scores):
            semantic_search_results[i]["score"] = normalized_semantic_score
        ids_to_doc_info: dict[int, DocInfoScores] = {}
        for result in keyword_search_results:
            keyword_score = result["score"]
            doc_id = result["id"]
            hybrid_score = hybridize(keyword_score, 0, alpha)
            doc_info: DocInfoScores = {
                "document": self.idx.docmap[doc_id],
                "keyword_score": keyword_score,
                "semantic_score": 0,
                "hybrid_score": hybrid_score
            }
            ids_to_doc_info[doc_id] = doc_info 
        for result in semantic_search_results:
            doc_id = result["id"]
            keyword_score = 0
            if doc_id in ids_to_doc_info:
                keyword_score = ids_to_doc_info[doc_id]["keyword_score"]
            hybrid_score = hybridize(keyword_score, result["score"], alpha)
            doc_info: DocInfoScores = {
                "document": self.idx.docmap[doc_id],
                "keyword_score": keyword_score,
                "semantic_score": result["score"],
                "hybrid_score": hybrid_score
            }
            ids_to_doc_info[doc_id] = doc_info
        return sorted(ids_to_doc_info.items(), key=lambda item: item[1]["hybrid_score"], reverse=True)[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[tuple[int, DocInfoRanks]]:
        keyword_search_results = self._bm25_search(query, limit*500)
        semantic_search_results = self.semantic_search.search_chunks(query, limit*500)
        ids_to_doc_info: dict[int, DocInfoRanks] = {}
        for rank, result in enumerate(keyword_search_results, 1):
            doc_id = result["id"]
            doc_info: DocInfoRanks = {
                "document": self.idx.docmap[doc_id],
                "keyword_rank": rank,
                "semantic_rank": 0,
                "rrf_score": 1 / (k + rank)
            }
            ids_to_doc_info[doc_id] = doc_info
        for rank, result in enumerate(semantic_search_results, 1):
            doc_id = result["id"]
            keyword_rank = 0
            rrf_addition = 0
            if doc_id in ids_to_doc_info:
                keyword_rank = ids_to_doc_info[doc_id]["keyword_rank"]
                rrf_addition = ids_to_doc_info[doc_id]["rrf_score"]
            doc_info: DocInfoRanks = {
                "document": self.idx.docmap[doc_id],
                "keyword_rank": keyword_rank,
                "semantic_rank": rank,
                "rrf_score": (1 / (k + rank)) + rrf_addition
            }
            ids_to_doc_info[doc_id] = doc_info
        results = sorted(ids_to_doc_info.items(), key=lambda item: item[1]["rrf_score"], reverse=True)[:limit]
        return results
        
def normalize(scores: list[float]) -> list[str]:
    normalized_scores = []
    if not scores:
        return normalized_scores
    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
        for _ in range(len(scores)):
            return [1.0] * len(scores)
    for score in scores:
        normalized_scores.append((score - min_score) / (max_score - min_score))
    return normalized_scores

def hybridize(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def weighted_search(query: str, alpha: float, limit: int = 5) -> list[dict]:
    documents = load_movies()
    hybrid_search = HybridSearch(documents)
    results = hybrid_search.weighted_search(query, alpha, limit)
    for i, result in enumerate(results, 1):
        print(f"{i}. {result[1]["document"]["title"]}")
        print(f"  Hybrid Score: {result[1]["hybrid_score"]:.4f}")
        print(f"  BM25: {result[1]["keyword_score"]:.4f}, Semantic: {result[1]["semantic_score"]:.4f}")
        print(f"  {result[1]["document"]["description"][:100]}")

def rrf_search(query: str, k: int, limit: int = 10) -> list[dict]:
    documents = load_movies()
    hybrid_search = HybridSearch(documents)
    results = hybrid_search.rrf_search(query, k, limit)
    print(results[:5])
    for i, result in enumerate(results, 1):
            print(f"{i}. {result[1]["document"]["title"]}")
            print(f"  RRF Score: {result[1]["rrf_score"]:.3f}")
            print(f"  BM25 Rank: {result[1]["keyword_rank"]}, Semantic Rank: {result[1]["semantic_rank"]}")
            print(f"  {result[1]["document"]["description"][:100]}")
