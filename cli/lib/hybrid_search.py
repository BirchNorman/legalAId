import os
import time
import openai

from .keyword_search import *
from .semantic_search import *
from .hybrid_search import *
from .prompt_dict import *

from dotenv import load_dotenv
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()
api_key = os.environ.get("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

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

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> dict[int, DocInfo]:
        keyword_search_results = self._bm25_search(query, limit*500)
        semantic_search_results = self.semantic_search.search_chunks(query, limit*500)
        normalized_keyword_scores = normalize([result["score"] for result in keyword_search_results])
        normalized_semantic_scores = normalize([result ["score"] for result in semantic_search_results])
        for i, normalized_keyword_score in enumerate(normalized_keyword_scores):
            keyword_search_results[i]["score"] = normalized_keyword_score
        for i, normalized_semantic_score in enumerate(normalized_semantic_scores):
            semantic_search_results[i]["score"] = normalized_semantic_score
        ids_to_doc_info: dict[int, DocInfo] = {}
        for result in keyword_search_results:
            keyword_score = result["score"]
            doc_id = result["id"]
            hybrid_score = hybridize(keyword_score, 0, alpha)
            doc_info: DocInfo = {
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
            doc_info: DocInfo = {
                "document": self.idx.docmap[doc_id],
                "keyword_score": keyword_score,
                "semantic_score": result["score"],
                "hybrid_score": hybrid_score
            }
            ids_to_doc_info[doc_id] = doc_info
        return dict(sorted(ids_to_doc_info.items(), key=lambda item: item[1]["hybrid_score"], reverse=True)[:limit])

    def rrf_search(self, query: str, k: int, limit: int = 10) -> dict[int, DocInfo]:
        keyword_search_results = self._bm25_search(query, limit*500)
        semantic_search_results = self.semantic_search.search_chunks(query, limit*500)
        ids_to_doc_info: dict[int, DocInfo] = {}
        for rank, result in enumerate(keyword_search_results, 1):
            doc_id = result["id"]
            doc_info: DocInfo = {
                "document": self.idx.docmap[doc_id],
                "keyword_rank": rank,
                "semantic_rank": 0,
                "rrf_score": 1 / (k + rank),
                "rerank_score": 0
            }
            ids_to_doc_info[doc_id] = doc_info
        for rank, result in enumerate(semantic_search_results, 1):
            doc_id = result["id"]
            keyword_rank = 0
            rrf_addition = 0
            if doc_id in ids_to_doc_info:
                keyword_rank = ids_to_doc_info[doc_id]["keyword_rank"]
                rrf_addition = ids_to_doc_info[doc_id]["rrf_score"]
            doc_info: DocInfo = {
                "document": self.idx.docmap[doc_id],
                "keyword_rank": keyword_rank,
                "semantic_rank": rank,
                "rrf_score": (1 / (k + rank)) + rrf_addition,
                "rerank_score": 0
            }
            ids_to_doc_info[doc_id] = doc_info
        results = dict(sorted(ids_to_doc_info.items(), key=lambda item: item[1]["rrf_score"], reverse=True)[:limit])
        return results
        
def normalize(scores: list[float]) -> list[float]:
    normalized_scores = []
    if not scores:
        return normalized_scores
    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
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
    for i, (_, doc_info) in enumerate(results.items(), 1):
        print(f"{i}. {doc_info['document']['title']}")
        print(f"  Hybrid Score: {doc_info['hybrid_score']:.4f}")
        print(f"  BM25: {doc_info['keyword_score']:.4f}, Semantic: {doc_info['semantic_score']:.4f}")
        print(f"  {doc_info['document']['description'][:100]}")
    return results

def rrf_search(query: str, enhance: str, rerank_method: str | None, k: int = 60, limit: int = DEFAULT_SEARCH_LIMIT) -> RRFSearchCommandResult:
    documents = load_movies()
    hybrid_search = HybridSearch(documents)
    original_query = query
    original_limit = limit
    enhanced_query = None
    reverse=True
    if rerank_method: 
        limit = limit * 5
        if rerank_method == "batch" :
            reverse=False
    if enhance:
        enhanced_query = enhance_query(query, enhance)
        query = enhanced_query
        print(f"Enhanced query ({enhance}): '{original_query}' -> '{enhanced_query}'\n")
    results = hybrid_search.rrf_search(query, k, limit)
    if rerank_method:
        print(f"Re-ranking top {limit} results using {rerank_method} method...")
        print(f"Reciprocal Rank Fusion Results for '{query}' (k={k}):")
        if rerank_method == "batch":
            doc_list = [results[r]["document"] for r in results]
            id_ranks = batch_rerank(query, doc_list)
            for i, id in enumerate(id_ranks):
                results[id]["rerank_score"] = i
        if rerank_method == "individual":
            for (_, doc_info) in results.items():
                doc_info["rerank_score"] = rerank(query, doc_info["document"])
                time.sleep(3)
    results = dict(sorted(results.items(), key=lambda item: item[1]["rerank_score"], reverse=reverse)[:original_limit])
    for i, (_, doc_info) in enumerate(results.items(), 1):
            print(f"{i}. {doc_info['document']['title']}")
            print(f"  Re-rank Score: {doc_info['rerank_score']}")
            print(f"  RRF Score: {doc_info['rrf_score']:.3f}")
            print(f"  BM25 Rank: {doc_info['keyword_rank']}, Semantic Rank: {doc_info['semantic_rank']}")
            print(f"  {doc_info['document']['description'][:100]}\n")
    return {"original_query": original_query, "enhanced_query": enhanced_query, "query": query, "k": k, "results": results}

def enhance_query(query: str, enhance_method: str) -> str:
    model = "openrouter/free"
    messages: list[ChatCompletionMessageParam] = []
    messages.append({"role": "user", "content": f"{METHOD_TO_PROMPT_DICT[enhance_method]} User query: {query}"})
    response = client.chat.completions.create(model=model, messages=messages)
    enhanced_query = response.choices[0].message.content
    match enhance_method:
        case "spell" | "rewrite":
            return enhanced_query
        case "expand":
            return query + enhanced_query
        case _:
            return enhanced_query

def rerank(query: str, doc: str) -> str:
    model = "openrouter/free"
    messages: list[ChatCompletionMessageParam] = []
    content = f"""Rate how well this movie matches the search query.

    Query: "{query}"
    Movie: {doc.get("title", "")} - {doc.get("description", "")}

    Consider:
    - Direct relevance to query
    - User intent (what they're looking for)
    - Content appropriateness

    Rate 0-10 (10 = perfect match).
    Output ONLY the number in your response, no other text or explanation.

    Score:"""

    messages.append({"role": "user", "content": content})
    try: 
        response = client.chat.completions.create(model=model, messages=messages, timeout=30)
    except openai.RateLimitError:
        return 0.0
    reranked = response.choices[0].message.content
    return reranked

def batch_rerank(query: str, doc_list_str: list[str]) -> list[str]:
    model = "openrouter/free"
    messages: list[ChatCompletionMessageParam] = []
    content = f"""Rank the movies listed below by relevance to the following search query.

    Query: "{query}"

    Movies:
    {doc_list_str}

    Return the movie IDs in order of relevance, best match first.

    Your response must be a raw JSON array of integers.
    Do not wrap the JSON in Markdown. Do not use a ```json code block.
    Do not include any explanatory text.

    For example:
    [75, 12, 34, 2, 1]

    Ranking:"""

    messages.append({"role": "user", "content": content})
    try: 
        response = client.chat.completions.create(model=model, messages=messages, timeout=30)
    except openai.RateLimitError:
        return 0.0
    batch_reranked = json.loads(response.choices[0].message.content)
    return batch_reranked