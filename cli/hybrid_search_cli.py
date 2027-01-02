import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from lib.hybrid_search import *

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_subparser = subparsers.add_parser("normalize", help="Print the normalized values of scores")
    normalize_subparser.add_argument("scores", nargs="+", type=float, help="Scores to normalize")

    weighted_search_subparser = subparsers.add_parser("weighted-search", help="Perform weighted search on query text")
    weighted_search_subparser.add_argument("query", type=str, help="Query text to perform weighted search on")
    weighted_search_subparser.add_argument("--alpha", type=float, default=0.5, help="Dynamically control score weighting")
    weighted_search_subparser.add_argument("--limit", type=int, default=5, help="Number of docs to return")

    rrf_parser = subparsers.add_parser("rrf-search", help="Search docs using Reciprocal Rank Fusion")
    rrf_parser.add_argument("query", type=str, help="Query text to perform Reciprocal Rank Fusion search on")
    rrf_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_parser.add_argument("--k", type=str, default=60, help="Weight given to high vs. low ranked results")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Number of docs to return")
    rrf_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch"], help="Rerank the docs using an LLM")
    
    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalize(args.scores)
        case "weighted-search":
            weighted_search(args.query, args.alpha, args.limit)
        case "rrf-search":
            rrf_search(args.query, args.enhance, args.rerank_method, args.k, args.limit)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()