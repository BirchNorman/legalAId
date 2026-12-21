import argparse

from lib.semantic_search import *


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Print the model information")

    embed_text_parser = subparsers.add_parser("embed-text", help="Embed provided text")
    embed_text_parser.add_argument("text", type=str, help="Text to embed")

    subparsers.add_parser("verify-embeddings", help="Print doc count and embedding shape")

    embed_query_parser = subparsers.add_parser("embed-query", help="Embed provided query")
    embed_query_parser.add_argument("query", type=str, help="Query to embed")

    semantic_search_parser = subparsers.add_parser("search", help="Returns limit semantic search results")
    semantic_search_parser.add_argument("query", type=str, help="Query to perform a semantic search on")
    semantic_search_parser.add_argument("--limit", type=int, default=5, help="Optional limit, default 5")
                          
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case "embed-query":
            embed_query_text(args.query)
        case "search":
            semantic_search(args.query, args.limit)
        case _:
            parser.print_help()
    

if __name__ == "__main__":
    main()