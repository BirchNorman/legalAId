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

    semantic_search_parser = subparsers.add_parser("search", help="Search for docs using semantic search")
    semantic_search_parser.add_argument("query", type=str, help="Search query")
    semantic_search_parser.add_argument("--limit", type=int, default=5, help="Number of docs to return")

    chunk_parser = subparsers.add_parser("chunk", help="Chunk provided text")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Number of words to chunk")
    chunk_parser.add_argument("--overlap", type=int, default=0, help="Number of words to overlap")

    semantic_chunk_parser = subparsers.add_parser("semantic-chunk", help="Semantically chunk provided text")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to semantically chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, default=4, help="Maximum number of sentences to semantically chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Number of sentences to overlap")

    subparsers.add_parser("embed-chunks", help="Generate chunk embedding")

    search_chunked_parser = subparsers.add_parser("search-chunked", help="Search for docs using semantically chunked text")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="Number of docs to return")
    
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
            semantic_search_print(args.query, args.limit)
        case "chunk":
            chunk(args.text, args.chunk_size, args.overlap)
        case "semantic-chunk":
            semantic_chunk_print(args.text, args.max_chunk_size, args.overlap)
        case "embed-chunks":
            embed_chunks_print()
        case "search-chunked":
            search_chunked(args.query, args.limit)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()