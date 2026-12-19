import argparse

from lib.semantic_search import *


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Print the model information")

    embed_text_parser = subparsers.add_parser("embed-text", help="Embed provided text")
    embed_text_parser.add_argument("text", type=str, help="Text that is embedded")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case _:
            parser.print_help()
    

if __name__ == "__main__":
    main()