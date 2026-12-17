import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()