"""Charge et indexe les documents PDF depuis data/informatique_docs/ puis
persiste le vectorstore Chroma sur disque.

Auteure : Chahrazad Khatiri
A lancer une premiere fois, puis apres chaque modification du corpus :
    uv run python ingest.py
"""
from src.vectorstore import build_vectorstore


def main() -> None:
    vectorstore = build_vectorstore()
    count = vectorstore._collection.count()
    print(f"Vectorstore genere et persiste dans data/chroma_db/ : {count} chunks indexes.")


if __name__ == "__main__":
    main()
