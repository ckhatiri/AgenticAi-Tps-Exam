"""Genere la representation visuelle du graphe LangGraph en format Mermaid (.mmd)
et en image PNG (.png).

Auteure : Chahrazad Khatiri
Lancement : uv run python generate_graph.py
"""
from pathlib import Path

from src.graph import graph

BASE_DIR = Path(__file__).resolve().parent
MERMAID_PATH = BASE_DIR / "graph.mmd"
PNG_PATH = BASE_DIR / "graph.png"


def main() -> None:
    mermaid_source = graph.get_graph().draw_mermaid()
    MERMAID_PATH.write_text(mermaid_source, encoding="utf-8")
    print(f"Diagramme Mermaid enregistre dans {MERMAID_PATH}")

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        PNG_PATH.write_bytes(png_bytes)
        print(f"Image PNG du graphe enregistree dans {PNG_PATH}")
    except Exception as exc:
        print(f"Generation du PNG impossible ({exc}). Visualisez {MERMAID_PATH} sur https://mermaid.live")


if __name__ == "__main__":
    main()
