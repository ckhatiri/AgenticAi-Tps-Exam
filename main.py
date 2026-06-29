"""Point d'entree du chatbot RAG agentique dedie a l'informatique.

Auteure : Chahrazad Khatiri
Lancement : uv run python main.py
"""
from langchain.messages import HumanMessage

from src.config import CHROMA_DIR
from src.graph import graph


def main() -> None:
    if not CHROMA_DIR.exists():
        print("Vectorstore absent. Executez d'abord : uv run python ingest.py")
        return

    config = {"configurable": {"thread_id": "session-cli"}}
    print("=== Chahrazad Khatiri — Assistant RAG Informatique ===")
    print(
        "Bienvenue ! Interrogez-moi sur la programmation, l'algorithmique, "
        "les reseaux, les bases de donnees ou la cybersecurite."
    )
    print("Tapez 'exit' pour quitter la session.\n")

    while True:
        try:
            user_input = input("Vous : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        result = graph.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        print(f"Assistant : {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
