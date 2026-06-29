from langchain_ollama import ChatOllama

from src.config import LLM_MODEL_NAME


def get_llm() -> ChatOllama:
    """Cree et renvoie l'instance du modele Ollama local servant au raisonnement,
    a l'evaluation de pertinence et a la reformulation des requetes."""
    return ChatOllama(model=LLM_MODEL_NAME, temperature=0)
