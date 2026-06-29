from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    PDF_DIR,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_vectorstore() -> Chroma:
    """Charge les PDF depuis data/informatique_docs/, les decoupe en chunks
    et construit le vectorstore Chroma persiste dans data/chroma_db/."""
    documents = []
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        documents.extend(PyPDFLoader(str(pdf_path)).load())

    if not documents:
        raise FileNotFoundError(
            f"Aucun fichier PDF dans {PDF_DIR}. Executez d'abord download_pdfs.py."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    chunks = splitter.split_documents(documents)

    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )


def get_vectorstore() -> Chroma:
    """Ouvre et renvoie le vectorstore Chroma deja persiste sur disque."""
    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        raise FileNotFoundError(
            f"Vectorstore absent dans {CHROMA_DIR}. Executez d'abord : uv run python ingest.py"
        )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )
