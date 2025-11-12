import torch
import logging
from pathlib import Path
from typing import List

# PDF Parsing
try:
    import pdfplumber

    PDFPARSER = "pdfplumber"
except ImportError:
    from PyPDF2 import PdfReader

    PDFPARSER = "pypdf2"

# LangChain & Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
PAPERS_DIR = Path("data/medical_papers")
VECTORSTORE_DIR = Path("src/knowledge_base/vectorstore")
EMBEDDING_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file"""
    text = ""
    try:
        if PDFPARSER == "pdfplumber":
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        else:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        logger.warning(f"Failed to parse {pdf_path.name}: {e}")
    return text


def load_and_split_documents(
    papers_dir: Path, chunk_size: int = 500, chunk_overlap: int = 50
) -> List:
    """Load all PDFs in directory, extract text, and split into chunks."""

    docs = []

    for pdf_file in papers_dir.glob("*.pdf"):
        logger.info(f"Processing {pdf_file.name}...")
        text = extract_text_from_pdf(pdf_file)
        if not text.strip():
            logger.warning(f"No text extracted from {pdf_file.name}")
            continue

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)

        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) > 20:  # Skip tiny chunks
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"source": pdf_file.name, "chunk_id": i},
                    )
                )
    logger.info(f"Created {len(docs)} chunks from PDFs.")
    return docs


def create_vectorstore(docs: List, persist_directory: Path):
    """Embed documents and persist ChromaDB vectorstore"""
    # Use medical-aware embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("Embedding documents and building vectorstore...")
    vectorstore = Chroma.from_documents(
        documents=docs, embedding=embeddings, persist_directory=str(persist_directory)
    )
    vectorstore.persist()
    logger.info(f"Vectorstore saved to {persist_directory}")


if __name__ == "__main__":
    # Ensure output dir exists
    VECTORSTORE_DIR.mkdir(parents=False, exist_ok=True)

    # Load and split
    documents = load_and_split_documents(papers_dir=PAPERS_DIR)

    if not documents:
        raise ValueError("No documents were loaded. Check your PDFs and parser.")

    # Embed and store
    create_vectorstore(documents, VECTORSTORE_DIR)
