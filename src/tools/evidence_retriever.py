from typing import List, Dict, Any
import torch

from langchain.tools import BaseTool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

VECTORSTORE_DIR = "src/knowledge_base/vectorstore"
EMBEDDING_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"


def retrieve_chunks(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """Low-Level retrieval function"""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        persist_directory=str(VECTORSTORE_DIR), embedding_function=embeddings
    )
    docs = vectorstore.similarity_search(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown").replace(".pdf", ""),
        }
        for doc in docs
    ]


class EvidenceRetrieverTool(BaseTool):
    name: str = "EvidenceRetriever"
    description: str = (
        "Use this tool to retrieve up-to-date medical guidelines and research evidence related to diagnosis, symptoms, or lab findings. Input should be a clear clinical question."
    )

    def _run(self, query: str) -> str:
        results = retrieve_chunks(query, k=3)
        formatted = "\n\n".join(
            f"[Source: {r['source']}]\n{r['content']}" for r in results
        )
        return formatted

    async def _arun(self, query: str) -> str:
        raise NotImplementedError("Async not supported.")
