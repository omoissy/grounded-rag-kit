"""grounded-rag-kit: cited answers over your own documents, with an abstain-and-review guardrail."""

from grounded_rag.config import Config
from grounded_rag.pipeline import RAG, Answer, Citation

__all__ = ["RAG", "Answer", "Citation", "Config"]
__version__ = "0.1.0"
