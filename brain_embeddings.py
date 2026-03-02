"""Embedding generation using sentence-transformers for semantic search."""

import sys
import os
from typing import List, Optional
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers is required. Install with: pip install sentence-transformers"
    )


class EmbeddingGenerator:
    """Manages embedding model and generates embeddings for text."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        """Initialize embedding generator.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first access.

        Returns:
            Loaded SentenceTransformer model
        """
        if self._model is None:
            print(f"Loading embedding model: {self.model_name}", file=sys.stderr, flush=True)
            print("(First run will download ~90MB from HuggingFace)", file=sys.stderr, flush=True)
            # Suppress stdout/stderr output from transformers/HuggingFace during model load.
            # Newer transformers versions print LOAD REPORT to stderr; MCP stdio transport
            # requires stdout to be exclusively JSON-RPC so both must be silenced.
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = open(os.devnull, 'w')
            sys.stderr = open(os.devnull, 'w')
            try:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            finally:
                sys.stdout.close()
                sys.stderr.close()
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            print("Model loaded successfully!", file=sys.stderr, flush=True)
        return self._model

    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            384-dimensional embedding vector as numpy array
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding

    def batch_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of input texts to embed

        Returns:
            List of 384-dimensional embedding vectors
        """
        if not texts:
            return []

        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("All texts are empty")

        embeddings = self.model.encode(valid_texts, convert_to_numpy=True, show_progress_bar=len(valid_texts) > 10)
        return [emb for emb in embeddings]

    def get_embedding_dim(self) -> int:
        """Get the dimensionality of embeddings.

        Returns:
            Embedding dimension (384 for all-MiniLM-L6-v2)
        """
        return self.model.get_sentence_embedding_dimension()
