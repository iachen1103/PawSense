
import json
from pathlib import Path

import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "embeddinggemma"
MODEL_ID = "google/embeddinggemma-300m"

VECTOR_DIR = PROJECT_DIR / "vector_store"
INDEX_PATH = VECTOR_DIR / "knowledge.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"


def load_embedding_model():
    """本機使用已下載模型；雲端則從 Hugging Face 載入。"""

    if MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        print("使用本機 EmbeddingGemma 模型")
        return SentenceTransformer(str(MODEL_DIR))

    print("從 Hugging Face 載入 EmbeddingGemma 模型")

    hf_token = st.secrets.get("HF_TOKEN", None)

    return SentenceTransformer(
        MODEL_ID,
        token=hf_token
    )


class PawSenseRetriever:

    def __init__(self):
        print("正在載入 PawSense Retriever...")

        for path in [INDEX_PATH, METADATA_PATH]:
            if not path.exists():
                raise FileNotFoundError(
                    f"找不到必要檔案：{path}"
                )

        self.model = load_embedding_model()

        index_bytes = INDEX_PATH.read_bytes()

        self.index = faiss.deserialize_index(
            np.frombuffer(index_bytes, dtype="uint8")
        )

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        if self.index.ntotal != len(self.documents):
            raise ValueError(
                "FAISS 索引數量與 metadata 文件數量不一致。"
            )

        print("PawSense Retriever 載入完成！")

    def search(self, question, top_k=3):

        if not question or not question.strip():
            return []

        query_embedding = self.model.encode_query(
            question,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            [query_embedding],
            dtype="float32"
        )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            document = self.documents[idx]

            results.append({
                "text": document["text"],
                "source": document["source"],
                "score": float(score)
            })

        return results
