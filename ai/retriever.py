
import json
import os
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models" / "embeddinggemma"
VECTOR_DIR = PROJECT_DIR / "vector_store"

INDEX_PATH = VECTOR_DIR / "knowledge.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"

# Hugging Face 上的 EmbeddingGemma 官方模型
HF_MODEL_ID = "google/embeddinggemma-300m"


def get_hf_token():
    """優先從 Streamlit Secrets 取得 Token；本機測試時也支援環境變數。"""
    try:
        token = st.secrets.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass

    return os.environ.get("HF_TOKEN")


class PawSenseRetriever:
    def __init__(self):
        print("正在載入 PawSense Retriever...")

        # 確認向量索引及文件資料存在
        for path in [INDEX_PATH, METADATA_PATH]:
            if not path.exists():
                raise FileNotFoundError(
                    f"找不到必要檔案：{path}"
                )

        # 本機有模型就使用本機模型；
        # 雲端沒有本機模型時，改從 Hugging Face 下載。
        if MODEL_DIR.exists():
            model_source = str(MODEL_DIR)
            hf_token = None
            print("使用本機 EmbeddingGemma 模型...")
        else:
            model_source = HF_MODEL_ID
            hf_token = get_hf_token()

            if not hf_token:
                raise RuntimeError(
                    "找不到 Hugging Face Token。"
                    "請在 Streamlit Secrets 設定 HF_TOKEN。"
                )

            print("從 Hugging Face 載入 EmbeddingGemma 模型...")

        self.model = SentenceTransformer(
            model_source,
            token=hf_token
        )

        # 載入 FAISS 向量索引
        index_bytes = INDEX_PATH.read_bytes()

        self.index = faiss.deserialize_index(
            np.frombuffer(index_bytes, dtype="uint8")
        )

        # 載入文件 metadata
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        # 確認索引數量與文件數量一致
        if self.index.ntotal != len(self.documents):
            raise ValueError(
                "FAISS 索引與 metadata 數量不一致："
                f"索引有 {self.index.ntotal} 筆，"
                f"metadata 有 {len(self.documents)} 筆。"
            )

        print(
            f"PawSense Retriever 載入完成，共有 "
            f"{self.index.ntotal} 筆知識向量。"
        )

    def search(self, question, top_k=3):
        if not question or not question.strip():
            return []

        if self.index.ntotal == 0:
            return []

        # 使用 query prompt 產生查詢向量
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

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            document = self.documents[index]

            results.append({
                "text": document["text"],
                "source": document["source"],
                "score": float(score)
            })

        return results
