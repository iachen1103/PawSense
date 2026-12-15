
import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# 取得專案根目錄
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 設定資料夾位置
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge_base"
MODEL_DIR = PROJECT_DIR / "models" / "embeddinggemma"
VECTOR_DIR = PROJECT_DIR / "vector_store"

# 每個文字區塊的最大字元數
CHUNK_SIZE = 1200


def split_document(text, filename):
    """將 Markdown 文件切分成較小的知識區塊。"""

    text = text.replace("\r\n", "\n")
    paragraphs = re.split(r"\n\s*\n", text.strip())

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # 遇到過長段落時，進一步切分
        if len(paragraph) > CHUNK_SIZE:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            for start in range(0, len(paragraph), CHUNK_SIZE):
                part = paragraph[start:start + CHUNK_SIZE]
                chunks.append(part)

            continue

        if len(current_chunk) + len(paragraph) + 2 <= CHUNK_SIZE:
            current_chunk += ("\n\n" if current_chunk else "") + paragraph
        else:
            chunks.append(current_chunk)
            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    # 加上來源檔名，方便日後追蹤資料來源
    results = []

    for chunk in chunks:
        results.append({
            "text": chunk,
            "source": filename
        })

    return results


def main():
    print("開始建立 PawSense 知識庫索引...")

    # 檢查資料夾
    if not KNOWLEDGE_DIR.exists():
        raise FileNotFoundError(f"找不到知識庫資料夾：{KNOWLEDGE_DIR}")

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"找不到 EmbeddingGemma 模型：{MODEL_DIR}")

    # 讀取 Markdown 文件
    documents = []

    md_files = sorted(KNOWLEDGE_DIR.glob("*.md"))

    if not md_files:
        raise FileNotFoundError("knowledge_base 中沒有找到 Markdown 文件。")

    for file_path in md_files:
        content = file_path.read_text(encoding="utf-8")
        documents.extend(split_document(content, file_path.name))
        print(f"已讀取：{file_path.name}")

    print(f"\n總共切分出 {len(documents)} 個知識區塊。")

    # 載入本機 EmbeddingGemma 模型
    print("\n正在載入 EmbeddingGemma...")
    model = SentenceTransformer(str(MODEL_DIR))

    # 將知識區塊轉換成向量
    print("正在將知識內容轉換成向量...")
    texts = [item["text"] for item in documents]

    embeddings = model.encode_document(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    # 建立 FAISS 索引
    print("\n正在建立 FAISS 索引...")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)


    # 儲存索引與對應的文字資料
    print("\n準備儲存知識庫索引...")

    # 重新確認儲存資料夾
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    index_path = VECTOR_DIR / "knowledge.index"
    metadata_path = VECTOR_DIR / "metadata.json"

    print("專案根目錄：", PROJECT_DIR)
    print("儲存資料夾：", VECTOR_DIR.resolve())
    print("資料夾存在：", VECTOR_DIR.is_dir())
    print("索引儲存路徑：", index_path.resolve())

    # 確認資料夾真的存在
    if not VECTOR_DIR.is_dir():
        raise RuntimeError("vector_store 資料夾建立失敗！")

    # 儲存 FAISS 索引
    index_path.write_bytes(
    faiss.serialize_index(index).tobytes()


    print("FAISS 索引儲存完成：", index_path.exists())

    # 儲存文字與來源資訊
    metadata_path.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Metadata 儲存完成：", metadata_path.exists())


    print("\n================================")
    print("PawSense 知識庫索引建立成功！")
    print(f"文件數量：{len(md_files)}")
    print(f"知識區塊：{len(documents)}")
    print(f"向量維度：{dimension}")
    print(f"儲存位置：{VECTOR_DIR}")
    print("================================")


if __name__ == "__main__":
    main()
