import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import config


_embedding_model: Optional[HuggingFaceEmbeddings] = None
_vector_store: Optional[Chroma] = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    if _embedding_model is None:
        model_kwargs = {}
        if config.EMBEDDING_DEVICE == "cuda":
            model_kwargs = {"device": "cuda"}

        encode_kwargs = {"normalize_embeddings": True}

        _embedding_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
        print(f"[嵌入模型] 加载 {config.EMBEDDING_MODEL} on {config.EMBEDDING_DEVICE}")
    return _embedding_model


def get_vector_store(
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> Chroma:
    global _vector_store

    if persist_dir is None:
        persist_dir = config.CHROMA_PERSIST_DIR
    if collection_name is None:
        collection_name = config.CHROMA_COLLECTION

    if _vector_store is None:
        os.makedirs(persist_dir, exist_ok=True)
        embeddings = get_embedding_model()
        _vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        print(f"[向量库] 初始化 Chroma: {collection_name} @ {persist_dir}")
    return _vector_store


def add_documents(
    documents: List[Document],
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> int:
    if not documents:
        print("[向量库] 没有文档需要添加")
        return 0

    vector_store = get_vector_store(persist_dir, collection_name)
    existing_count = vector_store._collection.count()

    new_docs = []
    for i, doc in enumerate(documents):
        doc.metadata["chunk_id"] = f"chunk_{existing_count + i}"
        new_docs.append(doc)

    batch_size = 50
    total_added = 0
    for i in range(0, len(new_docs), batch_size):
        batch = new_docs[i : i + batch_size]
        ids = [doc.metadata.get("chunk_id", f"chunk_{existing_count + i + j}")
               for j, doc in enumerate(batch)]
        vector_store.add_documents(batch, ids=ids)
        total_added += len(batch)

    print(f"[向量库] 新增 {total_added} 条向量，当前总数: {vector_store._collection.count()}")
    return total_added


def rebuild_vector_store(
    documents: List[Document],
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> int:
    global _vector_store

    if persist_dir is None:
        persist_dir = config.CHROMA_PERSIST_DIR
    if collection_name is None:
        collection_name = config.CHROMA_COLLECTION

    if _vector_store is not None:
        try:
            _vector_store.delete_collection()
        except Exception as e:
            print(f"[向量库] 删除集合失败: {e}")

    _vector_store = None

    if os.path.exists(persist_dir):
        import time
        for _ in range(5):
            try:
                import shutil
                shutil.rmtree(persist_dir)
                break
            except PermissionError:
                time.sleep(1)

    return add_documents(documents, persist_dir, collection_name)


def get_collection_stats() -> dict:
    vector_store = get_vector_store()
    count = vector_store._collection.count()
    return {"total_vectors": count, "collection": config.CHROMA_COLLECTION}


def reset_vector_store():
    global _vector_store
    _vector_store = None
