import re
import os
import uuid
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, PDFPlumberLoader
from langchain_core.documents import Document

from config import config


@dataclass
class DocumentMeta:
    source: str
    file_name: str
    file_type: str
    page: int = 0
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))


def clean_text(text: str) -> str:
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'([。！？；])\s*\n\s*', r'\1\n', text)
    text = re.sub(r'([^。！？；\n])\n([^。！？；\n])', r'\1\2', text)
    text = text.strip()
    return text


def load_pdf(file_path: str) -> List[Document]:
    docs = []
    file_name = os.path.basename(file_path)

    try:
        loader = PyPDFLoader(file_path)
        raw_docs = loader.load()
    except Exception:
        loader = PDFPlumberLoader(file_path)
        raw_docs = loader.load()

    for doc in raw_docs:
        cleaned = clean_text(doc.page_content)
        if len(cleaned) < 10:
            continue
        meta = DocumentMeta(
            source=file_path,
            file_name=file_name,
            file_type="pdf",
            page=doc.metadata.get("page", 0),
        )
        docs.append(Document(page_content=cleaned, metadata=vars(meta)))
    return docs


def load_txt(file_path: str) -> List[Document]:
    loader = TextLoader(file_path, encoding="utf-8")
    raw_docs = loader.load()
    docs = []
    file_name = os.path.basename(file_path)
    for doc in raw_docs:
        cleaned = clean_text(doc.page_content)
        if len(cleaned) < 10:
            continue
        meta = DocumentMeta(source=file_path, file_name=file_name, file_type="txt")
        docs.append(Document(page_content=cleaned, metadata=vars(meta)))
    return docs


def load_documents(data_dir: Optional[str] = None) -> List[Document]:
    if data_dir is None:
        data_dir = config.DATA_DIR

    all_docs: List[Document] = []
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"[警告] data 目录不存在: {data_dir}")
        return all_docs

    pdf_files = list(data_path.rglob("*.pdf"))
    txt_files = list(data_path.rglob("*.txt"))

    for pdf_path in pdf_files:
        try:
            docs = load_pdf(str(pdf_path))
            all_docs.extend(docs)
            print(f"[加载] PDF: {pdf_path.name} -> {len(docs)} 页")
        except Exception as e:
            print(f"[错误] 加载 PDF 失败 {pdf_path.name}: {e}")

    for txt_path in txt_files:
        try:
            docs = load_txt(str(txt_path))
            all_docs.extend(docs)
            print(f"[加载] TXT: {txt_path.name} -> {len(docs)} 个文档")
        except Exception as e:
            print(f"[错误] 加载 TXT 失败 {txt_path.name}: {e}")

    print(f"[总计] 加载 {len(all_docs)} 个原始文档")
    return all_docs


def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = config.CHUNK_OVERLAP

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"[分块] {len(documents)} 个文档 -> {len(chunks)} 个文本块")
    return chunks


def get_document_chunks(data_dir: Optional[str] = None) -> List[Document]:
    documents = load_documents(data_dir)
    if not documents:
        return []
    return split_documents(documents)
