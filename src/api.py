import os
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.rag_chain import get_rag_chain
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="DL-RAG-QA API",
    description="基于RAG的深度学习理论答疑系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(config.DATA_DIR, "uploads")


class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    top_k: Optional[int] = Field(None, description="检索文档数量")
    chat_history: Optional[List[dict]] = Field(None, description="对话历史")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]


class StatusResponse(BaseModel):
    status: str
    stats: dict
    timestamp: str


@app.on_event("startup")
async def startup_event():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    logger.info("DL-RAG-QA API 启动完成")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/status", response_model=StatusResponse)
async def system_status():
    rag = get_rag_chain()
    return StatusResponse(
        status="running",
        stats=rag.get_stats(),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    saved_files = []
    for file in files:
        if not file.filename:
            continue
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".txt"]:
            raise HTTPException(400, f"不支持的文件格式: {ext}，仅支持 PDF 和 TXT")

        save_path = os.path.join(UPLOAD_DIR, file.filename)
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)
        saved_files.append({"filename": file.filename, "path": save_path})
        logger.info(f"文件上传成功: {file.filename}")

    return {"message": f"已上传 {len(saved_files)} 个文件", "files": saved_files}


@app.post("/documents/index")
async def index_documents(force_rebuild: bool = Query(False)):
    rag = get_rag_chain()
    count = rag.build_index(force_rebuild=force_rebuild)
    return {"message": "索引构建完成", "chunks_indexed": count}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    rag = get_rag_chain()
    try:
        result = rag.query(
            question=request.question,
            chat_history=request.chat_history,
            top_k=request.top_k,
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"查询失败: {e}")
        raise HTTPException(500, f"查询处理失败: {str(e)}")


def run_api():
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)


if __name__ == "__main__":
    run_api()
