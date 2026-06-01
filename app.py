import os
import sys
import time
from typing import List, Dict

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_chain import get_rag_chain
from config import config

st.set_page_config(
    page_title="深度学习理论答疑系统",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = get_rag_chain()
if "index_built" not in st.session_state:
    st.session_state.index_built = False

st.title("🤖 基于 RAG 的深度学习理论答疑系统")
st.caption("结合 DeepSeek 大模型与本地知识库，提供精准的深度学习理论解答")

with st.sidebar:
    st.header("⚙️ 系统设置")

    st.subheader("检索参数")
    top_k = st.slider("检索文档数量 (Top-K)", min_value=1, max_value=20,
                      value=config.RETRIEVAL_TOP_K, help="每次查询从向量库中检索的文档片段数")
    temperature = st.slider("模型温度", min_value=0.0, max_value=1.0,
                            value=config.LLM_TEMPERATURE, step=0.05,
                            help="越低回答越确定，越高回答越有创造性")

    st.subheader("📚 知识库管理")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("构建/更新索引", use_container_width=True):
            with st.spinner("正在索引文档..."):
                start = time.time()
                count = st.session_state.rag_chain.build_index(force_rebuild=False)
                elapsed = time.time() - start
                st.session_state.index_built = True
                st.success(f"索引完成！{count} 个文本块，耗时 {elapsed:.1f}s")
    with col2:
        if st.button("重建索引", use_container_width=True):
            with st.spinner("正在重建索引..."):
                start = time.time()
                count = st.session_state.rag_chain.build_index(force_rebuild=True)
                elapsed = time.time() - start
                st.session_state.index_built = True
                st.success(f"重建完成！{count} 个文本块，耗时 {elapsed:.1f}s")

    uploaded_files = st.file_uploader(
        "上传文档 (PDF/TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        upload_dir = os.path.join(config.DATA_DIR, "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        for uf in uploaded_files:
            save_path = os.path.join(upload_dir, uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())
            st.info(f"已保存: {uf.name}")

        if st.button("将上传文件加入索引", use_container_width=True):
            with st.spinner("正在处理上传文档..."):
                count = st.session_state.rag_chain.build_index()
                st.session_state.index_built = True
                st.success(f"已添加 {count} 个文本块到索引")

    st.divider()
    st.subheader("📊 系统状态")
    try:
        stats = st.session_state.rag_chain.get_stats()
        st.metric("向量总数", stats["vector_db"]["total_vectors"])
        st.metric("检索数量", stats["top_k"])
        st.caption(f"模型: {stats['model']}")
        st.caption(f"嵌入模型: {stats['embedding_model']}")
    except Exception:
        st.warning("向量库未初始化，请先构建索引")

    st.divider()
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("请输入你的深度学习问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在检索并生成回答..."):
            message_placeholder = st.empty()
            full_response = ""

            try:
                if not st.session_state.index_built:
                    try:
                        st.session_state.rag_chain.build_index(force_rebuild=False)
                        st.session_state.index_built = True
                    except Exception:
                        pass

                result = st.session_state.rag_chain.query(
                    question=prompt,
                    chat_history=st.session_state.chat_history,
                    top_k=top_k,
                )
                full_response = result["answer"]

                message_placeholder.markdown(full_response)

                with st.expander("📖 参考来源"):
                    for i, src in enumerate(result.get("sources", []), 1):
                        st.markdown(f"**{i}. {src['file_name']}** (相关度: {src['score']})")
                        st.text(src["snippet"] + "...")
                        st.divider()

            except Exception as e:
                full_response = f"⚠️ 出错: {str(e)}"
                message_placeholder.error(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    st.session_state.chat_history.append({"role": "assistant", "content": full_response})
