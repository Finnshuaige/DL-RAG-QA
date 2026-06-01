import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from src.rag_chain import get_rag_chain


def mode_build(force: bool = False):
    print("=" * 50)
    print("  DL-RAG-QA - 构建索引模式")
    print("=" * 50)
    rag = get_rag_chain()
    count = rag.build_index(force_rebuild=force)
    print(f"\n索引构建完成，共 {count} 个文本块")


def mode_query(question: str):
    print("=" * 50)
    print("  DL-RAG-QA - 单次查询模式")
    print("=" * 50)
    rag = get_rag_chain()
    result = rag.query(question)
    print(f"\n❓ 问题: {result['question']}")
    print(f"\n🤖 回答:\n{result['answer']}")
    if result.get("sources"):
        print(f"\n📖 参考来源 ({len(result['sources'])} 条):")
        for i, src in enumerate(result["sources"], 1):
            page_info = f" (第{src['page'] + 1}页)" if src.get("page") is not None else ""
            print(f"  {i}. {src['file_name']}{page_info} (相关度: {src['score']})")


def mode_api():
    from src.api import run_api
    print("=" * 50)
    print("  DL-RAG-QA - API 服务模式")
    print(f"  地址: http://{config.API_HOST}:{config.API_PORT}")
    print(f"  文档: http://{config.API_HOST}:{config.API_PORT}/docs")
    print("=" * 50)
    run_api()


def mode_evaluate():
    """启动 Ragas 自动化评测流水线"""
    from scripts.evaluate import run_evaluation
    run_evaluation()


def mode_streamlit():
    import subprocess
    print("=" * 50)
    print("  DL-RAG-QA - Streamlit 界面模式")
    print(f"  地址: http://localhost:{config.STREAMLIT_PORT}")
    print("=" * 50)
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.port", str(config.STREAMLIT_PORT),
        "--server.address", "127.0.0.1",
    ])


def main():
    parser = argparse.ArgumentParser(
        description="DL-RAG-QA: 基于RAG的深度学习理论答疑系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py build              # 构建/更新文档索引
  python main.py build --rebuild    # 强制重建索引
  python main.py query "什么是反向传播？"  # 单次查询
  python main.py api                # 启动 FastAPI 服务
  python main.py evaluate           # 运行 Ragas 自动化评测
  python main.py app                # 启动 Streamlit 界面
        """,
    )
    parser.add_argument("mode", nargs="?", default="app",
                        choices=["build", "query", "api", "evaluate", "app"],
                        help="运行模式 (默认: app)")
    parser.add_argument("question", nargs="?", default="",
                        help="查询问题 (仅 query 模式)")
    parser.add_argument("--rebuild", action="store_true",
                        help="强制重建索引 (仅 build 模式)")

    args = parser.parse_args()

    if args.mode == "build":
        mode_build(force=args.rebuild)
    elif args.mode == "query":
        if not args.question:
            print("请输入查询问题，如: python main.py query \"什么是反向传播？\"")
        else:
            mode_query(args.question)
    elif args.mode == "api":
        mode_api()
    elif args.mode == "evaluate":
        mode_evaluate()
    else:
        mode_streamlit()


if __name__ == "__main__":
    main()
