"""
Ragas 自动化量化评测流水线 (Independent Evaluation Pipeline)

用途：对 DL-RAG-QA 的检索与生成质量进行离线自动化打分，
      不依赖前端或 API —— 纯 Python 脚本即可运行。

评测指标：
  - Context Precision  : 检索到的文档上下文是否精准（有无噪声）
  - Faithfulness       : 大模型生成的回答是否忠于检索到的上下文（有无幻觉）

Judge 模型：DeepSeek-Chat（通过 OpenAI 兼容协议调用）

运行方式：
  python main.py evaluate
  # 或直接:
  python scripts/evaluate.py
"""
import os
import sys
import time
from typing import List, Dict

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, faithfulness
from langchain_openai import ChatOpenAI

from config import config
from src.rag_chain import get_rag_chain


# ============================================================
# 评测数据集 —— 标准 RAG 问答对
# ============================================================
# 每个条目包含：用户问题 (question) + 标准参考答案 (ground_truth)
# ground_truth 用于 Faithfulness 判断时作为参考锚点
EVAL_QUESTIONS = [
    {
        "question": "什么是反向传播算法？它的核心思想是什么？",
        "ground_truth": (
            "反向传播（Backpropagation）是训练神经网络的核心算法。"
            "它通过链式法则计算损失函数对每个参数的梯度，"
            "然后使用梯度下降更新权重。核心思想是将输出层的误差逐层反向传播到输入层。"
        ),
    },
    {
        "question": "Transformer 模型中的自注意力机制是如何工作的？",
        "ground_truth": (
            "自注意力机制通过计算 Query、Key、Value 三个矩阵，"
            "让序列中的每个 token 都能关注到其他所有 token，"
            "从而捕获全局上下文依赖。Scaled Dot-Product Attention 的公式为 "
            "Attention(Q,K,V) = softmax(QK^T/√d_k)V。"
        ),
    },
    {
        "question": "什么是过拟合？如何防止过拟合？",
        "ground_truth": (
            "过拟合是指模型在训练数据上表现很好，但在未见过的测试数据上表现差的现象。"
            "常见防止方法包括：L1/L2 正则化、Dropout、早停（Early Stopping）、"
            "数据增强、交叉验证、减少模型复杂度等。"
        ),
    },
    {
        "question": "Batch Normalization 的原理和作用是什么？",
        "ground_truth": (
            "Batch Normalization 在每一层激活函数之前，对 mini-batch 的输入进行归一化，"
            "使其均值为 0、方差为 1，然后通过可学习的 γ 和 β 参数进行缩放和平移。"
            "作用包括：加速训练收敛、允许使用更大的学习率、减少对初始化的敏感性、有一定正则化效果。"
        ),
    },
    {
        "question": "CNN 中的卷积层和池化层分别有什么作用？",
        "ground_truth": (
            "卷积层通过可学习的卷积核在输入特征图上滑动，提取局部特征（如边缘、纹理），"
            "具有参数共享和局部连接的特性。池化层（如 Max Pooling）对特征图进行下采样，"
            "减少参数量和计算量，同时提供一定的平移不变性。"
        ),
    },
]


# ============================================================
# 构建 Ragas 评测数据集
# ============================================================
def build_eval_dataset(rag_chain, questions: List[Dict]) -> Dataset:
    """
    运行 RAG 链路，对每个问题收集：
      - question       : 用户问题
      - answer         : RAG 生成的回答
      - contexts       : 检索到的文档上下文列表
      - ground_truth   : 标准参考答案

    Ragas 需要这四列来计算 Context Precision 和 Faithfulness。
    """
    records = []
    total = len(questions)

    for i, qa in enumerate(questions, 1):
        question = qa["question"]
        ground_truth = qa["ground_truth"]

        print(f"\n[{i}/{total}] 运行 RAG 查询: {question[:50]}...")
        start = time.time()

        # 调用现有 RAG 链路（复用检索 + 生成逻辑）
        result = rag_chain.query(question)

        elapsed = time.time() - start

        # contexts 是 Ragas 要求的格式：List[str]，每个元素是一个检索到的文档片段
        contexts = [src.get("snippet", "") for src in result.get("sources", [])]

        records.append({
            "question": question,
            "answer": result["answer"],
            "contexts": contexts,             # Ragas 必需列
            "ground_truth": ground_truth,      # Ragas 必需列
        })

        print(f"    ✓ 耗时 {elapsed:.1f}s | 检索 {len(contexts)} 条上下文 | 回答长度 {len(result['answer'])} 字")

    return Dataset.from_list(records)


# ============================================================
# 评测主函数
# ============================================================
def run_evaluation():
    """
    执行 Ragas 自动化评测流水线。

    步骤：
      1. 初始化 RAG 链路（确保索引已构建）
      2. 构建 DeepSeek Judge LLM（用于 Faithfulness 的评判）
      3. 对评测问题集逐一运行 RAG 查询
      4. 使用 Ragas evaluate() 计算指标
      5. 输出量化报告
    """
    print("=" * 60)
    print("  DL-RAG-QA | Ragas 自动化量化评测流水线")
    print("  指标: Context Precision + Faithfulness")
    print(f"  Judge 模型: {config.DEEPSEEK_MODEL}")
    print("=" * 60)

    # ---- Step 1: 初始化 RAG 链路 ----
    print("\n[1/4] 初始化 RAG 链路...")
    rag = get_rag_chain()

    # 自动构建索引（如果尚未构建）
    try:
        stats = rag.get_stats()
        if stats["vector_db"]["total_vectors"] == 0:
            print("    向量库为空，正在构建索引...")
            rag.build_index()
    except Exception:
        print("    向量库未初始化，正在构建索引...")
        rag.build_index()

    # ---- Step 2: 构建 Judge LLM ----
    print("\n[2/4] 初始化 DeepSeek Judge 模型...")
    judge_llm = ChatOpenAI(
        model=config.DEEPSEEK_MODEL,
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        temperature=0.0,          # 评测场景用 0 温度，确保评判一致性
    )

    # ---- Step 3: 运行 RAG 查询，构建评测数据集 ----
    print(f"\n[3/4] 运行 RAG 查询（共 {len(EVAL_QUESTIONS)} 个评测问题）...")
    eval_dataset = build_eval_dataset(rag, EVAL_QUESTIONS)

    # ---- Step 4: Ragas 评测 ----
    print("\n[4/4] 执行 Ragas 评测...")
    print("-" * 60)

    metrics_to_compute = [
        context_precision,   # 检索上下文精准度
        faithfulness,        # 生成答案忠实度
    ]

    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics_to_compute,
        llm=judge_llm,
        embeddings=None,     # Ragas v0.2+ Context Precision 可用 LLM 替代 embedding
    )

    # ---- 输出报告 ----
    print("\n" + "=" * 60)
    print("  📊 评测报告")
    print("=" * 60)

    # 转换为 dict 方便访问
    scores = result if isinstance(result, dict) else result.to_pandas().to_dict()

    # Ragas evaluate 返回的结果可能直接是 dict，也可能是 EvaluationResult 对象
    # 兼容两种返回格式
    try:
        cp_score = result["context_precision"]
        faith_score = result["faithfulness"]
    except (TypeError, KeyError):
        # 如果是 EvaluationResult 对象，转 pandas 再取值
        df = result.to_pandas()
        cp_score = df["context_precision"].mean() if "context_precision" in df.columns else 0
        faith_score = df["faithfulness"].mean() if "faithfulness" in df.columns else 0

    print(f"\n  📍 Context Precision : {cp_score:.4f}  {'✅ 优秀' if cp_score >= 0.85 else '⚠️ 需优化'}")
    print(f"     → 衡量检索到的文档片段中有多少与问题真正相关")
    print(f"     → 高分数 = 检索精准，噪音少")

    print(f"\n  📍 Faithfulness      : {faith_score:.4f}  {'✅ 优秀' if faith_score >= 0.80 else '⚠️ 需优化'}")
    print(f"     → 衡量大模型回答是否忠实于检索到的上下文（有无幻觉）")
    print(f"     → 高分数 = 回答基于文档，未编造事实")

    # 逐题详情
    print(f"\n  📋 逐题详情:")
    print(f"  {'问题':<45s} {'ContextPrecision':>16s} {'Faithfulness':>14s}")
    print(f"  {'-'*45} {'-'*16} {'-'*14}")
    try:
        df = result.to_pandas()
        for _, row in df.iterrows():
            q_short = row.get("question", "")[:42] + "..."
            cp = row.get("context_precision", 0)
            fa = row.get("faithfulness", 0)
            print(f"  {q_short:<45s} {cp:>16.4f} {fa:>14.4f}")
    except Exception:
        pass

    print(f"\n{'='*60}")
    print(f"  评测完成。如需重新评测，运行: python main.py evaluate")
    print(f"{'='*60}\n")

    return result


# ============================================================
# 独立运行入口
# ============================================================
if __name__ == "__main__":
    run_evaluation()
