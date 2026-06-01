import json
import os
from typing import List, Dict


DEEP_LEARNING_QA_DATA: List[Dict] = [
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "什么是反向传播算法？它的工作原理是什么？",
        "output": "反向传播（Backpropagation）是训练神经网络的核心算法。它的工作原理分为两个阶段：\n\n**1. 前向传播**：输入数据从输入层经过隐藏层逐层计算，最终到达输出层产生预测值。\n\n**2. 反向传播**：计算损失函数对每个权重的梯度，从输出层向输入层逐层传播误差。具体步骤：\n- 计算输出层误差（预测值与真实值的差异）\n- 通过链式法则将误差梯度逐层传递回前面的层\n- 使用梯度下降等优化器更新每一层的权重和偏置\n\n关键公式：对于权重 w，其梯度为 ∂L/∂w = ∂L/∂y × ∂y/∂w，其中 L 是损失函数，y 是输出。\n\n反向传播使得深度神经网络的端到端训练成为可能，是现代深度学习的基石。"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "什么是梯度消失和梯度爆炸问题？如何解决？",
        "output": "梯度消失（Vanishing Gradient）和梯度爆炸（Exploding Gradient）是训练深层神经网络时的常见问题：\n\n**梯度消失**：在反向传播时，梯度逐层连乘，当每层梯度都小于1时，传播到浅层时梯度趋近于0，导致浅层参数几乎不更新。常见于使用 Sigmoid/Tanh 激活函数的深层网络。\n\n**梯度爆炸**：与梯度消失相反，当每层梯度都大于1时，传播到浅层时梯度变得极大，导致参数更新幅度过大，模型无法收敛。\n\n**解决方案**：\n1. **权重初始化**：Xavier初始化（适用于Sigmoid/Tanh）或He初始化（适用于ReLU），保持各层输入输出方差一致\n2. **使用ReLU系列激活函数**：ReLU在正区间的导数为1，不会产生梯度消失\n3. **批归一化（Batch Normalization）**：将每层输入的分布标准化，有效缓解梯度问题\n4. **残差连接（Residual Connections）**：ResNet引入跳跃连接，让梯度可以直接传递到浅层\n5. **梯度裁剪（Gradient Clipping）**：设定梯度阈值，将超过阈值的梯度截断，防止梯度爆炸\n6. **使用LSTM/GRU**：在RNN中使用门控机制，缓解长序列中的梯度问题"
    },
    {
        "instruction": "你是一个深度学习理论答疑专家，请基于专业知识回答以下问题。",
        "input": "请解释注意力机制（Attention Mechanism）的基本原理。",
        "output": "注意力机制（Attention Mechanism）是深度学习中的重要技术，核心思想是让模型在处理输入时能够关注最相关的部分。\n\n**基本步骤**：\n1. **Query、Key、Value 构造**：将输入映射为查询向量Q、键向量K和值向量V\n2. **相似度计算**：计算Q与每个K的相似度（常用点积：score = Q·K^T）\n3. **归一化**：通过Softmax将相似度转换为注意力权重：α_i = softmax(score_i/√d_k)\n4. **加权求和**：用注意力权重对V进行加权求和：Output = Σ α_i × V_i\n\n**缩放点积注意力公式**：\nAttention(Q,K,V) = softmax(QK^T / √d_k) × V\n\n其中除以√d_k（d_k为键向量的维度）是为了防止点积过大导致Softmax梯度消失。\n\n**多头注意力（Multi-Head Attention）**：并行执行多组注意力计算，每组关注不同的表示子空间，然后将结果拼接。这使模型能够同时从不同角度关注信息。\n\n**自注意力（Self-Attention）**：Q、K、V都来自同一输入序列，使序列中每个位置都能直接关注序列中的所有其他位置，捕获长距离依赖关系。这是Transformer架构的核心组件。"
    },
    {
        "instruction": "你是一个深度学习理论答疑专家，请基于专业知识回答以下问题。",
        "input": "CNN中的卷积层和池化层分别有什么作用？",
        "output": "**卷积层（Convolutional Layer）的作用**：\n1. **局部感知**：每个神经元只关注输入的一个局部区域（感受野），而不是全连接，大幅减少参数量\n2. **参数共享**：同一个卷积核在图像不同位置共享权重，使得检测的特征具有平移不变性\n3. **特征提取**：通过多个卷积核提取不同层次的特征（浅层提取边缘、纹理，深层提取语义特征）\n4. **降维**：通过调整步长（stride）可以减小特征图的空间尺寸\n\n**池化层（Pooling Layer）的作用**：\n1. **降采样**：减小特征图的空间尺寸，降低计算量和参数量\n2. **特征不变性**：提供一定程度的平移、旋转和尺度不变性\n3. **扩大感受野**：通过降采样使后续层的神经元能看到更大的输入区域\n4. **防止过拟合**：减少参数数量，起到正则化效果\n\n**常见池化类型**：\n- 最大池化（Max Pooling）：取局部区域最大值，保留最显著特征\n- 平均池化（Average Pooling）：取局部区域平均值，平滑特征\n- 全局平均池化（Global Average Pooling）：对整个特征图取平均，常用于替代全连接层"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "什么是正则化？深度学习中常用的正则化方法有哪些？",
        "output": "正则化（Regularization）是防止模型过拟合的技术，通过在损失函数中添加约束项或修改训练过程，限制模型复杂度。\n\n**常用正则化方法**：\n\n1. **L1正则化（Lasso）**：在损失函数中添加权重绝对值之和：λΣ|w_i|。产生稀疏权重，部分权重变为0，具有特征选择效果。\n\n2. **L2正则化（Ridge/权重衰减）**：在损失函数中添加权重平方和：λΣw_i²。使权重趋向于小的值但不为零，是最常用的正则化方法。\n\n3. **Dropout**：训练时随机丢弃一部分神经元（通常丢弃率0.2-0.5），相当于训练多个子网络的集成。推理时所有神经元都激活，但输出需要乘以保留概率。\n\n4. **早停（Early Stopping）**：在验证集误差不再下降时停止训练，防止模型在训练集上过度优化。\n\n5. **数据增强（Data Augmentation）**：通过对训练数据做随机变换（旋转、翻转、裁剪、噪声等）增加数据多样性。\n\n6. **批归一化（Batch Normalization）**：标准化每层的输入，有轻微的正则化效果，通常可与Dropout配合使用。\n\n7. **标签平滑（Label Smoothing）**：将硬标签（one-hot）转换为软标签，防止模型过度自信。"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "请解释Transformer模型的核心架构和工作原理。",
        "output": "Transformer是2017年由Vaswani等人在《Attention Is All You Need》中提出的架构，彻底改变了NLP领域。\n\n**核心架构组成**：\n\n**编码器（Encoder）**：\n1. 输入嵌入 + 位置编码：将词转换为向量并添加位置信息（因为Transformer没有循环结构，需要显式编码位置）\n2. 多头自注意力层：让每个位置都能关注序列中的所有位置\n3. 前馈神经网络（FFN）：两层全连接网络，通常使用ReLU激活\n4. 残差连接 + 层归一化：每个子层都使用残差连接和层归一化\n\n**解码器（Decoder）**：\n1. 掩码多头自注意力：确保当前位置只能关注之前的位置（防止看到未来信息）\n2. 交叉注意力：Q来自解码器，K和V来自编码器输出，实现编码器-解码器信息交互\n3. 前馈神经网络 + 残差连接 + 层归一化\n\n**位置编码**：使用正弦/余弦函数生成，公式为：\n- PE(pos, 2i) = sin(pos / 10000^(2i/d_model))\n- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))\n\n**核心优势**：\n- 并行计算：不像RNN需要序列计算，可并行处理整个序列\n- 长距离依赖：自注意力直接连接任意两个位置，路径长度O(1)\n- 可解释性：注意力权重可可视化，理解模型关注点"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "损失函数和优化器在深度学习中扮演什么角色？",
        "output": "**损失函数（Loss Function）**：衡量模型预测值与真实值之间差异的函数，是模型训练的目标。\n\n常见损失函数：\n- **均方误差（MSE）**：L = (1/n)Σ(y_i - ŷ_i)²，用于回归任务\n- **交叉熵损失（Cross Entropy）**：L = -Σ y_i·log(ŷ_i)，用于分类任务\n- **二元交叉熵（BCE）**：用于二分类\n- **Hinge Loss**：用于SVM和最大间隔分类\n\n**优化器（Optimizer）**：根据损失函数的梯度更新模型参数的算法。\n\n常见优化器：\n1. **SGD（随机梯度下降）**：θ = θ - η·∇L，简单但收敛慢\n2. **Momentum**：添加动量项加速收敛：v_t = β·v_{t-1} + η·∇L\n3. **Adam**：结合Momentum和RMSprop，自适应学习率，最常用的优化器\n4. **AdamW**：Adam + 解耦权重衰减，是目前的主流选择\n5. **RMSprop**：自适应学习率，对非平稳目标效果好\n\n**学习率调度**：余弦退火、阶梯衰减、Warmup等策略帮助模型更好地收敛到最优解。"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "什么是过拟合和欠拟合？如何识别和解决？",
        "output": "**过拟合（Overfitting）**：模型在训练数据上表现很好，但在测试/新数据上表现差。模型记住了训练数据的噪声和细节，泛化能力差。\n\n识别标志：训练损失持续下降而验证损失开始上升；训练准确率远高于验证准确率。\n\n解决方法：\n1. 增加训练数据量\n2. 使用正则化（L1/L2、Dropout）\n3. 早停（Early Stopping）\n4. 数据增强\n5. 降低模型复杂度（减少层数/参数）\n6. 集成学习（Bagging、Boosting）\n\n**欠拟合（Underfitting）**：模型过于简单，无法捕捉数据的底层模式，训练和测试表现都差。\n\n识别标志：训练损失和验证损失都很高，且两者接近；训练准确率低。\n\n解决方法：\n1. 增加模型复杂度（更多层/神经元）\n2. 减少正则化强度\n3. 增加特征工程\n4. 训练更长时间\n5. 使用更复杂的模型架构\n\n**偏差-方差权衡**：过拟合对应高方差，欠拟合对应高偏差。目标是找到偏差和方差之间的最佳平衡点。"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "请解释Batch Normalization的原理和作用。",
        "output": "批归一化（Batch Normalization, BN）由Ioffe和Szegedy在2015年提出，是深度学习中的重要技术。\n\n**原理**：对每个mini-batch的激活值进行归一化处理。\n\n**计算步骤**：\n1. 计算batch均值：μ_B = (1/m)Σx_i\n2. 计算batch方差：σ²_B = (1/m)Σ(x_i - μ_B)²\n3. 归一化：x̂_i = (x_i - μ_B) / √(σ²_B + ε)\n4. 缩放和平移：y_i = γ·x̂_i + β（γ和β是可学习参数，恢复网络的表示能力）\n\n**主要作用**：\n1. **加速训练**：允许使用更大的学习率，加速收敛\n2. **缓解梯度问题**：使各层输入分布稳定，减少梯度消失/爆炸\n3. **降低对初始化的敏感度**：网络对权重初始化的选择不那么敏感\n4. **轻微正则化效果**：batch统计量的随机性引入噪声，类似Dropout\n5. **减少内部协变量偏移**：使每层输入分布保持稳定\n\n**推理时**：使用训练过程中累积的全局均值和方差（移动平均），而非batch统计量。\n\n**变体**：Layer Normalization（用于Transformer）、Instance Normalization（用于风格迁移）、Group Normalization（用于小batch场景）。"
    },
    {
        "instruction": "你是一个深度学习理论答疑助手，请基于专业知识回答以下问题。",
        "input": "什么是激活函数？常用的激活函数有哪些？各有什么优缺点？",
        "output": "激活函数（Activation Function）为神经网络引入非线性变换能力，使网络能够学习复杂的模式。没有激活函数，多层网络等价于单层线性变换。\n\n**常用激活函数**：\n\n1. **Sigmoid**：σ(x) = 1/(1+e^(-x))，输出范围(0,1)\n   优点：平滑、可导、输出可解释为概率\n   缺点：饱和区梯度接近0（梯度消失）、输出不以0为中心、计算exp开销大\n\n2. **Tanh**：tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))，输出范围(-1,1)\n   优点：以0为中心，缓解梯度消失（相比Sigmoid有改善）\n   缺点：仍存在饱和区梯度消失问题\n\n3. **ReLU**：f(x) = max(0, x)\n   优点：计算简单、正区间梯度恒为1（无梯度消失）、稀疏激活（负区间输出0）\n   缺点：负区间梯度为0（Dead ReLU问题，神经元可能永久失活）\n\n4. **Leaky ReLU**：f(x) = max(αx, x)，α为小常数（如0.01）\n   优点：解决Dead ReLU问题，负区间也有小梯度\n   缺点：引入超参数α\n\n5. **GELU**：x·Φ(x)（高斯误差线性单元）\n   优点：平滑的ReLU变体，在Transformer/BERT中表现优异\n   缺点：计算稍复杂\n\n6. **Swish/SiLU**：x·σ(x)\n   优点：自门控机制，在深层网络中常有更好表现\n\n选择建议：大多数场景优先用ReLU/Leaky ReLU；Transformer类模型用GELU；分类输出层用Softmax。"
    }
]


def generate_training_data(output_path: str = "data/lora_training_data.json"):
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else "data", exist_ok=True)

    alpaca_data = []
    for item in DEEP_LEARNING_QA_DATA:
        alpaca_data.append({
            "instruction": item["instruction"],
            "input": item["input"],
            "output": item["output"],
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(alpaca_data, f, ensure_ascii=False, indent=2)

    print(f"已生成 {len(alpaca_data)} 条训练数据 -> {output_path}")
    return alpaca_data


if __name__ == "__main__":
    generate_training_data()
