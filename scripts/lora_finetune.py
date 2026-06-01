"""
DeepSeek 模型 LoRA 微调脚本

使用方式:
  1. 准备数据: python scripts/prepare_lora_data.py
  2. 运行微调: python scripts/lora_finetune.py

依赖 (需先安装):
  pip install peft transformers datasets torch accelerate bitsandbytes

模型选择:
  默认使用 DeepSeek-V2-Lite (16B) 的简化版本，可根据实际硬件条件调整。
  常用选项:
  - deepseek-ai/deepseek-llm-7b-chat
  - deepseek-ai/deepseek-coder-6.7b-instruct
  - Qwen/Qwen2-7B-Instruct (作为 DeepSeek 的替代方案，中文效果好)
"""

import os
import sys
import json
import argparse
from typing import Optional

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training,
)


DEFAULT_MODEL = "deepseek-ai/deepseek-llm-7b-chat"
DEFAULT_DATA = "data/lora_training_data.json"
DEFAULT_OUTPUT = "./lora_output"


def load_training_data(data_path: str) -> Dataset:
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def format_example(item: dict) -> str:
        instruction = item.get("instruction", "")
        user_input = item.get("input", "")
        output = item.get("output", "")

        if user_input:
            prompt = f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        else:
            prompt = f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"

        return prompt + output + "<|im_end|>"

    formatted = [{"text": format_example(item)} for item in data]
    return Dataset.from_list(formatted)


def tokenize_function(examples, tokenizer, max_length: int = 1024):
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    result["labels"] = result["input_ids"].copy()
    return result


def setup_lora_config(
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )


def train(
    model_name: str = DEFAULT_MODEL,
    data_path: str = DEFAULT_DATA,
    output_dir: str = DEFAULT_OUTPUT,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
    use_4bit: bool = True,
    use_8bit: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    gradient_accumulation_steps: int = 4,
):
    print(f"[微调] 加载模型: {model_name}")

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif use_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = setup_lora_config(r=lora_r, alpha=lora_alpha)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_training_data(data_path)
    tokenized = dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=False,
        remove_columns=["text"],
    )

    train_size = int(0.9 * len(tokenized))
    eval_size = len(tokenized) - train_size
    train_dataset, eval_dataset = (
        tokenized.select(range(train_size)),
        tokenized.select(range(train_size, train_size + eval_size)),
    ) if eval_size > 0 else (tokenized, None)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=100,
        eval_steps=100 if eval_dataset else None,
        save_total_limit=2,
        evaluation_strategy="steps" if eval_dataset else "no",
        fp16=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("[微调] 开始训练...")
    trainer.train()

    final_path = os.path.join(output_dir, "final_model")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"[微调] 模型已保存至: {final_path}")

    return model, tokenizer


class LoRAChatBot:
    def __init__(self, base_model: str, lora_path: str, use_4bit: bool = True):
        print(f"[推理] 加载基础模型: {base_model}")
        print(f"[推理] 加载 LoRA 权重: {lora_path}")

        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        quantization_config = None
        if use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, lora_path)
        model.eval()

        self.model = model
        self.tokenizer = tokenizer

    def chat(
        self,
        question: str,
        context: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        system_prompt = "你是一个深度学习理论答疑助手。请基于专业知识回答问题。"
        if context:
            system_prompt += f"\n参考资料：\n{context}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        prompt = ""
        for msg in messages:
            prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response.strip()


def evaluate_model(
    model_name: str = DEFAULT_MODEL,
    lora_path: str = DEFAULT_OUTPUT + "/final_model",
    test_data_path: str = DEFAULT_DATA,
):
    bot = LoRAChatBot(model_name, lora_path)

    with open(test_data_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print(f"\n{'='*60}")
    print("  LoRA 模型评估")
    print(f"{'='*60}\n")

    for i, item in enumerate(test_data[:3]):
        question = item.get("input", "") or item.get("instruction", "")
        print(f"[测试 {i+1}] Q: {question}")
        answer = bot.chat(question)
        print(f"[回答] {answer[:300]}...\n")
        print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="DeepSeek LoRA 微调脚本")
    parser.add_argument("mode", choices=["train", "evaluate", "chat"],
                        default="train", help="模式: train / evaluate / chat")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="基础模型路径")
    parser.add_argument("--data", default=DEFAULT_DATA, help="训练数据路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="输出目录")
    parser.add_argument("--lora_path", default=DEFAULT_OUTPUT + "/final_model",
                        help="LoRA 权重路径 (用于评估和对话)")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--question", default="", help="测试问题 (chat 模式)")

    args = parser.parse_args()

    if args.mode == "train":
        train(
            model_name=args.model,
            data_path=args.data,
            output_dir=args.output,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            lora_r=args.lora_r,
        )
    elif args.mode == "evaluate":
        evaluate_model(args.model, args.lora_path, args.data)
    elif args.mode == "chat":
        bot = LoRAChatBot(args.model, args.lora_path)
        question = args.question or input("请输入问题: ")
        print(f"\nQ: {question}")
        answer = bot.chat(question)
        print(f"\nA: {answer}")


if __name__ == "__main__":
    main()
