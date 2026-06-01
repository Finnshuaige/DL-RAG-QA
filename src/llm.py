from typing import Optional, List, Dict, Any
from openai import OpenAI

from config import config


SYSTEM_PROMPT = """你是一个专业的深度学习理论答疑助手。你的职责是帮助用户解答深度学习相关的理论问题。

请严格遵循以下规则：
1. 只基于提供的参考资料回答问题，不要编造信息
2. 如果参考资料中没有相关信息，请诚实告知用户，并基于你的知识提供一般性指导
3. 回答应当准确、清晰、结构化，适合学习者理解
4. 使用中文回答，专业术语可以附带英文原文
5. 对于数学公式，使用 LaTeX 格式表示

参考资料如下：
{context}"""


class DeepSeekLLM:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.api_key = api_key or config.DEEPSEEK_API_KEY
        self.base_url = base_url or config.DEEPSEEK_BASE_URL
        self.model = model or config.DEEPSEEK_MODEL
        self.temperature = temperature or config.LLM_TEMPERATURE
        self.max_tokens = max_tokens or config.LLM_MAX_TOKENS

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def generate(
        self,
        query: str,
        context: str = "",
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        messages: List[Dict[str, str]] = []

        system_content = SYSTEM_PROMPT.format(context=context) if context else SYSTEM_PROMPT.format(context="暂无参考资料，请基于你的知识回答。")
        messages.append({"role": "system", "content": system_content})

        if chat_history:
            messages.extend(chat_history[-10:])

        messages.append({"role": "user", "content": query})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=False,
        )

        return response.choices[0].message.content or ""

    def generate_stream(
        self,
        query: str,
        context: str = "",
        chat_history: Optional[List[Dict[str, str]]] = None,
    ):
        messages: List[Dict[str, str]] = []

        system_content = SYSTEM_PROMPT.format(context=context) if context else SYSTEM_PROMPT.format(context="暂无参考资料，请基于你的知识回答。")
        messages.append({"role": "system", "content": system_content})

        if chat_history:
            messages.extend(chat_history[-10:])

        messages.append({"role": "user", "content": query})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
