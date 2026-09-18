"""不依赖供应商SDK的OpenAI兼容聊天API客户端。"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class LlmClient(Protocol):
    """便于测试和替换供应商的最小大模型客户端协议。"""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """发送一次聊天补全请求并返回第一条消息文本。

        ``response_format=json_object``只要求供应商尽量输出JSON，程序仍会在下游
        重新解析和执行动作硬校验，不能把API格式约束当成安全校验替代品。
        """

        """返回模型生成的原始文本。"""


@dataclass
class OpenAICompatibleClient:
    """通过标准库HTTP调用 ``/chat/completions``。"""

    base_url: str
    api_key: str
    model: str
    timeout_seconds: int = 120
    temperature: float = 0.2
    max_tokens: int = 2500
    use_json_response_format: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OpenAICompatibleClient":
        """直接从 根目录 ``config.yaml`` 注入的llm段读取连接参数。

        API连接参数仍由配置文件声明，但真实密钥优先从``api_key_env``指定的环境
        变量读取，避免密钥被提交到代码仓库。为兼容本地旧配置，非空``api_key``
        仍可使用，但不建议长期保留。
        """

        llm = config["llm"]
        base_url = str(llm.get("base_url", "")).strip()
        environment_name = str(llm.get("api_key_env", "")).strip()
        configured_key = str(llm.get("api_key", "")).strip()
        api_key = (
            os.environ.get(environment_name, "").strip() or configured_key
            if environment_name else configured_key
        )
        model = str(llm.get("model", "")).strip()
        if not base_url:
            raise RuntimeError("config.yaml中的llm.base_url不能为空")
        if not api_key:
            raise RuntimeError(
                f"config.yaml中的llm.api_key为空，请设置环境变量{environment_name!r}"
                if environment_name else "config.yaml中的llm.api_key为空，请先填写API密钥"
            )
        if not model:
            raise RuntimeError("config.yaml中的llm.model不能为空")
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=int(llm["timeout_seconds"]),
            temperature=float(llm["temperature"]),
            max_tokens=int(llm["max_tokens"]),
            use_json_response_format=bool(llm.get("use_json_response_format", True)),
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_json_response_format:
            payload["response_format"] = {"type": "json_object"}
        # 只在请求头中传递密钥，异常信息不会主动打印Authorization内容。
        request = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            # 返回部分响应正文帮助定位模型名、额度或参数兼容问题，最长截到2000字。
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(f"大模型API返回HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"无法连接大模型API: {error.reason}") from error
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"大模型API响应结构不符合预期: {body}") from error


def parse_json_response(text: str) -> dict[str, Any]:
    """解析纯JSON、Markdown代码围栏或前后带少量说明文字的JSON对象。

    部分兼容API即使声明``response_format=json_object``，仍可能返回“以下是结果：”
    或把JSON放进代码围栏。先采用严格解析；失败后只提取首个能够完整解码的JSON
    对象，后续业务校验仍会检查全部字段，不能因为容错解析而绕过策略硬约束。
    """

    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as original_error:
        decoder = json.JSONDecoder()
        value = None
        for match in re.finditer(r"\{", candidate):
            try:
                decoded, _end = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, dict):
                value = decoded
                break
        if value is None:
            raise original_error
    if not isinstance(value, dict):
        raise ValueError("大模型必须返回JSON对象")
    return value
