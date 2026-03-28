import os
import openai
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict, Optional

load_dotenv()

class HelloAgentsLLM:
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        self.model = model or os.getenv("LLM_MODEL_ID", "qwen3.5-flash")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))

        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在 .env 文件中定义。")

        print("当前模型:", self.model)
        print("当前 baseUrl:", baseUrl)

        self.client = OpenAI(
            api_key=apiKey,
            base_url=baseUrl,
            timeout=timeout,
            max_retries=0,
        )

    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> Optional[str]:
        print(f"🧠 正在调用 {self.model} 模型...")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=False,   # 先用非流式排错，跑通后再改回 True
            )

            text = response.choices[0].message.content
            print("✅ 大语言模型响应成功:")
            print(text)
            return text

        except openai.APIConnectionError as e:
            print("❌ 网络连接错误")
            print("底层原因:", repr(e.__cause__))
            return None

        except openai.APIStatusError as e:
            print(f"❌ 接口返回错误，状态码: {e.status_code}")
            print("响应:", e.response)
            return None

        except Exception as e:
            print(f"❌ 其他错误: {repr(e)}")
            return None


if __name__ == "__main__":
    llmClient = HelloAgentsLLM()

    exampleMessages = [
        {"role": "system", "content": "You are a helpful assistant that writes Python code."},
        {"role": "user", "content": "写一个快速排序算法"}
    ]

    responseText = llmClient.think(exampleMessages)
    print("最终结果:", responseText)