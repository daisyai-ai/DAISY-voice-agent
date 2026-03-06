from typing import AsyncIterator
from openai import AsyncOpenAI
from backends.base import Backend
from config import OPENAI_API_KEY


class OpenAIBackend(Backend):
    def __init__(self, model: str = "gpt-4o"):
        self.client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        self.model = model

    async def chat(self, messages: list[dict], system: str | None = None) -> AsyncIterator[str]:
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
