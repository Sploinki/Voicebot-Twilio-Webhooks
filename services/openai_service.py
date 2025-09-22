# services/openai_service.py
from typing import AsyncGenerator, Iterable, List

from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionAssistantMessageParam,
)
from config.settings import settings

_client = AsyncOpenAI(api_key=settings.openai_api_key)


def system_msg(text: str) -> ChatCompletionSystemMessageParam:
    return {"role": "system", "content": text}


def user_msg(text: str) -> ChatCompletionUserMessageParam:
    return {"role": "user", "content": text}


def assistant_msg(text: str) -> ChatCompletionAssistantMessageParam:
    return {"role": "assistant", "content": text}


async def stream_llm_reply(
    history: Iterable[ChatCompletionMessageParam],
) -> AsyncGenerator[str, None]:
    """
    Stream tokens as they arrive. Used in advanced modes.
    """
    msgs: List[ChatCompletionMessageParam] = list(history)
    resp = await _client.chat.completions.create(
        model=settings.openai_model,
        messages=msgs,
        stream=True,
    )
    async for chunk in resp:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            yield delta


async def get_llm_reply_text(
    history: Iterable[ChatCompletionMessageParam],
    max_tokens: int = 160,   # was 220
) -> str:
    msgs: List[ChatCompletionMessageParam] = list(history)
    resp = await _client.chat.completions.create(
        model=settings.openai_model,
        messages=msgs,
        stream=False,
        max_tokens=max_tokens,
        temperature=0.5,      # a touch tighter than 0.6
    )
    return resp.choices[0].message.content or ""
