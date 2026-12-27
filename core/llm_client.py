from langchain_ollama import ChatOllama

from config.settings import (
    MODEL_NAME,
    OLLAMA_BASE_URL,
    TEMPERATURE,
    REQUEST_TIMEOUT,
)


def get_llm():
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE,
        client_kwargs={"timeout": REQUEST_TIMEOUT},
    )