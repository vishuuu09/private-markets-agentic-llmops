import pytest

from app.services.llm_client import OllamaClient


def test_ollama_client_rejects_empty_prompt():
    client = OllamaClient()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        client.generate("   ")


def test_ollama_generates_response():
    client = OllamaClient(timeout=120)

    answer = client.generate(
        "Explain private equity due diligence in one sentence."
    )

    assert isinstance(answer, str)
    assert len(answer) > 0