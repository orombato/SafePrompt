import pytest

from src import llm


@pytest.fixture(autouse=True)
def reset_cache(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm._build_llm.cache_clear()
    yield
    llm._build_llm.cache_clear()


def test_fake_llm_without_key():
    assert isinstance(llm.get_llm(), llm.FakeLLM)


def test_anthropic_llm_with_anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    assert isinstance(llm.get_llm(), llm.AnthropicLLM)


def test_openai_compatible_with_llm_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-not-real")
    assert isinstance(llm.get_llm(), llm.OpenAICompatibleLLM)


def test_anthropic_has_priority(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    monkeypatch.setenv("LLM_API_KEY", "test-not-real")
    assert isinstance(llm.get_llm(), llm.AnthropicLLM)


def test_fake_llm_echoes_masked_prompt():
    assert llm.FakeLLM().complete("s", "Bonjour [PERSON_1]") == "Reçu : Bonjour [PERSON_1]"


def test_openai_compatible_request_and_parsing(monkeypatch):
    import httpx

    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json)
        request = httpx.Request("POST", url)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Bonjour [PERSON_1]"}}]},
            request=request,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    client = llm.OpenAICompatibleLLM("k", "https://exemple.test/v1/", "m")
    assert client.complete("sys", "user [PERSON_1]") == "Bonjour [PERSON_1]"
    assert captured["url"] == "https://exemple.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["json"]["messages"][1]["content"] == "user [PERSON_1]"
