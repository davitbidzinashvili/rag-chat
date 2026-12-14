import pytest

from app.services.llm import (
    EMPTY_ANSWER,
    LLM,
    NO_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    LLMError,
    LLMNotConfigured,
    build_context,
)
from app.services.vector_store import SearchHit
from tests.fakes import FakeGeminiClient, api_error


def _hit(text, filename="contract.pdf", page=1, score=0.9):
    return SearchHit(text, filename, page, "doc1", 0, score)


def _llm(client):
    return LLM(api_key="k", model="test-model", max_tokens=300, client=client, retry_delay=0)


def test_build_context_numbers_passages_with_source_and_page():
    ctx = build_context([_hit("first", page=2), _hit("second", "b.pdf", 7)])
    assert "[1] (contract.pdf, გვ. 2)\nfirst" in ctx
    assert "[2] (b.pdf, გვ. 7)\nsecond" in ctx
    assert ctx.index("[1]") < ctx.index("[2]")


def test_answer_sends_system_prompt_context_and_question():
    client = FakeGeminiClient(answer="ვადა 12 თვეა [1].")
    answer = _llm(client).answer("რა ვადაა?", [_hit("ვადა: 12 თვე")])
    assert answer == "ვადა 12 თვეა [1]."

    call = client.calls("generate")[0]
    assert call["model"] == "test-model"
    assert call["config"].max_output_tokens == 300
    assert call["config"].system_instruction == SYSTEM_PROMPT
    assert "ვადა: 12 თვე" in call["contents"]
    assert "(contract.pdf, გვ. 1)" in call["contents"]
    assert call["contents"].rstrip().endswith("Question: რა ვადაა?")


def test_empty_or_blocked_answer_gets_a_clear_message():
    client = FakeGeminiClient(answer=None)
    assert _llm(client).answer("q", [_hit("x")]) == EMPTY_ANSWER


def test_no_hits_means_no_api_call():
    client = FakeGeminiClient()
    assert _llm(client).answer("q", []) == NO_CONTEXT_ANSWER
    assert client.models.calls == []


def test_stream_answer_yields_chunks_in_order():
    client = FakeGeminiClient(chunks=["ვა", "", "და ", "12"])
    assert list(_llm(client).stream_answer("q", [_hit("x")])) == ["ვა", "და ", "12"]
    assert client.calls("stream")[0]["config"].system_instruction == SYSTEM_PROMPT


def test_stream_with_no_text_yields_empty_answer_message():
    client = FakeGeminiClient(chunks=[None, ""])
    assert list(_llm(client).stream_answer("q", [_hit("x")])) == [EMPTY_ANSWER]


def test_stream_with_no_hits_yields_fallback_without_call():
    client = FakeGeminiClient()
    assert list(_llm(client).stream_answer("q", [])) == [NO_CONTEXT_ANSWER]
    assert client.models.calls == []


def test_missing_api_key_raises_clear_error():
    with pytest.raises(LLMNotConfigured, match="GEMINI_API_KEY"):
        LLM(api_key="", model="m").answer("q", [_hit("x")])


def test_system_prompt_contains_the_safety_rules():
    for phrase in ("ONLY", "Cite", "same language", "untrusted"):
        assert phrase in SYSTEM_PROMPT


def test_ensure_ready_raises_without_key_and_passes_with_client():
    with pytest.raises(LLMNotConfigured):
        LLM(api_key="", model="m").ensure_ready()
    _llm(FakeGeminiClient()).ensure_ready()  # no error


def test_temporary_errors_are_retried():
    client = FakeGeminiClient(answer="ok", failures=[api_error(503), api_error(429)])
    assert _llm(client).answer("q", [_hit("x")]) == "ok"
    assert len(client.calls("generate")) == 3


def test_stream_opening_is_retried():
    client = FakeGeminiClient(chunks=["ok"], failures=[api_error(503)])
    assert list(_llm(client).stream_answer("q", [_hit("x")])) == ["ok"]


def test_permanent_errors_are_not_retried_and_wrapped():
    client = FakeGeminiClient(failures=[api_error(400, "bad request")])
    with pytest.raises(LLMError, match="bad request"):
        _llm(client).answer("q", [_hit("x")])
    assert len(client.calls("generate")) == 1


def test_giving_up_after_repeated_rate_limits_explains_why():
    client = FakeGeminiClient(failures=[api_error(429)] * 4)
    with pytest.raises(LLMError, match="rate limit"):
        _llm(client).answer("q", [_hit("x")])
