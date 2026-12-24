"""
A function_call_output without a call_id (Codex hands a task over between sessions as one, with no
paired function_call) must reach the provider as a user turn, not vanish and not get a made-up call_id.
"""

import pytest

from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)

_TASK: str = "Task: the code word is PINEAPPLE"


def _chat_messages(items: list[dict[str, object]]) -> list[dict[str, object]]:
    request = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="claude-opus-5-6",
        input=items,
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    return request["messages"]


@pytest.mark.parametrize("call_id", [None, ""])
def test_tool_output_without_call_id_becomes_a_user_message(call_id: str | None) -> None:
    item: dict[str, object] = {"type": "function_call_output", "name": "create_thread", "output": _TASK}
    if call_id is not None:
        item["call_id"] = call_id

    messages = LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
        item
    )

    assert [dict(message) for message in messages] == [{"role": "user", "content": _TASK}]


def test_tool_output_without_call_id_and_without_text_is_dropped() -> None:
    messages = LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
        {"type": "function_call_output", "output": ""}
    )

    assert messages == []


def test_tool_output_with_call_id_is_still_a_tool_message() -> None:
    messages = LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
        {"type": "function_call_output", "call_id": "call_1", "output": "RESULT"}
    )

    assert [dict(message) for message in messages] == [{"role": "tool", "content": "RESULT", "tool_call_id": "call_1"}]


def test_handed_over_task_survives_after_the_intro_message() -> None:
    messages = _chat_messages(
        [
            {"role": "user", "content": "intro"},
            {"type": "function_call_output", "name": "create_thread", "output": _TASK},
        ]
    )

    assert messages == [{"role": "user", "content": "intro"}, {"role": "user", "content": _TASK}]


def test_handed_over_task_after_an_assistant_reply_does_not_leave_the_assistant_last() -> None:
    messages = _chat_messages(
        [
            {"role": "user", "content": "intro"},
            {"role": "assistant", "content": "ready"},
            {"type": "function_call_output", "name": "create_thread", "output": _TASK},
        ]
    )

    assert messages[-1] == {"role": "user", "content": _TASK}
    assert all(message["role"] != "tool" for message in messages)
