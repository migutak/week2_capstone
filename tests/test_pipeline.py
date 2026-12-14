"""Pipeline tests with a stub agent: prove masking happens before the model and
de-masking happens after it, and that the audit log never stores raw PII."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from afyaplus_agent import config
from afyaplus_agent.pipeline import FALLBACK_REPLY, AfyaPlusSession

RAW = "Is maternity covered? Call 0712 345 678 or mail amina@gmail.com"


class StubAgent:
    """Records what it was sent and replies using the placeholders it saw."""

    def __init__(self) -> None:
        self.received: list[str] = []

    def invoke(self, payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        text = payload["messages"][0]["content"]
        self.received.append(text)
        return {
            "messages": [
                HumanMessage(text),
                AIMessage("", tool_calls=[{"name": "search_afyaplus_manual", "args": {"query": "x"}, "id": "1"}]),
                ToolMessage("[source: 01_benefit_schedule.md > Annual limits]", tool_call_id="1",
                            name="search_afyaplus_manual"),
                AIMessage("Not on Msingi (source: 01_benefit_schedule.md). We will call [PHONE_1].",
                          usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
            ]
        }


class BrokenAgent:
    def invoke(self, *a: Any, **k: Any) -> None:
        raise TimeoutError("model down")


@pytest.fixture(autouse=True)
def tmp_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(config, "AUDIT_LOG", tmp_path / "audit.jsonl")
    return tmp_path


def test_model_only_sees_masked_text_and_user_gets_demasked_answer() -> None:
    stub = StubAgent()
    result = AfyaPlusSession(agent=stub).ask(RAW)

    assert stub.received == ["Is maternity covered? Call [PHONE_1] or mail [EMAIL_1]"]
    assert "0712 345 678" in result.answer and "[PHONE_1]" not in result.answer
    assert result.tools_used == ["search_afyaplus_manual"]
    assert result.tokens == {"input": 10, "output": 5}


def test_audit_log_has_no_raw_pii() -> None:
    AfyaPlusSession(agent=StubAgent()).ask(RAW)
    line = config.AUDIT_LOG.read_text(encoding="utf-8")
    assert "0712" not in line and "amina@" not in line
    entry = json.loads(line)
    assert entry["pii_masked"] == {"PHONE": 1, "EMAIL": 1}


def test_agent_failure_returns_safe_fallback() -> None:
    assert AfyaPlusSession(agent=BrokenAgent()).ask("hello").answer == FALLBACK_REPLY


def test_sessions_do_not_share_vaults() -> None:
    a, b = AfyaPlusSession(agent=StubAgent()), AfyaPlusSession(agent=StubAgent())
    a.ask("my number is 0712345678")
    assert b.vault.demask("[PHONE_1]") == "[PHONE_1]"
    assert a.session_id != b.session_id
