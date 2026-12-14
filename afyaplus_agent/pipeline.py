"""End-to-end request pipeline:

raw input -> PII masking -> agent (memory + tools + RAG) -> outbound check -> de-masking -> user

Only masked text ever reaches OpenAI, the conversation memory or the audit log.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from . import config
from .agent import build_agent
from .privacy import PIIVault, contains_pii

log = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "Sorry, I could not complete that request. Please contact AfyaPlus member services. "
    "If this is a medical emergency, call 1199 or go to the nearest emergency department."
)


@dataclass
class TurnResult:
    answer: str  # de-masked, shown to the user
    masked_input: str
    masked_answer: str
    pii_found: list[str]
    tools_used: list[str]
    tokens: dict[str, int]


@dataclass
class AfyaPlusSession:
    """One conversation. Holds its own PII vault and memory thread."""

    agent: Any = field(default_factory=build_agent)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    vault: PIIVault = field(default_factory=PIIVault)

    def ask(self, raw_text: str) -> TurnResult:
        masked_input, pii_found = self.vault.mask(raw_text)
        if contains_pii(masked_input):  # defence in depth: never send unmasked PII
            raise RuntimeError("PII masking failed; request blocked")

        tools_used: list[str] = []
        tokens = {"input": 0, "output": 0}
        try:
            state = self.agent.invoke(
                {"messages": [{"role": "user", "content": masked_input}]},
                config={"configurable": {"thread_id": self.session_id}},
            )
            new_messages = _messages_of_this_turn(state["messages"])
            for msg in new_messages:
                if isinstance(msg, ToolMessage):
                    tools_used.append(msg.name or "tool")
                if isinstance(msg, AIMessage) and msg.usage_metadata:
                    tokens["input"] += msg.usage_metadata.get("input_tokens", 0)
                    tokens["output"] += msg.usage_metadata.get("output_tokens", 0)
            final = next(
                (m for m in reversed(new_messages) if isinstance(m, AIMessage) and m.content), None
            )
            masked_answer = str(final.content) if final else FALLBACK_REPLY
        except Exception:
            log.exception("Agent run failed")
            masked_answer = FALLBACK_REPLY

        answer = self.vault.demask(masked_answer)  # compliance de-masking, last step
        result = TurnResult(answer, masked_input, masked_answer, pii_found, tools_used, tokens)
        _audit(self.session_id, result)
        return result


def _messages_of_this_turn(messages: list[Any]) -> list[Any]:
    """Messages after the most recent user message."""
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", None) == "human":
            return messages[i + 1 :]
    return messages


def _audit(session_id: str, result: TurnResult) -> None:
    """Append one JSON line per turn. Masked text only: no raw PII is written to disk."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": session_id,
        "input": result.masked_input,
        "pii_masked": {k: result.pii_found.count(k) for k in set(result.pii_found)},
        "tools": result.tools_used,
        "tokens": result.tokens,
        "answer": result.masked_answer,
    }
    with config.AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
