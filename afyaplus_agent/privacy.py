"""Privacy-masking middleware and compliance de-masking layer.

Kenya Data Protection Act (2019) alignment:
- s.25 data minimisation: the model never needs a patient's phone or email to answer
  a coverage or dosing question, so those values never leave this process.
- s.41 privacy by design: masking happens before the agent, the memory and the
  audit log ever see the text. The token->value map lives only in this object.
- s.48 cross-border transfer: OpenAI is outside Kenya, so only placeholders are sent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Emails: local part, @, domain with at least one dot. Case-insensitive.
EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)

# Kenyan phone numbers. Subscriber numbers are 9 digits starting with 7 (Safaricom,
# Airtel, Telkom mobile) or 1 (newer 01xx mobile ranges), or 2-6 for landlines
# with an area code (e.g. Nairobi 020). Accepted prefixes:
#   +254 / 254 / 00254 / (+254) / 0
# Separators between digit groups may be spaces, dots or hyphens, e.g.
#   +254 712 345 678, 254712345678, 0712-345-678, 0712 345678, (+254) 110 123 456,
#   0 712 345 678, +254-20-2345678, 020 234 5678
_SEP = r"[\s.\-]?"
PHONE_RE = re.compile(
    r"(?<![\w+])"  # not glued to a preceding digit/letter
    r"(?:(?:\(?\+?254\)?|00254)" + _SEP + r"|0" + _SEP + r")"  # country code or trunk 0
    r"(?:"
    r"[17]\d{2}" + _SEP + r"\d{3}" + _SEP + r"\d{3}"  # mobile: 7xx/1xx xxx xxx
    r"|[2-6]\d" + _SEP + r"\d{3}" + _SEP + r"\d{4}"  # landline: area code + 7 digits
    r"|[2-6]\d" + _SEP + r"\d{7}"
    r")"
    r"(?!\d)"
)

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    # Email first so digits inside an address are never read as a phone number.
    "EMAIL": EMAIL_RE,
    "PHONE": PHONE_RE,
}

_TOKEN_RE = re.compile(r"\[(?:EMAIL|PHONE)_\d+\]")


@dataclass
class PIIVault:
    """Session-scoped store mapping placeholder tokens to the original values.

    The same value always gets the same token within a session, so the agent can
    refer to "[PHONE_1]" consistently across turns.
    """

    _token_to_value: dict[str, str] = field(default_factory=dict)
    _value_to_token: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def _token_for(self, kind: str, value: str) -> str:
        key = f"{kind}:{_normalise(kind, value)}"
        if key not in self._value_to_token:
            self._counters[kind] = self._counters.get(kind, 0) + 1
            token = f"[{kind}_{self._counters[kind]}]"
            self._value_to_token[key] = token
            self._token_to_value[token] = value
        return self._value_to_token[key]

    def mask(self, text: str) -> tuple[str, list[str]]:
        """Replace every phone number and email with a placeholder token.

        Returns the masked text and the list of PII kinds found (for the audit log;
        the values themselves are never returned).
        """
        found: list[str] = []
        for kind, pattern in PII_PATTERNS.items():

            def _swap(match: re.Match[str], kind: str = kind) -> str:
                found.append(kind)
                return self._token_for(kind, match.group(0))

            text = pattern.sub(_swap, text)
        return text, found

    def demask(self, text: str) -> str:
        """Put the original values back. Unknown tokens are left untouched."""
        return _TOKEN_RE.sub(lambda m: self._token_to_value.get(m.group(0), m.group(0)), text)

    def __len__(self) -> int:
        return len(self._token_to_value)


def _normalise(kind: str, value: str) -> str:
    """Canonical form so '0712 345 678' and '+254712345678' share one token."""
    if kind == "EMAIL":
        return value.lower()
    digits = re.sub(r"\D", "", value)
    if digits.startswith("00254"):
        digits = digits[5:]
    elif digits.startswith("254"):
        digits = digits[3:]
    return digits.lstrip("0")


def contains_pii(text: str) -> bool:
    """True if any unmasked phone or email remains. Used as an outbound guard."""
    return any(p.search(text) for p in PII_PATTERNS.values())
