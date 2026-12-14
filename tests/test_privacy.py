import pytest

from afyaplus_agent.privacy import PIIVault, contains_pii

KENYAN_PHONES = [
    "+254712345678",
    "+254 712 345 678",
    "+254-712-345-678",
    "254712345678",
    "00254712345678",
    "(+254) 712 345 678",
    "0712345678",
    "0712 345 678",
    "0712-345-678",
    "0712 345678",
    "0 712 345 678",
    "0110 123 456",
    "+254 110 123456",
    "0757.123.456",
    "+254 20 234 5678",
    "020 2345678",
]

EMAILS = [
    "wanjiku@gmail.com",
    "j.otieno+claims@afyaplus.co.ke",
    "AMINA_H@Yahoo.CO.KE",
]

NOT_PII = [
    "Give 15 mg/kg every 6 hours",
    "Policy number AFP-2024-77812",
    "Child weighs 12.5 kg, BMI 22.4",
    "Invoice 1234567",
    "Claim ref 20241105",
    "Outpatient limit KES 150,000 per year",
]


@pytest.mark.parametrize("phone", KENYAN_PHONES)
def test_masks_kenyan_phone_formats(phone: str) -> None:
    masked, kinds = PIIVault().mask(f"Call me on {phone} please.")
    assert masked == "Call me on [PHONE_1] please."
    assert kinds == ["PHONE"]


@pytest.mark.parametrize("email", EMAILS)
def test_masks_emails(email: str) -> None:
    masked, kinds = PIIVault().mask(f"Email {email}, thanks")
    assert masked == "Email [EMAIL_1], thanks"
    assert kinds == ["EMAIL"]


@pytest.mark.parametrize("text", NOT_PII)
def test_leaves_clinical_and_policy_numbers_alone(text: str) -> None:
    masked, kinds = PIIVault().mask(text)
    assert masked == text
    assert kinds == []


def test_round_trip_restores_originals() -> None:
    vault = PIIVault()
    raw = "I'm on 0712 345 678 or amina@gmail.com; backup +254 733 000 111."
    masked, _ = vault.mask(raw)
    assert not contains_pii(masked)
    assert "[PHONE_1]" in masked and "[PHONE_2]" in masked and "[EMAIL_1]" in masked
    assert vault.demask(masked) == raw


def test_same_number_in_different_formats_gets_same_token() -> None:
    vault = PIIVault()
    a, _ = vault.mask("0712 345 678")
    b, _ = vault.mask("+254712345678")
    assert a == b == "[PHONE_1]"


def test_tokens_stable_across_turns() -> None:
    vault = PIIVault()
    vault.mask("my email is x@y.com")
    second, _ = vault.mask("again: x@y.com and z@y.com")
    assert second == "again: [EMAIL_1] and [EMAIL_2]"


def test_demask_ignores_unknown_tokens() -> None:
    assert PIIVault().demask("contact [PHONE_9]") == "contact [PHONE_9]"
