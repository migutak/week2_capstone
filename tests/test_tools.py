"""Tool tests. The two calculators need no network; the search tool is tested with a stub."""

import pytest

from afyaplus_agent import tools


def vol(**kw: object) -> str:
    return tools.calculate_medication_volume.invoke(kw)


def test_paracetamol_volume() -> None:
    # 15 mg/kg * 12 kg = 180 mg; 180 / 24 mg/mL = 7.5 mL
    out = vol(dose_mg_per_kg=15, weight_kg=12, concentration_mg_per_ml=24)
    assert "dose = 180 mg" in out and "7.50 mL" in out and "7.5 mL" in out


def test_rounds_to_half_ml() -> None:
    # 25 * 9.3 = 232.5 mg / 50 = 4.65 mL -> 4.5 mL
    out = vol(dose_mg_per_kg=25, weight_kg=9.3, concentration_mg_per_ml=50)
    assert "4.65 mL" in out and "rounded to 4.5 mL" in out


def test_caps_at_max_single_dose() -> None:
    out = vol(dose_mg_per_kg=15, weight_kg=80, concentration_mg_per_ml=24, max_single_dose_mg=1000)
    assert "dose = 1000 mg" in out and "capped" in out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dose_mg_per_kg": 15, "weight_kg": 0, "concentration_mg_per_ml": 24},
        {"dose_mg_per_kg": -1, "weight_kg": 10, "concentration_mg_per_ml": 24},
        {"dose_mg_per_kg": 15, "weight_kg": 10, "concentration_mg_per_ml": 0},
        {"dose_mg_per_kg": 15, "weight_kg": 900, "concentration_mg_per_ml": 24},
        {"dose_mg_per_kg": 15, "weight_kg": float("nan"), "concentration_mg_per_ml": 24},
        {"dose_mg_per_kg": 15, "weight_kg": 10, "concentration_mg_per_ml": 24, "max_single_dose_mg": -5},
    ],
)
def test_bad_medication_input_returns_error_not_exception(kwargs: dict) -> None:
    assert vol(**kwargs).startswith("ERROR:")


def test_bmi_categories() -> None:
    assert tools.calculate_bmi.invoke({"weight_kg": 70, "height_cm": 175}) == "BMI = 22.9 (Healthy weight)"
    assert "Obesity" in tools.calculate_bmi.invoke({"weight_kg": 110, "height_cm": 170})


def test_bmi_rejects_metres() -> None:
    assert tools.calculate_bmi.invoke({"weight_kg": 70, "height_cm": 1.75}).startswith("ERROR:")


def test_search_formats_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.documents import Document

    fake = [Document(page_content="Maternity: Not covered on Msingi.",
                     metadata={"source": "01_benefit_schedule.md", "section": "Annual limits", "score": 0.61})]
    monkeypatch.setattr(type(tools._retriever), "invoke", lambda self, q: fake)
    out = tools.search_afyaplus_manual.invoke({"query": "maternity msingi"})
    assert out.startswith("[source: 01_benefit_schedule.md > Annual limits | score 0.61]")


def test_search_no_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(tools._retriever), "invoke", lambda self, q: [])
    assert tools.search_afyaplus_manual.invoke({"query": "capital of France"}) == tools.NO_CONTEXT


def test_search_failure_is_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: object, q: str) -> None:
        raise ConnectionError("offline")

    monkeypatch.setattr(type(tools._retriever), "invoke", boom)
    assert tools.search_afyaplus_manual.invoke({"query": "x"}).startswith("ERROR: knowledge manual unavailable")
