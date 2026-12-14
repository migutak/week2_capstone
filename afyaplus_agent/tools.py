"""The agent's functional tool space: three tools, each with one clear job.

Design rules (rubric: "no tool overload", "defensive exception handling"):
- Every tool has type hints, a Pydantic argument schema and a docstring the model reads.
- No tool raises into the agent loop. Bad input or an internal failure comes back as a
  short "ERROR: ..." string the model can explain to the user or correct and retry.
"""

from __future__ import annotations

import logging
import math

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .knowledge import AfyaPlusManualRetriever

log = logging.getLogger(__name__)

NO_CONTEXT = "NO_GROUNDED_CONTEXT: the AfyaPlus manual has no section matching this question."

_retriever = AfyaPlusManualRetriever()


# --------------------------------------------------------------------------- RAG
class ManualQuery(BaseModel):
    query: str = Field(
        description="A focused search phrase about AfyaPlus cover, limits, waiting periods, "
        "pre-authorisation, claims, routing, formulary or data protection."
    )


@tool("search_afyaplus_manual", args_schema=ManualQuery)
def search_afyaplus_manual(query: str) -> str:
    """Search the official AfyaPlus knowledge manual and return matching excerpts with sources.

    Use this for ANY question about plans, benefit limits, co-payments, waiting periods,
    exclusions, pre-authorisation, claims, clinical routing, the formulary, dosing reference
    values or data protection. Each excerpt starts with [source: <file> > <section>].
    If it returns NO_GROUNDED_CONTEXT, the manual does not cover the question.
    """
    try:
        query = query.strip()
        if not query:
            return "ERROR: query is empty. Provide a search phrase."
        docs = _retriever.invoke(query)
    except Exception as exc:  # network, auth or index failure must not kill the loop
        log.exception("Manual search failed")
        return f"ERROR: knowledge manual unavailable ({type(exc).__name__}). Do not guess an answer."
    if not docs:
        return NO_CONTEXT
    return "\n\n".join(
        f"[source: {d.metadata['source']} > {d.metadata['section']} | score {d.metadata['score']}]\n"
        f"{d.page_content}"
        for d in docs
    )


# ------------------------------------------------------------- medication volume
class MedicationVolumeInput(BaseModel):
    dose_mg_per_kg: float = Field(description="Prescribed dose in mg per kg of body weight, e.g. 15.")
    weight_kg: float = Field(description="Patient's measured body weight in kg, e.g. 12.5.")
    concentration_mg_per_ml: float = Field(
        description="Strength of the liquid in mg per mL. For '120 mg/5 mL' pass 24."
    )
    max_single_dose_mg: float | None = Field(
        default=None, description="Optional ceiling for one dose in mg, from the formulary."
    )


@tool("calculate_medication_volume", args_schema=MedicationVolumeInput)
def calculate_medication_volume(
    dose_mg_per_kg: float,
    weight_kg: float,
    concentration_mg_per_ml: float,
    max_single_dose_mg: float | None = None,
) -> str:
    """Calculate the volume (mL) of an oral liquid for one weight-based dose.

    Formula: dose_mg = dose_mg_per_kg * weight_kg (capped at max_single_dose_mg if given);
    volume_ml = dose_mg / concentration_mg_per_ml, rounded to the nearest 0.5 mL.
    Take dose and concentration from the manual (search_afyaplus_manual) first.
    This is arithmetic only, not a prescription.
    """
    try:
        values = {
            "dose_mg_per_kg": float(dose_mg_per_kg),
            "weight_kg": float(weight_kg),
            "concentration_mg_per_ml": float(concentration_mg_per_ml),
        }
        for name, value in values.items():
            if not math.isfinite(value) or value <= 0:
                return f"ERROR: {name} must be a positive number, got {value}."
        if values["weight_kg"] > 250:
            return f"ERROR: weight_kg={values['weight_kg']} is not plausible. Check the unit (kg)."
        if values["dose_mg_per_kg"] > 100:
            return f"ERROR: dose_mg_per_kg={values['dose_mg_per_kg']} is implausibly high. Check the value."

        dose_mg = values["dose_mg_per_kg"] * values["weight_kg"]
        capped = False
        if max_single_dose_mg is not None:
            ceiling = float(max_single_dose_mg)
            if not math.isfinite(ceiling) or ceiling <= 0:
                return f"ERROR: max_single_dose_mg must be a positive number, got {ceiling}."
            if dose_mg > ceiling:
                dose_mg, capped = ceiling, True

        volume_ml = dose_mg / values["concentration_mg_per_ml"]
        rounded = round(volume_ml * 2) / 2
    except (TypeError, ValueError) as exc:
        return f"ERROR: invalid numeric input ({exc})."
    except ZeroDivisionError:
        return "ERROR: concentration_mg_per_ml cannot be zero."

    result = (
        f"dose = {dose_mg:g} mg; volume = {volume_ml:.2f} mL "
        f"(rounded to {rounded:g} mL for an oral syringe)"
    )
    if capped:
        result += "; NOTE: capped at the maximum single dose, refer to the nurse triage line"
    return result


# ------------------------------------------------------------------------- BMI
class BMIInput(BaseModel):
    weight_kg: float = Field(description="Body weight in kilograms.")
    height_cm: float = Field(description="Height in centimetres, e.g. 172.")


@tool("calculate_bmi", args_schema=BMIInput)
def calculate_bmi(weight_kg: float, height_cm: float) -> str:
    """Calculate an adult's Body Mass Index and its category (weight kg / height m squared).

    Categories: below 18.5 underweight, 18.5-24.9 healthy, 25-29.9 overweight,
    30 and above obesity. Use for wellness-programme eligibility questions.
    """
    try:
        weight, height = float(weight_kg), float(height_cm)
        if not (math.isfinite(weight) and 2 <= weight <= 400):
            return f"ERROR: weight_kg={weight} is outside the plausible range 2-400 kg."
        if not (math.isfinite(height) and 50 <= height <= 260):
            return f"ERROR: height_cm={height} is outside 50-260 cm. Was it given in metres?"
        bmi = weight / (height / 100) ** 2
    except (TypeError, ValueError) as exc:
        return f"ERROR: invalid numeric input ({exc})."

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Healthy weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obesity"
    return f"BMI = {bmi:.1f} ({category})"


TOOLS = [search_afyaplus_manual, calculate_medication_volume, calculate_bmi]
