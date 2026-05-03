import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

EXTRACTION_PROMPT = """You are a financial document extraction specialist for Indian MCA filings.

Extract the following fields from the SH-7 document below.

RULES:
- Return ONLY a valid JSON object. No explanation. No markdown. No code fences.
- If a field is clearly present in the document, return its value.
- If a field is NOT present, return null for that field.
- Never guess or calculate a missing value.
- For integer fields, return plain integers only (e.g. 150000 not "Rs. 1,50,000").
- For date fields, return in DD/MM/YYYY format.
- For meeting_type, return exactly one word only: AGM or EGM or Board or null. No other text.
- For face value fields, return the value PER SINGLE SHARE only (typically 10). Do NOT return the total capital amount.

Return this exact JSON structure with all 16 keys:
{{
  "resolution_date": "DD/MM/YYYY or null",
  "meeting_type": "AGM or EGM or Board or null — one word only",
  "resolution_type": "Ordinary or Special or null",
  "capital_before_total_inr": integer or null,
  "capital_after_total_inr": integer or null,
  "capital_before_equity_count": integer or null,
  "capital_after_equity_count": integer or null,
  "capital_before_equity_face_value_inr": "face value PER SINGLE SHARE in rupees (e.g. 10), NOT total capital",
  "capital_after_equity_face_value_inr": "face value PER SINGLE SHARE in rupees (e.g. 10), NOT total capital",
  "capital_before_preference_count": integer or null,
  "capital_after_preference_count": integer or null,
  "capital_before_preference_face_value_inr": integer or null,
  "capital_after_preference_face_value_inr": integer or null,
  "filing_srn": "string or null",
  "signatory_name": "string or null",
  "signatory_din": "string or null"
}}

Document:
{document_text}"""


def build_document_text(doc: dict) -> str:
    """
    Converts SH-7 JSON into readable text for the LLM.
    Priority: raw_text first (already prose), then structured_fields, then top-level fields.
    """
    parts = []

    if doc.get("raw_text"):
        parts.append(doc["raw_text"])

    sf = doc.get("structured_fields") or {}
    if sf:
        parts.append("\nStructured Data:")
        if sf.get("resolution_date"):
            parts.append(f"Resolution Date: {sf['resolution_date']}")
        if sf.get("meeting_type"):
            parts.append(f"Meeting Type: {sf['meeting_type']}")
        if sf.get("authorised_capital_before") is not None:
            parts.append(f"Authorised Capital Before: Rs. {sf['authorised_capital_before']}")
        if sf.get("authorised_capital_after") is not None:
            parts.append(f"Authorised Capital After: Rs. {sf['authorised_capital_after']}")
        if sf.get("shares_before") is not None:
            parts.append(f"Equity Shares Before: {sf['shares_before']}")
        if sf.get("shares_after") is not None:
            parts.append(f"Equity Shares After: {sf['shares_after']}")
        if sf.get("face_value_per_share") is not None:
            parts.append(f"Face Value Per Single Share: Rs. {sf['face_value_per_share']} (this is per share, not total)")
        if sf.get("share_class"):
            parts.append(f"Share Class: {sf['share_class']}")
        if sf.get("filing_date"):
            parts.append(f"Filing Date: {sf['filing_date']}")
        if sf.get("share_class_mix"):
            mix = sf["share_class_mix"]
            parts.append(f"Share Class Mix: {json.dumps(mix)}")

    parts.append("\nDocument Metadata:")
    if doc.get("company_name"):
        parts.append(f"Company: {doc['company_name']}")
    if doc.get("cin"):
        parts.append(f"CIN: {doc['cin']}")
    if doc.get("document_date") or doc.get("effective_date"):
        parts.append(f"Document Date: {doc.get('document_date') or doc.get('effective_date')}")
    if doc.get("meeting_type"):
        parts.append(f"Meeting Type: {doc['meeting_type']}")
    if doc.get("srn"):
        parts.append(f"SRN: {doc['srn']}")
    if doc.get("signatory_name"):
        parts.append(f"Signatory: {doc['signatory_name']}")
    if doc.get("signatory_din"):
        parts.append(f"DIN: {doc['signatory_din']}")

    return "\n".join(parts)


def wrap_field(value, doc_id):
    """Wrap a plain value into the standard {value, flag, source_document} schema."""
    if value is None:
        return {
            "value": None,
            "flag": "NOT_FOUND_IN_DOCUMENT",
            "source_document": doc_id
        }
    return {
        "value": value,
        "flag": None,
        "source_document": doc_id
    }


def _sanitize_meeting_type(value):
    """
    Ensure meeting_type is exactly one of: AGM, EGM, Board, or None.
    Guards against LLM returning long strings like 'Board and shareholders'.
    """
    if value is None:
        return None
    value_str = str(value).strip()
    for valid in ["AGM", "EGM", "Board"]:
        if valid.lower() in value_str.lower():
            return valid
    return None


def _sanitize_face_value(value, capital_total):
    """
    Guard against LLM returning total capital instead of face value per share.
    Face value is almost always 10 in Indian companies.
    If the returned value equals the total capital, it is wrong — return None.
    """
    if value is None:
        return None
    try:
        fv = int(value)
        if capital_total and fv == int(capital_total):
            return None
        if fv > 1000:
            return None
        return fv
    except (TypeError, ValueError):
        return None


def extract_from_sh7(doc: dict) -> dict:
    doc_id        = doc.get("document_id") or doc.get("doc_id") or "UNKNOWN_DOC"
    document_text = build_document_text(doc)
    prompt = EXTRACTION_PROMPT.format(document_text=document_text)
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a financial document extraction specialist. "
                    "You return only valid JSON with no explanation, "
                    "no markdown, no code fences."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    raw_response = response.choices[0].message.content.strip()

    if raw_response.startswith("```"):
        lines = raw_response.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw_response = "\n".join(lines).strip()

    try:
        extracted_raw = json.loads(raw_response)
    except json.JSONDecodeError:
        print(f"LLM returned unparseable response for {doc_id}")
        print(f"Raw (first 300 chars): {raw_response[:300]}")
        extracted_raw = {}

    extracted_raw["meeting_type"] = _sanitize_meeting_type(
        extracted_raw.get("meeting_type")
    )

    capital_before = extracted_raw.get("capital_before_total_inr")
    capital_after  = extracted_raw.get("capital_after_total_inr")

    extracted_raw["capital_before_equity_face_value_inr"] = _sanitize_face_value(
        extracted_raw.get("capital_before_equity_face_value_inr"),
        capital_before
    )
    extracted_raw["capital_after_equity_face_value_inr"] = _sanitize_face_value(
        extracted_raw.get("capital_after_equity_face_value_inr"),
        capital_after
    )

    all_fields = [
        "resolution_date",
        "meeting_type",
        "resolution_type",
        "capital_before_total_inr",
        "capital_after_total_inr",
        "capital_before_equity_count",
        "capital_after_equity_count",
        "capital_before_equity_face_value_inr",
        "capital_after_equity_face_value_inr",
        "capital_before_preference_count",
        "capital_after_preference_count",
        "capital_before_preference_face_value_inr",
        "capital_after_preference_face_value_inr",
        "filing_srn",
        "signatory_name",
        "signatory_din",
    ]

    extracted = {}
    for field in all_fields:
        raw = extracted_raw.get(field)

        if isinstance(raw, dict):
            raw["source_document"] = doc_id
            extracted[field] = raw
        else:
            extracted[field] = wrap_field(raw, doc_id)

    return extracted