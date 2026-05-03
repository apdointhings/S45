from datetime import datetime


def _parse_any_date(date_str: str):
    """
    Parse a date string in any of the common formats used across SH-7 and attachments.
    Returns a datetime object or None if parsing fails.
    """
    if not date_str:
        return None
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except ValueError:
            continue
    return None


def validate_sh7_against_attachments(sh7_data: dict, attachments: list) -> list:
    """
    Checks SH-7 extracted data against each attachment.
    Returns a list of conflicts found.
    """
    conflicts = []

    sh7_capital = sh7_data.get("capital_after_total_inr", {}).get("value")
    sh7_date    = sh7_data.get("resolution_date", {}).get("value")

    for att in attachments:
        # ── Resolve attachment type and ID ─────────────────────────────────
        # Check both doc_type and doc_type_normalized (set by classify.py)
        att_type = (
            att.get("doc_type_normalized", "").lower()
            or att.get("doc_type", "").lower()
        )
        att_id = (
            att.get("document_id")
            or att.get("doc_id")
            or "UNKNOWN_DOC"
        )
        fields = att.get("structured_fields") or {}

        # Only validate against resolution-type documents
        if att_type not in {
            "board_resolution", "egm_resolution", "agm_resolution",
            "special_resolution", "board_resolution", "egm_resolution"
        }:
            continue

        # ── Capital conflict check ─────────────────────────────────────────
        att_capital = (
            fields.get("authorised_capital_after")
            or fields.get("approved_after")
            or fields.get("capital_after_stated")
        )

        if att_capital is not None and sh7_capital is not None:
            try:
                if int(att_capital) != int(sh7_capital):
                    conflicts.append({
                        "conflict_type":    "CAPITAL_MISMATCH",
                        "field":            "capital_after_total_inr",
                        "sh7_value":        sh7_capital,
                        "attachment_value": int(att_capital),
                        "attachment_doc":   att_id,
                        "severity":         "HIGH",
                        "message": (
                            f"SH-7 states ₹{sh7_capital:,} but "
                            f"{att_id} states ₹{int(att_capital):,}"
                        )
                    })
            except (TypeError, ValueError):
                conflicts.append({
                    "conflict_type":    "CAPITAL_PARSE_ERROR",
                    "field":            "capital_after_total_inr",
                    "sh7_value":        sh7_capital,
                    "attachment_value": att_capital,
                    "attachment_doc":   att_id,
                    "severity":         "MEDIUM",
                    "message":          f"Could not compare capital values for {att_id}"
                })

        # ── Date conflict check ────────────────────────────────────────────
        # FIX: parse both dates before comparing so that
        # "10/06/2016" and "2016-06-10" are recognised as the same date
        att_date_str = att.get("document_date") or att.get("date")

        if att_date_str and sh7_date:
            parsed_sh7 = _parse_any_date(sh7_date)
            parsed_att = _parse_any_date(att_date_str)

            if parsed_sh7 and parsed_att and parsed_sh7 != parsed_att:
                conflicts.append({
                    "conflict_type":    "DATE_MISMATCH",
                    "field":            "resolution_date",
                    "sh7_value":        sh7_date,
                    "attachment_value": att_date_str,
                    "attachment_doc":   att_id,
                    "severity":         "MEDIUM",
                    "message": (
                        f"SH-7 resolution date {sh7_date} != "
                        f"{att_id} date {att_date_str}"
                    )
                })

    return conflicts


def calculate_confidence(extracted: dict, conflicts: list) -> float:
    """
    Score 0.0–1.0 based on missing fields, ambiguous fields, and conflicts.
    """
    if not isinstance(extracted, dict):
        return 0.0

    total_fields = max(len(extracted), 1)

    missing = sum(
        1 for v in extracted.values()
        if isinstance(v, dict) and v.get("flag") == "NOT_FOUND_IN_DOCUMENT"
    )
    ambiguous = sum(
        1 for v in extracted.values()
        if isinstance(v, dict) and v.get("flag") == "AMBIGUOUS_REQUIRES_REVIEW"
    )
    high_conflicts  = sum(1 for c in conflicts if c.get("severity") == "HIGH")
    medium_conflicts = sum(1 for c in conflicts if c.get("severity") == "MEDIUM")

    score = 1.0
    score -= (missing   / total_fields) * 0.4
    score -= (ambiguous / total_fields) * 0.2
    score -= high_conflicts   * 0.15
    score -= medium_conflicts * 0.05   # medium conflicts now also reduce confidence slightly

    return max(0.0, round(score, 2))