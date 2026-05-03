import csv
import json

def format_inr_indian(amount_int: int) -> str:
    s = str(amount_int)
    if len(s) <= 3:
        return s
    result = s[-3:]
    s = s[:-3]
    while len(s) > 2:
        result = s[-2:] + "," + result
        s = s[:-2]
    if s:
        result = s + "," + result
    return result


def format_capital_description(capital_data: dict, is_before: bool) -> str:
    total = capital_data.get("total_inr", {})
    eq_count = capital_data.get("equity_count", {})
    eq_fv = capital_data.get("equity_face_value", {})
    pref_count = capital_data.get("preference_count", {})
    pref_fv = capital_data.get("preference_face_value", {})

    # Missing field handling
    missing_fields = []
    if total.get("flag") == "NOT_FOUND_IN_DOCUMENT":
        missing_fields.append("total_amount")
    if eq_count.get("flag") == "NOT_FOUND_IN_DOCUMENT":
        missing_fields.append("equity_count")

    if missing_fields:
        return f"[DATA INCOMPLETE — missing: {', '.join(missing_fields)}]"

    total_val = total.get("value") or 0
    eq_val = eq_count.get("value") or 0
    fv_val = eq_fv.get("value") or 10

    result = f"₹{format_inr_indian(total_val)} divided into {format_inr_indian(eq_val)} Equity Shares of ₹{fv_val} each"

    pref_val = pref_count.get("value") if pref_count else 0
    pref_val = pref_val if pref_val else 0

    if pref_val > 0:
        pref_fv_val = pref_fv.get("value") or 10
        result += f" and {format_inr_indian(pref_val)} Preference Shares of ₹{pref_fv_val} each"

    return result


def build_capital_structure_table(all_processed_sh7s: list) -> tuple:

    def parse_date(date_str):
        from datetime import datetime
        if not date_str:
            return datetime.max

        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(date_str, fmt)
            except:
                continue

        return datetime.max

    def safe_field(field):
        if not field:
            return "[MISSING]"
        if field.get("value") is not None:
            return field["value"]
        return f"[FLAG: {field.get('flag', 'UNKNOWN')}]"

    sorted_sh7s = sorted(
        all_processed_sh7s,
        key=lambda x: parse_date(x["extracted"].get("resolution_date", {}).get("value"))
    )

    table_rows = []
    audit_trail = []

    for sh7 in sorted_sh7s:
        ext = sh7["extracted"]
        conflicts = sh7["conflicts"]
        confidence = sh7["confidence"]
        doc_id = sh7["document_id"]

        from_desc = format_capital_description({
            "total_inr": ext.get("capital_before_total_inr", {}),
            "equity_count": ext.get("capital_before_equity_count", {}),
            "equity_face_value": ext.get("capital_before_equity_face_value_inr", {}),
            "preference_count": ext.get("capital_before_preference_count", {}),
            "preference_face_value": ext.get("capital_before_preference_face_value_inr", {})
        }, is_before=True)

        to_desc = format_capital_description({
            "total_inr": ext.get("capital_after_total_inr", {}),
            "equity_count": ext.get("capital_after_equity_count", {}),
            "equity_face_value": ext.get("capital_after_equity_face_value_inr", {}),
            "preference_count": ext.get("capital_after_preference_count", {}),
            "preference_face_value": ext.get("capital_after_preference_face_value_inr", {})
        }, is_before=False)

        resolution_date = ext.get("resolution_date", {})
        meeting_type = ext.get("meeting_type", {})

        conflict_summary = "; ".join([c["message"] for c in conflicts]) if conflicts else "None"

        row = {
            "date_of_shareholder_meeting": safe_field(resolution_date),
            "particulars_from": from_desc,
            "particulars_to": to_desc,
            "agm_egm": safe_field(meeting_type),
            "source_document": doc_id,
            "corroborated_by": ", ".join(sh7.get("validated_attachment_ids", [])),
            "confidence_score": confidence,
            "conflicts_flags": conflict_summary
        }

        table_rows.append(row)

        audit_trail.append({
            "row_source": doc_id,
            "all_fields": ext,
            "conflicts": conflicts,
            "confidence": confidence,
            "attachments_checked": sh7.get("validated_attachment_ids", [])
        })

    return table_rows, audit_trail


def export_csv(table_rows: list, path: str):
    if not table_rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table_rows[0].keys())
        writer.writeheader()
        writer.writerows(table_rows)


def export_audit(audit_trail: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(audit_trail, f, indent=2, ensure_ascii=False)