import json
import glob
from pathlib import Path
from extract import extract_from_sh7
from validate import validate_sh7_against_attachments, calculate_confidence
from build_table import build_capital_structure_table, export_csv, export_audit

INPUT_DIR = Path("data/input")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

def main():
    print("=== DRHP Capital Structure Agent — Nexus Brightlearn ===\n")
    
    # Step 1: Load all SH-7s
    sh7_files = sorted(INPUT_DIR.glob("sh7_*/sh7_*.json"))
    print(f"Found {len(sh7_files)} SH-7 documents\n")
    
    all_processed = []
    
    for sh7_path in sh7_files:
        sh7_doc = load_json(sh7_path)
        doc_id = sh7_doc["doc_id"]
        print(f"Processing {doc_id}...")
        
        # Step 2: Extract structured data via LLM
        extracted = extract_from_sh7(sh7_doc)
        
        # Step 3: Load and validate against attachments
        attachments = []
        validated_ids = []
        for att_id in sh7_doc.get("attachments", []):
            att_path = Path(sh7_path).parent / f"{att_id.lower()}.json"
            if att_path.exists():
                att_doc = load_json(str(att_path))
                attachments.append(att_doc)
                validated_ids.append(att_id)
            else:
                print(f"Attachment {att_id} not found on disk")
        
        # Step 4: Cross-document conflict detection
        conflicts = validate_sh7_against_attachments(extracted, attachments)
        confidence = calculate_confidence(extracted, conflicts)
        
        # Report findings
        if conflicts:
            print(f" {len(conflicts)} conflict(s) found:")
            for c in conflicts:
                print(f"     [{c['severity']}] {c['message']}")
        else:
            print(f" No conflicts found")
        print(f" Confidence: {confidence}")
        
        all_processed.append({
            "document_id": doc_id,
            "extracted": extracted,
            "conflicts": conflicts,
            "confidence": confidence,
            "validated_attachment_ids": validated_ids
        })
        print()
    
    # Step 5: Build and export table
    table_rows, audit_trail = build_capital_structure_table(all_processed)
    
    export_csv(table_rows, str(OUTPUT_DIR / "capital_structure.csv"))
    export_audit(audit_trail, str(OUTPUT_DIR / "audit_trail.json"))
    
    # Print table to console
    print("\n=== AUTHORISED SHARE CAPITAL — DRHP TABLE ===\n")
    print(f"{'Date':<15} {'From':<50} {'To':<65} {'Type':<6} {'Confidence':<12} {'Flags'}")
    print("-" * 160)
    for row in table_rows:
        flags = "CONFLICT" if row["conflicts_flags"] != "None" else "Correct"
        print(f"{row['date_of_shareholder_meeting']:<15} {row['particulars_from']:<50} {row['particulars_to']:<65} {row['agm_egm']:<6} {str(row['confidence_score']):<12} {flags}")
    
    print(f"\nOutput saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()