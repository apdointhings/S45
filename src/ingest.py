import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_documents(base_path: str) -> List[Dict[str, Any]]:
    """
    Loads grouped SH-7 folders from:

    data/input/
      sh7_001/
        sh7_001.json
        br_001.json
        egm_notice_001.json
        moa_001.json
      sh7_002/
        ...

    Returns:
    [
        {
            "group_id": "sh7_001",
            "parent": {...},
            "attachments": [{...}, {...}, {...}]
        },
        ...
    ]
    """
    base = Path(base_path)
    groups: List[Dict[str, Any]] = []

    if not base.exists():
        raise FileNotFoundError(f"Input directory not found: {base.resolve()}")

    for group_dir in sorted(base.iterdir()):
        if not group_dir.is_dir():
            continue

        group: Dict[str, Any] = {
            "group_id": group_dir.name,
            "parent": None,
            "attachments": []
        }

        for file_path in sorted(group_dir.iterdir()):
            if file_path.suffix.lower() != ".json":
                continue

            try:
                doc = _load_json(file_path)
            except Exception as e:
                print(f"Skipping unreadable file {file_path.name}: {e}")
                continue

            doc["file_name"] = file_path.name
            doc["file_path"] = str(file_path)

            # Parent SH-7 document
            if file_path.name.startswith("sh7_") and group["parent"] is None:
                group["parent"] = doc
            else:
                group["attachments"].append(doc)

        if group["parent"] is None:
            print(f"No SH-7 parent found in folder {group_dir.name}, skipping")
            continue

        groups.append(group)

    return groups