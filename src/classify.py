"""
classify.py — Document Classification System
Implements the 3-stage funnel from the design document:

    Stage 1: Deterministic Signal Extraction   → ~40% of documents
    Stage 2: Embedding + Nearest Centroid      → ~45% of documents
    Stage 3: LLM API Call (fallback only)      → ~15% of documents

Goal: minimize LLM API calls while maximizing classification accuracy.
"""

import re
import math
import json
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

# All valid document class labels
ALL_DOCUMENT_CLASSES = [
    "SH-7",
    "PAS-3",
    "PAS-5",
    "board_resolution",
    "egm_resolution",
    "agm_resolution",
    "egm_notice",
    "agm_notice",
    "mgt-14",
    "moa",
    "list_of_allottees",
    "unknown"
]

# Stage 1 threshold — if score >= this, classify immediately
STAGE_1_CONFIDENCE_THRESHOLD = 0.85

# Stage 2 threshold — if cosine similarity >= this, accept classification
STAGE_2_CONFIDENCE_THRESHOLD = 0.82

# Linking score thresholds for parent-child graph
LINKING_SCORE_AUTO_ACCEPT   = 0.65   # add edge automatically
LINKING_SCORE_HUMAN_REVIEW  = 0.45   # flag for human review
# below 0.45 → no link

# Lambda for date proximity decay: exp(−λ · |days|)
DATE_PROXIMITY_LAMBDA = 0.1

# Weights for linking score components (must sum to 1.0)
LINKING_WEIGHTS = {
    "cin_match":          0.35,
    "date_proximity":     0.20,
    "entity_overlap":     0.20,
    "semantic_similarity":0.15,
    "structural_signal":  0.10,
}

# Domain knowledge: P(child_type | parent_type)
# Learned from domain — how likely is type_B to be a child of type_A
STRUCTURAL_SIGNAL_PRIORS = {
    "SH-7": {
        "board_resolution": 0.95,
        "egm_notice":       0.90,
        "egm_resolution":   0.90,
        "agm_notice":       0.85,
        "agm_resolution":   0.85,
        "moa":              0.70,
        "mgt-14":           0.60,
    },
    "PAS-3": {
        "list_of_allottees": 0.98,
        "board_resolution":  0.92,
        "PAS-5":             0.85,
        "egm_notice":        0.70,
    },
    "PAS-5": {
        "board_resolution":  0.88,
        "list_of_allottees": 0.80,
    },
}

# Authority hierarchy — lowest number = highest authority = parent
# Used in Step 3 to determine which document in a cluster is the parent
PARENT_TYPE_PRIORITY = {
    "SH-7":             1,   # Level 1 — Government filings
    "PAS-3":            1,
    "PAS-5":            1,
    "mgt-14":           2,   # Level 2 — Semi-official
    "egm_resolution":   3,   # Level 3 — Internal resolutions
    "agm_resolution":   3,
    "board_resolution": 4,   # Level 4 — Internal decisions
    "egm_notice":       5,   # Level 5 — Notices and supporting docs
    "agm_notice":       5,
    "moa":              5,
    "list_of_allottees":6,   # Level 6 — Pure attachments, always child
    "unknown":          7,   # Level 7 — Unknown, lowest priority
}


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 1 — DETERMINISTIC SIGNAL RULES
# ──────────────────────────────────────────────────────────────────────────────

# Each class has regex patterns and required field keywords.
# score(D, C) = 0.6 * (matched_patterns / total_patterns)
#             + 0.4 * (matched_required_fields / total_required_fields)
#
# If score >= STAGE_1_CONFIDENCE_THRESHOLD → classify immediately

SIGNAL_RULES = {
    "SH-7": {
        "regex_patterns": [
            r"Form\s+No\.\s+SH-7",
            r"Notice\s+to\s+Registrar\s+of\s+any\s+alteration\s+of\s+share\s+capital",
            r"section\s+64\(1\)",
            r"alteration\s+of\s+share\s+capital",
            r"increase\s+in\s+share\s+capital",
        ],
        "required_fields": [
            "CIN",
            "authorised capital",
            "resolution date",
        ],
        "confidence_if_match": 0.97,
    },
    "PAS-3": {
        "regex_patterns": [
            r"Form\s+No\.\s+PAS-3",
            r"Return\s+of\s+Allotment",
            r"section\s+39\(4\)",
            r"date\s+of\s+allotment",
            r"number\s+of\s+allotments",
        ],
        "required_fields": [
            "CIN",
            "number of allotments",
            "date of allotment",
        ],
        "confidence_if_match": 0.97,
    },
    "PAS-5": {
        "regex_patterns": [
            r"Form\s+No\.\s+PAS-5",
            r"Record\s+of\s+Private\s+Placement",
            r"section\s+42",
            r"private\s+placement\s+offer",
        ],
        "required_fields": [
            "CIN",
            "private placement",
        ],
        "confidence_if_match": 0.96,
    },
    "board_resolution": {
        "regex_patterns": [
            r"CERTIFIED\s+TRUE\s+COPY",
            r"RESOLVED\s+THAT",
            r"BOARD\s+OF\s+DIRECTORS",
            r"meeting\s+of\s+the\s+board",
        ],
        # board resolutions must NOT contain general meeting keywords
        "negative_patterns": [
            r"GENERAL\s+MEETING",
            r"EXTRAORDINARY\s+GENERAL",
            r"ANNUAL\s+GENERAL",
        ],
        "required_fields": [
            "director",
            "DIN",
        ],
        "confidence_if_match": 0.88,
    },
    "egm_resolution": {
        "regex_patterns": [
            r"EXTRAORDINARY\s+GENERAL\s+MEETING",
            r"CERTIFIED\s+TRUE\s+COPY",
            r"RESOLVED\s+THAT",
            r"special\s+business",
        ],
        "required_fields": [
            "EGM",
            "resolution",
        ],
        "confidence_if_match": 0.90,
    },
    "agm_resolution": {
        "regex_patterns": [
            r"ANNUAL\s+GENERAL\s+MEETING",
            r"CERTIFIED\s+TRUE\s+COPY",
            r"RESOLVED\s+THAT",
        ],
        "required_fields": [
            "AGM",
            "resolution",
        ],
        "confidence_if_match": 0.90,
    },
    "egm_notice": {
        "regex_patterns": [
            r"NOTICE\s+IS\s+HEREBY\s+GIVEN",
            r"EXTRA\s+ORDINARY\s+GENERAL\s+MEETING",
            r"extraordinary\s+general\s+meeting",
        ],
        "required_fields": [
            "notice",
            "EGM",
        ],
        "confidence_if_match": 0.88,
    },
    "agm_notice": {
        "regex_patterns": [
            r"NOTICE\s+IS\s+HEREBY\s+GIVEN",
            r"ANNUAL\s+GENERAL\s+MEETING",
            r"annual\s+general\s+meeting",
        ],
        "required_fields": [
            "notice",
            "AGM",
        ],
        "confidence_if_match": 0.88,
    },
    "mgt-14": {
        "regex_patterns": [
            r"Form\s+No\.\s+MGT-14",
            r"MGT-14",
            r"filing\s+of\s+resolutions",
            r"section\s+117",
        ],
        "required_fields": [
            "MGT",
            "resolution filed",
        ],
        "confidence_if_match": 0.92,
    },
    "moa": {
        "regex_patterns": [
            r"MEMORANDUM\s+OF\s+ASSOCIATION",
            r"Companies\s+Act.*Memorandum",
            r"Clause\s+V.*Authorised\s+Share\s+Capital",
            r"objects\s+of\s+the\s+company",
        ],
        "required_fields": [
            "memorandum",
            "authorised capital",
        ],
        "confidence_if_match": 0.93,
    },
    "list_of_allottees": {
        "regex_patterns": [
            r"List\s+of\s+Allottees",
            r"name\s+of\s+allottee",
            r"folio\s+no",
            r"distinctive\s+numbers",
        ],
        "required_fields": [
            "allottee",
            "shares allotted",
        ],
        "confidence_if_match": 0.95,
    },
}


def _extract_raw_text(doc: dict) -> str:
    """
    Pull all text content from a document dict for pattern matching.
    Checks multiple possible locations where text might live.
    """
    parts = []

    # Direct raw_text field
    if doc.get("raw_text"):
        parts.append(doc["raw_text"])

    # Structured fields — concatenate all string values
    sf = doc.get("structured_fields") or {}
    for value in sf.values():
        if isinstance(value, str):
            parts.append(value)

    # Top-level string fields that might contain content
    for key in ["resolution_text", "content", "document_text", "notes", "raw_notes"]:
        if doc.get(key):
            parts.append(str(doc[key]))

    # document_type and document_subtype are useful signals too
    if doc.get("document_type"):
        parts.append(doc["document_type"])
    if doc.get("document_subtype"):
        parts.append(doc["document_subtype"])

    return " ".join(parts)


def _compute_stage1_score(text: str, filename: str, class_label: str) -> float:
    """
    Compute Stage 1 classification score for one document against one class.

    score(D, C) = 0.6 * (matched_patterns / total_patterns)
                + 0.4 * (matched_required_fields / total_required_fields)

    Returns float in [0.0, 1.0]
    """
    rules = SIGNAL_RULES.get(class_label)
    if not rules:
        return 0.0

    combined_text = (text + " " + filename).lower()

    # Check negative patterns first — if any match, this class is ruled out
    for neg_pattern in rules.get("negative_patterns", []):
        if re.search(neg_pattern, combined_text, re.IGNORECASE):
            return 0.0

    # Count matched regex patterns
    regex_patterns   = rules.get("regex_patterns", [])
    total_patterns   = len(regex_patterns)
    matched_patterns = sum(
        1 for pattern in regex_patterns
        if re.search(pattern, combined_text, re.IGNORECASE)
    )

    # Count matched required fields
    required_fields        = rules.get("required_fields", [])
    total_required_fields  = len(required_fields)
    matched_required_fields = sum(
        1 for field in required_fields
        if field.lower() in combined_text
    )

    # Avoid division by zero
    pattern_score = (matched_patterns / total_patterns) if total_patterns > 0 else 0.0
    field_score   = (matched_required_fields / total_required_fields) if total_required_fields > 0 else 0.0

    return (0.6 * pattern_score) + (0.4 * field_score)


def stage1_classify(doc: dict) -> Optional[dict]:
    """
    Stage 1: Deterministic Signal Extraction.

    Tries every class in SIGNAL_RULES.
    If best score >= STAGE_1_CONFIDENCE_THRESHOLD → classify immediately.

    Returns classification result dict, or None if no confident match.
    """
    text     = _extract_raw_text(doc)
    filename = (doc.get("file_name") or "").lower()

    best_class      = None
    best_score      = 0.0
    all_scores      = {}

    for class_label in SIGNAL_RULES:
        score = _compute_stage1_score(text, filename, class_label)
        all_scores[class_label] = round(score, 3)
        if score > best_score:
            best_score = score
            best_class = class_label

    if best_score >= STAGE_1_CONFIDENCE_THRESHOLD:
        confidence = SIGNAL_RULES[best_class]["confidence_if_match"]
        return {
            "doc_type_normalized": best_class,
            "classification_stage": "stage_1_deterministic",
            "confidence": confidence,
            "stage1_score": round(best_score, 3),
            "all_scores": all_scores,
        }

    # No confident match at Stage 1
    return None


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 2 — EMBEDDING + NEAREST CENTROID CLASSIFIER
# ──────────────────────────────────────────────────────────────────────────────

def _cosine_similarity(vector_a: list, vector_b: list) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_sim = (v1 · v2) / (‖v1‖ · ‖v2‖)

    Returns float in [-1.0, 1.0]
    Returns 0.0 if either vector is zero.
    """
    dot_product   = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a   = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b   = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def _compute_centroid(embedding_vectors: list) -> list:
    """
    Compute the centroid (mean) of a list of embedding vectors.

    μ_c = (1/K) * Σ embed(D_i)   for all K labeled examples of class c

    Returns the average vector.
    """
    if not embedding_vectors:
        return []

    vector_length = len(embedding_vectors[0])
    centroid      = [0.0] * vector_length

    for vector in embedding_vectors:
        for i, value in enumerate(vector):
            centroid[i] += value

    return [value / len(embedding_vectors) for value in centroid]


def stage2_classify(doc: dict, class_centroids: dict) -> Optional[dict]:
    """
    Stage 2: Embedding + Nearest Centroid Classifier.

    For a new document D:
      class(D) = argmax_c  cosine_sim(embed(D), centroid_c)
      confidence = cosine_sim(embed(D), centroid_of_best_class)

    If confidence >= STAGE_2_CONFIDENCE_THRESHOLD → accept classification.
    Otherwise → escalate to Stage 3.

    Parameters:
        doc             : the document dict (must have "embedding" key)
        class_centroids : dict mapping class_label → centroid_vector
                          Pre-computed from labeled examples.

    Returns classification result dict, or None if not confident enough.
    """
    document_embedding = doc.get("embedding")

    if not document_embedding:
        # No embedding available — cannot use Stage 2
        return None

    if not class_centroids:
        # No centroids available — cannot use Stage 2
        return None

    best_class      = None
    best_similarity = -1.0
    all_similarities = {}

    for class_label, centroid_vector in class_centroids.items():
        similarity = _cosine_similarity(document_embedding, centroid_vector)
        all_similarities[class_label] = round(similarity, 4)
        if similarity > best_similarity:
            best_similarity = similarity
            best_class      = class_label

    if best_similarity >= STAGE_2_CONFIDENCE_THRESHOLD:
        return {
            "doc_type_normalized":  best_class,
            "classification_stage": "stage_2_embedding",
            "confidence":           round(best_similarity, 4),
            "all_similarities":     all_similarities,
        }

    # Not confident enough — escalate to Stage 3
    return None


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 3 — LLM FALLBACK (only for ambiguous documents)
# ──────────────────────────────────────────────────────────────────────────────

def stage3_classify_prompt(doc: dict) -> str:
    """
    Build the classification prompt for the LLM.

    This prompt is only called for documents that failed Stage 1 and Stage 2.
    Minimizes LLM API calls — only ~15% of documents should reach here.

    Returns the prompt string to send to the LLM.
    """
    text    = _extract_raw_text(doc)
    excerpt = text[:1500].strip()   # first 1500 characters is enough context

    prompt = f"""You are classifying Indian MCA corporate filing documents.

Classify this document into exactly one of:
[SH-7, PAS-3, PAS-5, board_resolution, egm_resolution, agm_resolution,
 egm_notice, agm_notice, mgt-14, moa, list_of_allottees, unknown]

Rules:
- Return ONLY valid JSON. No explanation. No markdown.
- If genuinely ambiguous, return "unknown" with confidence 0.0
- DO NOT guess. If unsure, return unknown.

Document excerpt:
{excerpt}

Return JSON: {{"class": "<label>", "confidence": <float 0.0-1.0>, "reasoning": "<one line>"}}"""

    return prompt


def stage3_parse_llm_response(llm_response_text: str) -> dict:
    """
    Parse the JSON response from the LLM classification call.
    Handles malformed responses gracefully.
    """
    try:
        cleaned = llm_response_text.strip()
        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        result = json.loads(cleaned)

        class_label = result.get("class", "unknown")
        confidence  = float(result.get("confidence", 0.0))
        reasoning   = result.get("reasoning", "")

        # Validate the class label is one we recognise
        if class_label not in ALL_DOCUMENT_CLASSES:
            class_label = "unknown"
            confidence  = 0.0

        return {
            "doc_type_normalized":  class_label,
            "classification_stage": "stage_3_llm",
            "confidence":           confidence,
            "reasoning":            reasoning,
        }

    except (json.JSONDecodeError, ValueError, KeyError):
        return {
            "doc_type_normalized":  "unknown",
            "classification_stage": "stage_3_llm",
            "confidence":           0.0,
            "reasoning":            "LLM response could not be parsed",
        }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN CLASSIFICATION ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def classify_one(doc: dict, class_centroids: dict = None,
                 llm_caller=None) -> dict:
    """
    Classify a single document through the 3-stage funnel.

    Stage 1 → Stage 2 → Stage 3 (LLM), stopping as soon as confident.

    Parameters:
        doc             : document dict
        class_centroids : pre-computed centroid vectors per class (for Stage 2)
        llm_caller      : callable(prompt_string) → response_string
                          If None, Stage 3 is skipped (marked as needs_llm=True)

    Returns the doc dict with classification fields added.
    """

    # ── Stage 1: Deterministic ──────────────────────────────────────────────
    result = stage1_classify(doc)

    if result:
        doc.update(result)
        doc["needs_llm"] = False
        return doc

    # ── Stage 2: Embedding nearest centroid ─────────────────────────────────
    if class_centroids:
        result = stage2_classify(doc, class_centroids)

        if result:
            doc.update(result)
            doc["needs_llm"] = False
            return doc

    # ── Stage 3: LLM fallback ───────────────────────────────────────────────
    if llm_caller:
        prompt          = stage3_classify_prompt(doc)
        llm_response    = llm_caller(prompt)
        result          = stage3_parse_llm_response(llm_response)
        doc.update(result)
        doc["needs_llm"] = True   # flag: this doc consumed an LLM call
        return doc

    # No LLM available — mark for deferred LLM classification
    doc["doc_type_normalized"]  = "unknown"
    doc["classification_stage"] = "deferred_llm_required"
    doc["confidence"]           = 0.0
    doc["needs_llm"]            = True
    return doc


def classify_documents(groups: list, class_centroids: dict = None,
                       llm_caller=None) -> list:
    """
    Classify all documents in all groups through the 3-stage funnel.

    Expected input structure:
    [
        {
            "group_id":   "sh7_001",
            "parent":     { ...SH-7 JSON... },
            "attachments": [ {...}, {...} ]
        },
        ...
    ]

    Parameters:
        groups          : list of group dicts from ingest.py
        class_centroids : pre-computed centroids for Stage 2 (optional)
        llm_caller      : callable for Stage 3 (optional)

    Returns the same groups list with classification fields added to every doc.
    """
    stage_counts = {"stage_1_deterministic": 0,
                    "stage_2_embedding":     0,
                    "stage_3_llm":           0,
                    "deferred_llm_required": 0}

    for group in groups:

        # Classify parent SH-7
        if group.get("parent"):
            group["parent"] = classify_one(
                group["parent"],
                class_centroids=class_centroids,
                llm_caller=llm_caller
            )
            stage = group["parent"].get("classification_stage", "unknown")
            if stage in stage_counts:
                stage_counts[stage] += 1

        # Classify each attachment
        classified_attachments = []
        for attachment in group.get("attachments", []):
            classified = classify_one(
                attachment,
                class_centroids=class_centroids,
                llm_caller=llm_caller
            )
            classified_attachments.append(classified)

            stage = classified.get("classification_stage", "unknown")
            if stage in stage_counts:
                stage_counts[stage] += 1

        group["attachments"] = classified_attachments

    # Print summary
    total = sum(stage_counts.values())
    print(f"\n=== Classification Summary ({total} documents) ===")
    print(f"  Stage 1 (deterministic): {stage_counts['stage_1_deterministic']}")
    print(f"  Stage 2 (embedding):     {stage_counts['stage_2_embedding']}")
    print(f"  Stage 3 (LLM):           {stage_counts['stage_3_llm']}")
    print(f"  Deferred (needs LLM):    {stage_counts['deferred_llm_required']}")

    return groups


# ─────────────────────────────────────────────────────────────────────────────
# PARENT-CHILD LINKING — GRAPH THEORY APPROACH (Step 3 of design doc)
# ─────────────────────────────────────────────────────────────────────────────

def _cin_match(doc_a: dict, doc_b: dict) -> float:
    """
    CIN_match(A, B) = 1.0 if CIN_A == CIN_B, else 0.0
    CIN is the strongest single signal — same company means likely related.
    """
    cin_a = doc_a.get("cin") or doc_a.get("CIN") or ""
    cin_b = doc_b.get("cin") or doc_b.get("CIN") or ""

    if not cin_a or not cin_b:
        return 0.5   # unknown — give neutral score, not 0

    return 1.0 if cin_a.strip() == cin_b.strip() else 0.0


def _date_proximity(doc_a: dict, doc_b: dict) -> float:
    """
    date_proximity(A, B) = exp(−λ · |date_A − date_B|)

    where λ = DATE_PROXIMITY_LAMBDA = 0.1 (days⁻¹)

    |Δdays| = 0  → score = 1.0
    |Δdays| = 7  → score ≈ 0.50
    |Δdays| = 30 → score ≈ 0.05
    """
    from datetime import datetime

    def parse_date(doc):
        for key in ["resolution_date", "document_date", "filing_date", "date"]:
            date_str = doc.get(key)
            if not date_str:
                continue
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
                try:
                    return datetime.strptime(str(date_str), fmt)
                except ValueError:
                    continue
        return None

    date_a = parse_date(doc_a)
    date_b = parse_date(doc_b)

    if not date_a or not date_b:
        return 0.5   # unknown — neutral score

    delta_days = abs((date_a - date_b).days)
    return math.exp(-DATE_PROXIMITY_LAMBDA * delta_days)


def _entity_overlap(doc_a: dict, doc_b: dict) -> float:
    """
    entity_overlap = |entities(A) ∩ entities(B)| / |entities(A) ∪ entities(B)|

    Entities extracted: DIN numbers, CIN, signatory names, resolution numbers.
    This is the Jaccard similarity on the entity sets of the two documents.
    """
    def extract_entities(doc):
        entities = set()

        # DIN numbers — 8-digit numbers
        text = str(doc)
        din_matches = re.findall(r'\b\d{8}\b', text)
        entities.update(din_matches)

        # CIN number
        cin = doc.get("cin") or doc.get("CIN") or ""
        if cin:
            entities.add(cin.strip())

        # Signatory names
        name = doc.get("signatory_name") or ""
        if name:
            entities.add(name.strip().upper())

        # Resolution numbers
        res_nums = re.findall(r'resolution\s+no[.\s]+(\d+)', text, re.IGNORECASE)
        entities.update(res_nums)

        return entities

    entities_a = extract_entities(doc_a)
    entities_b = extract_entities(doc_b)

    intersection = entities_a & entities_b
    union        = entities_a | entities_b

    if not union:
        return 0.0

    return len(intersection) / len(union)


def _structural_signal(doc_a: dict, doc_b: dict) -> float:
    """
    structural_signal(A, B) = P(type_B | type_A)

    Uses domain knowledge priors from STRUCTURAL_SIGNAL_PRIORS.
    If the type pair is not in the table, returns 0.1 (low but non-zero).
    """
    type_a = doc_a.get("doc_type_normalized", "").lower()
    type_b = doc_b.get("doc_type_normalized", "").lower()

    if not type_a or not type_b:
        return 0.1

    parent_priors = STRUCTURAL_SIGNAL_PRIORS.get(type_a, {})
    return parent_priors.get(type_b, 0.1)


def compute_linking_score(doc_a: dict, doc_b: dict) -> float:
    """
    Compute the linking score between two documents.

    linking_score(A, B) =
        w1 · CIN_match(A, B)
      + w2 · date_proximity(A, B)
      + w3 · entity_overlap(A, B)
      + w4 · semantic_similarity(A, B)   ← uses embeddings if available
      + w5 · structural_signal(A, B)

    Weights: w1=0.35, w2=0.20, w3=0.20, w4=0.15, w5=0.10
    """
    cin_score       = _cin_match(doc_a, doc_b)
    date_score      = _date_proximity(doc_a, doc_b)
    entity_score    = _entity_overlap(doc_a, doc_b)
    structural_score = _structural_signal(doc_a, doc_b)

    # Semantic similarity via embeddings (if both documents have embeddings)
    emb_a = doc_a.get("embedding")
    emb_b = doc_b.get("embedding")
    if emb_a and emb_b:
        semantic_score = _cosine_similarity(emb_a, emb_b)
    else:
        semantic_score = 0.0   # no embeddings available

    linking_score = (
        LINKING_WEIGHTS["cin_match"]           * cin_score
      + LINKING_WEIGHTS["date_proximity"]      * date_score
      + LINKING_WEIGHTS["entity_overlap"]      * entity_score
      + LINKING_WEIGHTS["semantic_similarity"] * semantic_score
      + LINKING_WEIGHTS["structural_signal"]   * structural_score
    )

    return round(linking_score, 4)


def determine_parent(cluster: list) -> tuple:
    """
    Given a cluster of related documents, determine which is the parent.

    parent = document with the lowest PARENT_TYPE_PRIORITY number
    children = all other documents in the cluster

    Returns (parent_doc, list_of_child_docs)
    """
    def priority_of(doc):
        doc_type = doc.get("doc_type_normalized", "unknown")
        return PARENT_TYPE_PRIORITY.get(doc_type, 7)

    parent   = min(cluster, key=priority_of)
    children = [doc for doc in cluster if doc is not parent]

    return parent, children


def link_documents(all_docs: list) -> list:
    """
    Build parent-child links across a flat list of documents.

    For every pair of documents, compute linking_score.
    Apply the three decision rules:
      score > 0.65       → add parent-child edge automatically
      score in [0.45, 0.65] → flag for human review
      score < 0.45       → no link

    Returns list of link records:
    [
        {
            "parent_id":   "sh7_001",
            "child_id":    "br_001",
            "score":       0.78,
            "decision":    "auto_linked",
        },
        ...
    ]
    """
    links = []
    n     = len(all_docs)

    for i in range(n):
        for j in range(i + 1, n):
            doc_a = all_docs[i]
            doc_b = all_docs[j]
            score = compute_linking_score(doc_a, doc_b)

            id_a  = doc_a.get("document_id") or doc_a.get("doc_id") or f"doc_{i}"
            id_b  = doc_b.get("document_id") or doc_b.get("doc_id") or f"doc_{j}"

            if score > LINKING_SCORE_AUTO_ACCEPT:
                # Determine which is parent using type priority
                parent, children = determine_parent([doc_a, doc_b])
                parent_id = parent.get("document_id") or parent.get("doc_id")
                child_id  = children[0].get("document_id") or children[0].get("doc_id")

                links.append({
                    "parent_id": parent_id,
                    "child_id":  child_id,
                    "score":     score,
                    "decision":  "auto_linked",
                })

            elif score >= LINKING_SCORE_HUMAN_REVIEW:
                links.append({
                    "parent_id": id_a,
                    "child_id":  id_b,
                    "score":     score,
                    "decision":  "human_review_required",
                })

            # below 0.45 → no link, do not add to list

    return links