# Prompts Used During Development

## Tool Used
Claude (claude.ai) — used for code assistance throughout Task 1 and Task 2 design.

## Task 1 — Agent Code

**Designing the pipeline structure**
"give me step by step detailed algorithm and solution..."

**extract.py — LLM extraction prompt**
The EXTRACTION_PROMPT inside extract.py was designed with Claude's help.
Key iterations:
- Added explicit rule: "return meeting_type as one word only: AGM/EGM/Board"
- Added explicit rule: "face value PER SINGLE SHARE only, not total capital"
- Switched from {value, flag} output format to plain values + Python normalisation

**validate.py — date comparison fix**
Claude identified that string comparison of dates in different formats
("10/06/2016" vs "2016-06-10") was generating false conflicts.
Fix: parse both to datetime objects before comparing.

**classify.py — three-stage funnel**
Full classify.py written with Claude assistance implementing:
Stage 1: regex signal scoring
Stage 2: cosine similarity nearest centroid
Stage 3: LLM fallback prompt

## Task 2 — Design Documents
Design approach and mathematical foundations developed with Claude assistance.
All diagrams and final writeup are original.