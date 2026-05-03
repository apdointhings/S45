# DRHP Capital Structure Agent

## Overview
This system extracts authorised share capital history from SH-7 filings and generates a DRHP-ready table with full traceability and conflict detection.

## Features
- LLM-based extraction (Groq / Llama 3.1)
- Cross-document validation
- Confidence scoring
- Audit trail generation

## How to Run

```bash
pip install -r requirements.txt
python src/main.py