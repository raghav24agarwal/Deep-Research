# DeepResearch

Minimal deep research workflow using OpenAI + LangChain.

## Features
- Query expansion + multi-source web search
- Verified domain prioritization
- Source fetching & summarization
- Aggregated synthesis and key findings
- Structured Pydantic output (`DeepResearchResponse`)

## Quick Start
1. Install deps:
```bash
pip install -r requirements.txt
```
2. Set API key (`.env` or shell):
```bash
echo "OPENAI_API_KEY=your_key" > .env
```
3. Run (hardcoded topic for now):
```bash
python deep_research.py
```
4. Output saved to `research_output.json` (edit `TOPIC`, `DEPTH`, `MAX_SOURCES` in `deep_research.py`).

## Environment
Requires: `OPENAI_API_KEY`.

## Core File
- `deep_research.py` – orchestrates search → fetch → summarize → synthesize.

## Schema
Simplified Pydantic models in `schemas.py` (citations + findings + summary).

## Customize
Edit constants at bottom of `deep_research.py` to change topic or depth.

## License
MIT (add actual LICENSE file if needed).
