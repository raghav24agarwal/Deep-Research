"""Deep Research Module using OpenAI + LangChain

Multi-step research workflow (query -> search -> fetch -> summarize -> synthesize).
This version is simplified: parameters are hardcoded instead of parsed from CLI.

Requires environment variable: OPENAI_API_KEY
"""
from __future__ import annotations
import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple, Set

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI


from ddgs import DDGS  # new package name eliminates RuntimeWarning
from langchain_community.tools import DuckDuckGoSearchRun  # langchain tool wrapper


from schemas import DeepResearchResponse, Citation

load_dotenv()

# ---------------------------------------------------------------------------
# Verified / authoritative domains (merged list from existing modules)
# ---------------------------------------------------------------------------
VERIFIED_DOMAINS = [
    'arxiv.org', 'nature.com', 'science.org', 'sciencedirect.com',
    'ieee.org', 'acm.org', 'springer.com', 'wiley.com',
    'nih.gov', 'cdc.gov', 'who.int', '.gov', '.edu', 'ac.uk',
    'nber.org', 'brookings.edu', 'rand.org',
    'iea.org', 'worldbank.org', 'imf.org', 'weforum.org',
    'reuters.com', 'bloomberg.com', 'ft.com', 'bbc.com',
    'thelancet.com', 'bmj.com', 'nejm.org', 'pnas.org', 'cell.com', 'plos.org',
    'pmc.ncbi.nlm.nih.gov'
]

# Basic headers for polite scraping
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0 Safari/537.36'
}

# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def is_verified(url: str) -> bool:
    url_l = url.lower()
    return any(dom in url_l for dom in VERIFIED_DOMAINS)


def normalize_whitespace(text: str) -> str:
    return ' '.join(text.split())


def fetch_content(url: str, session: Optional[requests.Session] = None, timeout: int = 15) -> Tuple[str, int]:
    """Fetch and extract main textual content from a URL using an optional shared session.
    Ensures response is closed to prevent ResourceWarning (unclosed sockets).
    Returns (content, word_count); on failure returns ("", 0).
    """
    local_session = None
    try:
        if session is None:
            local_session = requests.Session()
            session_to_use = local_session
        else:
            session_to_use = session
        resp = session_to_use.get(url, headers=HEADERS, timeout=timeout)
        try:
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, 'html.parser')
        finally:
            # Explicitly release connection resources early
            resp.close()
        for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe']):
            tag.decompose()
        text = soup.get_text(' ')
        text = normalize_whitespace(text)
        words = text.split()
        if len(words) > 8000:
            words = words[:8000]
        return ' '.join(words), len(words)
    except Exception:
        return "", 0
    finally:
        if local_session is not None:
            local_session.close()


def chunk_text(text: str, max_words: int = 1200) -> List[str]:
    words = text.split()
    return [' '.join(words[i:i+max_words]) for i in range(0, len(words), max_words)]

# ---------------------------------------------------------------------------
# Query Generation
# ---------------------------------------------------------------------------

def generate_search_queries(topic: str, depth: int, llm: ChatOpenAI) -> List[str]:
    prompt = f"""Generate {min(6 + depth*2, 15)} focused web search queries to research the topic: "{topic}".
Prioritize:
- Recent developments
- Quantitative data & statistics
- Authoritative institutions
- Challenges and future trends
Return queries as a bullet list (no numbering)."""
    resp = llm.invoke(prompt)
    lines = [l.strip('-• ').strip() for l in resp.content.split('\n') if l.strip()]
    # Deduplicate while preserving order
    seen: Set[str] = set()
    queries: List[str] = []
    for q in lines:
        if q and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    return queries[:15]

# ---------------------------------------------------------------------------
# Search Collection
# ---------------------------------------------------------------------------

def run_search(query: str, max_results: int = 8) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    # Try LangChain tool first
    if DuckDuckGoSearchRun is not None:
        try:
            tool = DuckDuckGoSearchRun()
            raw = tool.run(query)
            # LangChain DuckDuckGoSearchRun returns a string of results; fallback parse lines
            if isinstance(raw, str):
                for line in raw.split('\n'):
                    parts = line.split('http')
                    if len(parts) > 1:
                        url = 'http' + parts[1].split(' ')[0]
                        title = parts[0].strip(' -') or url
                        results.append({'title': title, 'url': url})
            else:
                pass
        except Exception:
            pass
    # Fallback direct DDGS library for richer structured results
    if len(results) < 3 and DDGS is not None:
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({'title': r.get('title', ''), 'url': r.get('href', ''), 'snippet': r.get('body', '')})
        except Exception:
            pass
    # Filter malformed
    cleaned = []
    for r in results:
        url = r.get('url', '')
        if url.startswith('http') and len(cleaned) < max_results:
            cleaned.append(r)
    return cleaned

# ---------------------------------------------------------------------------
# Summarization & Extraction
# ---------------------------------------------------------------------------

def summarize_source(title: str, url: str, content: str, llm: ChatOpenAI) -> Dict[str, Any]:
    excerpt = ' '.join(content.split()[:600])  # keep prompt smaller
    prompt = f"""You are extracting a concise summary from a source for a research synthesis.
Source Title: {title}
URL: {url}
Content Excerpt:
{excerpt}

Provide JSON with keys: summary (2 sentences), key_points (list of 3 concise bullet facts), reliability (1-10)."""
    resp = llm.invoke(prompt)
    text = resp.content.strip()
    # naive JSON extraction
    import re, json as pyjson
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            data = pyjson.loads(m.group(0))
            return data
        except Exception:
            pass
    return {
        'summary': text[:200],
        'key_points': [],
        'reliability': 5
    }


def synthesize_findings(topic: str, source_summaries: List[Dict[str, Any]], llm: ChatOpenAI, depth: int) -> Tuple[str, List[str]]:
    points_agg = []
    for s in source_summaries:
        for p in s.get('key_points', []):
            points_agg.append(p)
    joined = '\n'.join(f"- {p}" for p in points_agg[: 40])
    prompt = f"""Topic: {topic}
Depth Level: {depth}
Aggregated Source Points:\n{joined}\n\n1. Provide a 3 sentence integrated summary.
2. Extract 6-10 key findings as crisp evidence-backed statements.
Return JSON: {{"summary": "...", "findings": ["..."]}}"""
    resp = llm.invoke(prompt)
    import re, json as pyjson
    m = re.search(r'\{.*\}', resp.content, re.DOTALL)
    if m:
        try:
            data = pyjson.loads(m.group(0))
            return data.get('summary', ''), data.get('findings', [])
        except Exception:
            pass
    # fallback
    return resp.content[:300], points_agg[:8]

# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_deep_research(topic: str, depth: int = 3, max_sources: int = 10) -> DeepResearchResponse:
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise EnvironmentError('OPENAI_API_KEY not set.')

    llm = ChatOpenAI(model='gpt-4o-mini', temperature=0.2)

    print("\n================ DEEP RESEARCH ================" , flush=True)
    print(f"Topic: {topic}")
    print(f"Depth Level: {depth} | Max Sources Target: {max_sources}")
    print("Stage 1: Generating search queries...", flush=True)

    start = time.time()
    queries = generate_search_queries(topic, depth, llm)
    print(f"Generated {len(queries)} queries.")
    print("Stage 2: Executing searches per query...", flush=True)

    # Collect URLs across queries
    collected: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()
    for q in queries:
        if len(collected) >= max_sources * 2:
            break
        print(f"  Searching: {q}", flush=True)
        results = run_search(q, max_results=5)
        print(f"    -> {len(results)} raw results", flush=True)
        for r in results:
            u = r.get('url', '')
            if u and u not in seen_urls:
                seen_urls.add(u)
                collected.append(r)

    # Prioritize verified domains first
    verified = [c for c in collected if is_verified(c.get('url', ''))]
    non_verified = [c for c in collected if not is_verified(c.get('url', ''))]
    ordered_sources = verified + non_verified
    ordered_sources = ordered_sources[:max_sources]

    print(f"Stage 3: Source selection complete. Verified={len(verified)} / Total={len(ordered_sources)}", flush=True)
    print("Stage 4: Fetching & summarizing sources...", flush=True)

    source_summaries: List[Dict[str, Any]] = []
    citations: List[Citation] = []

    # Reuse a single session for all HTTP calls to reduce socket churn & ensure closure
    session = requests.Session()

    for idx, src in enumerate(ordered_sources, 1):
        url = src.get('url', '')
        title = src.get('title', url)
        print(f"  [{idx}/{len(ordered_sources)}] Fetching: {title[:70]}", flush=True)
        raw, wc = fetch_content(url, session=session)
        if wc == 0:
            print("    -> Skipped (no content)", flush=True)
            continue
        summary_data = summarize_source(title, url, raw, llm)
        print("    -> Summarized", flush=True)
        source_summaries.append(summary_data)
        citations.append(Citation(
            title=title[:250],
            url=url,
            author=None,
            publication_date=None,
            snippet=summary_data.get('summary', '')[:300],
            relevance_score=max(0.0, 1.0 - (idx-1) * 0.05)
        ))
        # light pacing to avoid rate spikes
        time.sleep(0.5)

    print("Stage 5: Synthesizing aggregated findings...", flush=True)
    final_summary, findings = synthesize_findings(topic, source_summaries, llm, depth)
    print(f"Stage 6: Synthesis complete. Findings={len(findings)}", flush=True)

    resp = DeepResearchResponse(
        topic=topic,
        summary=final_summary,
        key_findings=findings,
        citations=citations,
        research_depth=depth
    )
    session.close()  # ensure all connections released
    print("Stage 7: Done. Returning structured response.", flush=True)
    return resp

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # ------------------------------------------------------------------
    # Hardcoded research parameters (adjust as needed)
    # ------------------------------------------------------------------
    TOPIC = "Quantum Computing for Drug Discovery"
    DEPTH = 3          # 1-5 depth heuristic (affects queries + synthesis)
    MAX_SOURCES = 12   # upper bound of sources to attempt
    OUTPUT_JSON = "research_output.json"  # set to None to skip saving

    result = run_deep_research(TOPIC, depth=DEPTH, max_sources=MAX_SOURCES)

    print('\n' + '='*80)
    print(f'🔍 DEEP RESEARCH RESULT: {TOPIC}')
    print('='*80 + '\n')
    print('📝 Summary:\n' + result.summary + '\n')
    print(f'🔑 Key Findings ({len(result.key_findings)}):')
    for i, f in enumerate(result.key_findings, 1):
        print(f'  {i}. {f}')
    print('\n📚 Citations ({})'.format(len(result.citations)))
    for i, c in enumerate(result.citations, 1):
        flag = '✅' if is_verified(c.url or '') else '•'
        print(f'  {i}. {flag} {c.title}\n     {c.url}')

    if OUTPUT_JSON:
        with open(OUTPUT_JSON, 'w') as f:
            json.dump(result.model_dump(), f, indent=2)
        print(f'\n💾 Saved JSON to {OUTPUT_JSON}')
