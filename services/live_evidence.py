"""Live news coverage and fact-check retrieval for NOVA.

This module deliberately returns source material and coverage context, not a
truth verdict. GDELT is a news discovery index; Google Fact Check Tools returns
published ClaimReview records when available.
"""
from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GOOGLE_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
USER_AGENT = "NOVA-Research-Project/3.0 (academic misinformation research)"


def _get_json(url: str, timeout: int = 12) -> dict:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        import json
        return json.loads(response.read().decode("utf-8", errors="replace"))


def extract_search_query(text: str, max_terms: int = 9) -> str:
    """Create a compact, readable search query without pretending to extract facts."""
    try:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        stop = set(ENGLISH_STOP_WORDS)
    except Exception:
        stop = set("the and for with that this from have were was are has had into about after before says said".split())
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text.lower())
    seen, terms = set(), []
    for token in tokens:
        if token in stop or token in seen or len(token) < 4:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return " ".join(terms)


def search_live_news(query: str, max_records: int = 12) -> dict:
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": max(1, min(int(max_records), 25)),
        "timespan": "3months",
        "sort": "DateDesc",
    }
    url = GDELT_URL + "?" + urlencode(params)
    payload = _get_json(url)
    articles = []
    seen_domains = set()
    for item in payload.get("articles", []):
        domain = (item.get("domain") or "").lower()
        if not item.get("url") or not item.get("title"):
            continue
        # Keep duplicates from the same domain if they are distinct articles,
        # but expose domain diversity in the response summary.
        seen_domains.add(domain)
        articles.append({
            "title": item.get("title", "Untitled article"),
            "url": item.get("url", ""),
            "domain": item.get("domain", "Unknown source"),
            "published_at": item.get("seendate", ""),
            "language": item.get("language", ""),
            "source_country": item.get("sourcecountry", ""),
            "image": item.get("socialimage", ""),
        })
    return {
        "provider": "GDELT Project DOC 2.0",
        "query": query,
        "articles": articles,
        "article_count": len(articles),
        "distinct_domains": len(seen_domains),
        "coverage_window": "Recent indexed coverage (approximately the last 3 months)",
        "interpretation": "These are related news-search results, not proof that the submitted claim is true or false.",
    }


def search_published_fact_checks(query: str, api_key: str | None = None) -> dict:
    key = api_key or os.getenv("GOOGLE_FACTCHECK_API_KEY", "")
    if not key:
        return {
            "provider": "Google Fact Check Tools",
            "available": False,
            "reason": "No API key configured. Add GOOGLE_FACTCHECK_API_KEY to your environment to enable published fact-check lookup.",
            "claims": [],
        }
    params = {"query": query, "key": key, "pageSize": 10}
    payload = _get_json(GOOGLE_FACTCHECK_URL + "?" + urlencode(params))
    claims = []
    for item in payload.get("claims", []):
        reviews = []
        for review in item.get("claimReview", []):
            reviews.append({
                "publisher": (review.get("publisher") or {}).get("name", "Unknown publisher"),
                "title": review.get("title", "Published fact-check"),
                "url": review.get("url", ""),
                "rating": review.get("textualRating", "Rating not supplied"),
                "review_date": review.get("reviewDate", ""),
                "language": review.get("languageCode", ""),
            })
        claims.append({
            "text": item.get("text", ""),
            "claimant": item.get("claimant", ""),
            "claim_date": item.get("claimDate", ""),
            "reviews": reviews,
        })
    return {"provider": "Google Fact Check Tools", "available": True,
            "claims": claims, "claim_count": len(claims)}


def investigate(text: str) -> dict:
    query = extract_search_query(text)
    if len(query.split()) < 2:
        raise ValueError("Please provide a longer claim so NOVA can search for related coverage.")
    result = {
        "status": "completed",
        "search_query": query,
        "news_search": None,
        "published_fact_checks": None,
        "assessment": "UNVERIFIED — evidence retrieval is not itself a truth decision.",
        "limitations": [
            "Related coverage does not establish that the claim is accurate.",
            "Absence of a matching article or fact-check is not evidence that a claim is false.",
            "The system does not currently establish source independence or inspect full article text.",
            "Check dates, original documents and primary sources before drawing conclusions.",
        ],
    }
    try:
        result["news_search"] = search_live_news(query)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        result["news_search"] = {"error": f"Live news search unavailable: {type(exc).__name__}", "articles": []}
    try:
        result["published_fact_checks"] = search_published_fact_checks(query)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        result["published_fact_checks"] = {"available": False, "error": f"Fact-check lookup unavailable: {type(exc).__name__}", "claims": []}
    return result
