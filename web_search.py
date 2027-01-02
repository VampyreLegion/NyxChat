"""[NYX-WEB v1.8.10] Tiny stdlib-only web search for NyxChat personas.

A persona that declares ``web: true`` in presets.yaml gets a DuckDuckGo
quick-search when the user's message smells time-sensitive (news, weather,
scores, prices, "today"...). The top result snippets are prepended to the
user message as grounded context — no new packages, no API keys, and the
chat never blocks longer than WEB_TIMEOUT seconds on a network hiccup.
"""
import html
import re
import urllib.parse
import urllib.request
from typing import List

WEB_TIMEOUT = 5.0          # hard cap on the whole search
_USER_AGENT = ("Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/125.0 Safari/537.36")

# Freshness / world-knowledge cues. Deliberately broad: a persona with
# web:true only pays the (~1s) lookup when the question points outside
# the model's own knowledge.
_NEWSY = re.compile(
    r"\b(today|tonight|yesterday|tomorrow|current(ly)?|latest|recent(ly)?|"
    r"now|news|weather|forecast|temperature|rain|snow|score|game|match|"
    r"price|stock|election|elections|vote|broken|died|death|release(d)?|"
    r"update(s)?|version|this week|this month|right now|happening|"
    r"what happened|who won|who is|how far|how many|out now|playing)\b", re.I)

_TITLE_RE = re.compile(
    r'<a[^>]*href="(?P<href>https?://[^"]+)"[^>]*>(?P<title>.*?)</a>', re.S)
_SNIP_RE = re.compile(r"<p[^>]*>(?P<snip>.*?)</p>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean(s: str) -> str:
    return html.unescape(_TAG_RE.sub("", s)).strip()


def _real_url(href: str) -> str:
    """DDG wraps links as //duckduckgo.com/l/?uddg=<encoded>;
    Bing wraps them as /ck/a?...&u=a1<base64-of-real-url>."""
    try:
        parsed = urllib.parse.urlparse(href)
        q = urllib.parse.parse_qs(parsed.query)
        if "uddg" in q:
            return q["uddg"][0]
        u = q.get("u", [""])[0]
        if u.startswith("a1") and "/ck/a" in parsed.path:
            import base64
            pad = "=" * (-len(u[2:]) % 4)
            return base64.urlsafe_b64decode(u[2:] + pad).decode("utf-8", "replace")
    except Exception:
        pass
    return href


def wants_web(message: str) -> bool:
    return bool(_NEWSY.search(message or ""))


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=WEB_TIMEOUT) as resp:
        return resp.read(600_000).decode("utf-8", "replace")


def _parse_bing(body: str, max_results: int) -> List[dict]:
    results = []
    for block in re.split(r'<li class="b_algo"', body)[1:]:
        tm = _TITLE_RE.search(block)
        if not tm:
            continue
        title = _clean(tm.group("title"))
        href = _real_url(html.unescape(tm.group("href")))
        if not title or href.startswith("https://www.bing.com"):
            continue
        sm = _SNIP_RE.search(block)
        results.append({"title": title[:120], "url": href,
                        "snippet": _clean(sm.group("snip"))[:280] if sm else ""})
        if len(results) >= max_results:
            break
    return results


def _parse_ddg(body: str, max_results: int) -> List[dict]:
    results = []
    for m in re.finditer(
            r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>'
            r'(?P<title>.*?)</a>', body, re.S):
        tail = body[m.end():m.end() + 1500]
        sm = re.search(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
                       tail, re.S)
        results.append({
            "title": _clean(m.group("title"))[:120],
            "url": _real_url(html.unescape(m.group("href"))),
            "snippet": _clean(sm.group(1))[:280] if sm else "",
        })
        if len(results) >= max_results:
            break
    return results


def quick_search(query: str, max_results: int = 4) -> List[dict]:
    """Return [{'title','url','snippet'}...] — [] on any failure (never raises).

    Bing HTML first (reliable from this box); DuckDuckGo lite as a fallback
    — DDG's html endpoint answers a bot-challenge page from many datacenter
    IPs, so it must never be the primary path.
    """
    q = urllib.parse.quote_plus(query)
    for fetch, parse in (
            (f"https://www.bing.com/search?q={q}&count={max_results + 2}",
             _parse_bing),
            (f"https://html.duckduckgo.com/html/?q={q}", _parse_ddg)):
        try:
            hits = parse(_fetch(fetch), max_results)
            if hits:
                return hits
        except Exception:
            continue
    return []


def search_context(message: str) -> str:
    """Formatted context block for the LLM, or '' when search adds nothing."""
    # Strip the addressee ("Emma, what's the weather...") — a search engine
    # told "Emma weather Rochester" returns the municipal securities
    # database, the Nuance AI, and a digestive supplement. Not the skies.
    query = re.sub(r"^(?:hey|hi|hello|ok(?:ay)?|so|well|now|emma|nyx|"
                   r"nyxie|nyx-noctis)[,!?\s]+", "", message.strip(),
                   count=4, flags=re.I).strip(" ?!.,")
    hits = quick_search(query or message)
    if not hits:
        return ""
    lines = [f"[{i + 1}] {r['title']} — {r['snippet']} ({r['url']})"
             for i, r in enumerate(hits)]
    return "\n".join(lines)
