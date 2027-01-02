"""[NYX-WEB v1.8.10] Tiny stdlib-only web search for NyxChat personas.

A persona that declares ``web: true`` in presets.yaml gets a DuckDuckGo
quick-search when the user's message smells time-sensitive (news, weather,
scores, prices, "today"...). The top result snippets are prepended to the
user message as grounded context — no new packages, no API keys, and the
chat never blocks longer than WEB_TIMEOUT seconds on a network hiccup.
"""
import html
import json
import os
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


# [NYX-WEB v1.8.14] An explicit command is intent, no freshness word needed:
# "search the web: ...", "google whether ...", "look it up", "on the internet".
_EXPLICIT_RE = re.compile(
    r"\b(search|google|bing|duckduckgo|browse)\b"
    r"|\b(?:look|check|find)\s+(?:me\s+)?(?:it\s+)?up\b"
    r"|\bon\s+(?:the\s+)?(?:web|internet|line)\b"
    r"|\b(?:web|internet)\s+search\b", re.I)


_STOPWORDS = frozenset("""a an the is are was were be been being am do does did
have has had to of in on for with about that this these those there here it its
i you we they he she them him my our your their who whom whose why how when
where whether yet just really some any from and or but if then than so as at by
up down out off over under again more most very can could would will shall may
latest newest latest current recent today's
might must tell say says said say think thinks thought know knows want wants
like please hey ok now now today about all""".split())


def _keywords(query: str) -> str:
    """Content-word-only query — little words bait dictionary/SEO garbage."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", query)
    kept = [w for w in words if w.lower() not in _STOPWORDS]
    return " ".join(kept) if kept else query


def wants_web(message: str) -> bool:
    msg = message or ""
    return bool(_EXPLICIT_RE.search(msg) or _NEWSY.search(msg))


def _brave_key() -> str:
    """[NYX-WEB v1.8.15] Brave API key: env first, then the estate vault."""
    k = os.environ.get("BRAVE_API_KEY", "").strip()
    if not k:
        try:
            with open(os.path.expanduser("~/.nyx-studios/secrets/.brave_key")) as f:
                k = f.read().strip()
        except OSError:
            k = ""
    return k


def brave_search(query: str, max_results: int = 5) -> List[dict]:
    """Official Brave Search API — real index, no HTML scraping roulette.
    Returns [] silently when no key / network trouble (HTML chain falls back)."""
    key = _brave_key()
    if not key:
        return []
    try:
        url = ("https://api.search.brave.com/res/v1/web/search?q="
               + urllib.parse.quote(query[:200]) + f"&count={min(max_results, 9)}")
        req = urllib.request.Request(url, headers={
            "X-Subscription-Token": key, "Accept": "application/json",
            "User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=WEB_TIMEOUT) as resp:
            data = json.loads(resp.read(400_000).decode("utf-8", "replace"))
        return [{"title": r.get("title", ""),
                 "snippet": r.get("description", ""),
                 "url": r.get("url", "")}
                for r in (data.get("web", {}).get("results") or [])[:max_results]]
    except Exception:
        return []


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


_CITY_RE = re.compile(
    r"weather(?:'s)?\s+(?:like\s+)?(?:in|for|at)\s+([A-Za-z][A-Za-z .,'_-]{2,40}?)"
    r"(?:\s+(?:right\s+now|now|today|tonight|tomorrow|currently|this\s+week)|"
    r"\s*[,?!].*|$)", re.I)

# [NYX-WEB v1.8.13] "who won the most recent X game" arrived at Bing as the bare
# word "won" — a dictionary/synonym magnet (South Korean currency et al.). Sports
# questions now get rewritten into engine-native "X score final result" shape.
_WON_RE = re.compile(
    r"who\s+(?:won|beats?|beat)\s+(?:the\s+)?"
    r"(?:most\s+recent|latest|last|previous|big|biggest|final)?\s*"
    r"(.*?)\s+(?:game|match|series|final|super\s+bowl|world\s+series|"
    r"stanley\s+cup|nba\s+finals|nfl|game\s+last\s+night)\w*\b", re.I)


def _sports_query(message: str):
    """Return an engine-native score query for 'who won …' messages, else None."""
    m = _WON_RE.search(message)
    if not m:
        return None
    subject = re.sub(r"\b(the|a|an|their|our|yesterday|tonight|recent|most|"
                     r"latest)\b", " ",
                     m.group(1) or "", flags=re.I).strip(" ,.?!'\"")
    if not subject or len(subject) < 2:
        subject = "sports"
    # Measured live: "buffalo bills score" → ESPN game summaries; adding
    # "game/final/result" dilutes Bing into Buffalo-herd disambiguation.
    return f"{subject} score"

_WCODE = {0: "clear skies", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
          45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle",
          55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
          66: "freezing rain", 67: "heavy freezing rain", 71: "light snow",
          73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
          81: "showers", 82: "violent showers", 85: "snow showers",
          86: "heavy snow showers", 95: "a thunderstorm", 96: "a thunderstorm "
          "with hail", 99: "a severe thunderstorm with hail"}


def open_meteo_weather(city: str) -> str:
    """Current conditions + today's outlook for `city` via Open-Meteo
    (free JSON, no key). Returns '' on any miss — never raises."""
    try:
        import json as _json
        # Geocoder is fussy about formats: "Rochester NY" finds nothing,
        # "Rochester, NY" / bare "Rochester" resolve fine — try in order.
        variants = [city.strip()]
        import re as _re
        st = _re.match(r"^(.*?)[\s,]+([A-Za-z]{2})$", city.strip())
        if st:
            variants.append(f"{st.group(1)}, {st.group(2).upper()}")
            variants.append(st.group(1))
        loc = None
        for v in variants:
            if not v:
                continue
            geo = ("https://geocoding-api.open-meteo.com/v1/search?name="
                   + urllib.parse.quote_plus(v) + "&count=1&language=en")
            greq = urllib.request.Request(geo, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(greq, timeout=WEB_TIMEOUT) as r:
                g = _json.loads(r.read().decode("utf-8", "replace"))
            hits = g.get("results") or []
            if hits:
                loc = hits[0]
                break
        if loc is None:
            return ""
        name = ", ".join(x for x in (loc.get("name"), loc.get("admin1")) if x)
        fc = ("https://api.open-meteo.com/v1/forecast?latitude="
              f"{loc['latitude']}&longitude={loc['longitude']}"
              "&current=temperature_2m,apparent_temperature,weather_code,"
              "wind_speed_10m,relative_humidity_2m"
              "&daily=temperature_2m_max,temperature_2m_min,"
              "precipitation_probability_max&timezone=auto&forecast_days=1")
        freq = urllib.request.Request(fc, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(freq, timeout=WEB_TIMEOUT) as r:
            f = _json.loads(r.read().decode("utf-8", "replace"))
        c, d = f.get("current") or {}, (f.get("daily") or {})
        if not c:
            return ""
        con = _WCODE.get(int(c.get("weather_code", -1)), "unknown conditions")
        parts = [f"{name}: currently {round(c.get('temperature_2m', 0))}°C "
                 f"({round(c.get('apparent_temperature', 0))}°C feels like), {con}, "
                 f"wind {round(c.get('wind_speed_10m', 0))} km/h, "
                 f"humidity {round(c.get('relative_humidity_2m', 0))}%"]
        if d.get("temperature_2m_max"):
            parts.append(f"today's high {round(d['temperature_2m_max'][0])}°C, "
                         f"low {round(d['temperature_2m_min'][0])}°C, "
                         f"precipitation chance "
                         f"{round((d.get('precipitation_probability_max') or [0])[0])}%")
        return " — ".join(parts) + " (source: Open-Meteo)"
    except Exception:
        return ""


def search_context(message: str) -> str:
    """Formatted context block for the LLM, or '' when search adds nothing."""
    # Weather gets a real meteorological API: Bing from this box geo-locates
    # every "weather" query to whatever city its outbound IP resembles
    # (Cranston RI — proved live), so keyword search cannot answer "weather
    # in <city>" honestly.
    m = _CITY_RE.search(message or "")
    if m:
        wx = open_meteo_weather(m.group(1))
        if wx:
            return "[Open-Meteo live weather] " + wx
    # Strip the addressee ("Emma, what's the weather...") — a search engine
    # told "Emma weather Rochester" returns the municipal securities
    # database, the Nuance AI, and a digestive supplement. Not the skies.
    query = re.sub(r"^(?:hey|hi|hello|ok(?:ay)?|so|well|now|emma|nyx|"
                   r"nyxie|nyx-noctis)[,!?\s]+", "", message.strip(),
                   count=4, flags=re.I).strip(" ?!.,")
    # [NYX-WEB v1.8.14] Strip the command wrapper itself — "search the web"
    # as query terms retrieve search-engine SEO junk, not the answer.
    query = re.sub(
        r"^(?:hey\s+|ok\s+)?(?:please\s+)?(?:can|could|would|will)?\s*(?:you\s+)?"
        r"(?:please\s+)?(?:search(?:\s+the)?\s+(?:web|internet|online)|"
        r"google|look\s+up|look\s+into|check|find|browse)"
        r"(?:[\s,]|$)*(?:the\s+|for\s+the\s+)?(?:web|internet|online)?[\s,:;!?]*",
        "", query, flags=re.I).strip(" ?!.,:")
    query = re.sub(r"\s+(?:on|via|from)\s+the\s+(?:web|internet)\s*$", "",
                   query, flags=re.I)
    query = re.sub(r"\s+(?:says?|said|thinks?|thought)\s*$", "", query, flags=re.I)
    # [NYX-WEB v1.8.14] Keyword style beats prose for Bing (measured): drop the
    # question framing — "what do philosophers say about X" → "philosophers … X".
    query = re.sub(r"^(?:can|could|would|should)\s+you\s+"
                   r"(?:tell|explain|describe)(?:\s+me)?\s+(?:me\s+)?", "",
                   query, flags=re.I)
    query = re.sub(r"^(?:tell)\s+me\s+(?:about\s+)?", "", query, flags=re.I)
    query = re.sub(r"^(?:what(?:'s| is| are| was| were| do| does| did)?|"
                   r"who(?:'s| is| was| are| do| did)?|why|how|when|where|which)"
                   r"\s+(?:the\s+|are\s+the\s+|is\s+the\s+)?"
                   r"(?=(?:new|latest|recent|current|philosoph|research|study|scientist|finding|view|opinion)\b)",
                   "", query, flags=re.I)
    # [NYX-WEB v1.8.15] Primary provider: Brave Search API (real index, takes
    # natural phrasing). The Bing/DDG HTML roulette is fallback-only now.
    hits = brave_search(query)
    if not hits:
        # [NYX-WEB v1.8.13] "who won …" → engine-native score query (see
        # _sports_query). Runs BEFORE keyword reduction — needs natural shape.
        query = _sports_query(query) or query
        # [NYX-WEB v1.8.14] HTML endpoints answer function-word prose with
        # dictionary pages; reduce to content keywords for them.
        query = _keywords(query)
        hits = quick_search(query or message)
    if not hits:
        return ""
    lines = [f"[{i + 1}] {r['title']} — {r['snippet']} ({r['url']})"
             for i, r in enumerate(hits)]
    return "\n".join(lines)
