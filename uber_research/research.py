"""
Research helpers for the Uber brief: ideas borrowed from llm_osint.

llm_osint researches a subject in rounds: a web agent searches and reads pages,
a cheap "fast" model boils every page down to the facts that matter (map-reduce),
then a model picks deep-dive topics and new agents search each one. Results are
cached on disk so a rerun costs nothing, and an empty model answer is retried.

The same ideas, applied to the news brief:

  1. read_articles()   A fast, cheap model reads each article (the whole page, in
                       chunks; Google News links are first resolved to the
                       publisher's page) and keeps only the facts about Uber, its rivals and
                       regulators: numbers, places, dates, who said what. The brief
                       model then gets dense facts instead of the first 2,000
                       characters of raw page text (menus, cookie banners, ...).
  2. plan_deep_dive()  After the first collection, a model reads the headlines and
     deep_dive()       picks follow-up Google News searches (e.g. "Uber reforma
                       plataformas digitales IMSS"). Their results join the digest,
                       so the big stories get more than one headline of coverage.
  3. cached()          Pages and fast-model answers are stored in ./cache, so
                       running the notebook again on the same news is free.
  4. call_with_retries()  A model call that fails or comes back empty is retried,
                       instead of leaving a blank brief.

Everything here is provider-agnostic: the notebook passes an `ask(system, user)`
function that returns (text, input_tokens, output_tokens).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from bs4 import BeautifulSoup

from uber_scraper import Source, _get, article_text, collect, is_gnews
from uber_scraper import resolve_gnews_url as scraper_resolve_gnews_url

log = logging.getLogger("uber_research")

Ask = Callable[[str, str], tuple[str, int, int]]  # (system, user) -> (text, input_tokens, output_tokens)

cache_options = {"enabled": True, "dir": Path(__file__).with_name("cache")}


# ---------------------------------------------------------------------------
# 3. Disk cache
# ---------------------------------------------------------------------------


def cached(func):
    """
    Cache a function's result on disk, keyed by its name and arguments (which must
    be JSON-friendly). Empty results are not cached, so a failed fetch is tried
    again next time instead of being remembered as "nothing there".
    """
    @functools.wraps(func)
    def wrap(*args):
        if not cache_options["enabled"]:
            return func(*args)
        key = hashlib.md5(json.dumps([func.__name__, *args], ensure_ascii=False).encode("utf-8")).hexdigest()
        path = Path(cache_options["dir"]) / f"{func.__name__}_{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        result = func(*args)
        if result:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
    return wrap


def ask_cached(ask: Ask, model_key: str, system: str, user: str) -> tuple[str, int, int]:
    """
    ask() with a disk cache keyed by model, system and user prompt. A cached answer
    reports 0 tokens, because it costs nothing this time.
    """
    if not cache_options["enabled"]:
        return ask(system, user)
    key = hashlib.md5(json.dumps([model_key, system, user], ensure_ascii=False).encode("utf-8")).hexdigest()
    path = Path(cache_options["dir"]) / f"answer_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["text"], 0, 0
    text, tokens_in, tokens_out = ask(system, user)
    if text.strip():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model_key, "text": text}, ensure_ascii=False), encoding="utf-8")
    return text, tokens_in, tokens_out


# ---------------------------------------------------------------------------
# 4. Retries
# ---------------------------------------------------------------------------


class EmptyAnswer(Exception):
    """The model replied, but with no text."""


def call_with_retries(call: Callable[[], tuple[str, int, int]], attempts: int = 3, wait: float = 2.0,
                      no_retry: tuple[type[BaseException], ...] = (RuntimeError,)):
    """
    Run call() -> (text, input_tokens, output_tokens) until it returns some text,
    at most `attempts` times. Errors in `no_retry` (the notebook raises RuntimeError
    for a missing key, Ollama not running, a refusal, ...) fail at once: trying
    again can't fix them. Tokens of every attempt are added up, since every
    attempt is billed.
    """
    total_in = total_out = 0
    error: BaseException = EmptyAnswer("The model returned an empty answer")
    for attempt in range(max(attempts, 1)):
        if attempt:
            time.sleep(wait * attempt)
        try:
            text, tokens_in, tokens_out = call()
        except no_retry:
            raise
        except Exception as e:  # network errors, rate limits, invalid JSON, ...
            error = e
            log.info("Attempt %d failed: %s", attempt + 1, e)
            continue
        total_in += tokens_in or 0
        total_out += tokens_out or 0
        if text and text.strip():
            return text, total_in, total_out
        error = EmptyAnswer("The model returned an empty answer")
    raise error


# ---------------------------------------------------------------------------
# 1. Reading articles with a fast model (map-reduce)
# ---------------------------------------------------------------------------

# What the fast model pulls out of every article: the brief's equivalent of
# llm_osint's EXTRACTION_FIELDS. Shown to the model as a list.
ARTICLE_FIELDS = [
    "what happened, in one line",
    "numbers: prices, fees, commissions, earnings, market share, users, investment",
    "places: cities, states, countries",
    "who: companies, executives, regulators, unions, competitors (DiDi, Rappi, Cabify, inDrive, ...)",
    "dates and deadlines: when a law, launch or ruling takes effect",
    "positions: what Uber says, and what regulators, drivers or rivals say",
]

MAP_SYSTEM = """You read news articles for the market-intelligence team of a delivery and mobility company in Mexico.
From the text you get, keep only facts about Uber, Uber Eats, their competitors, their drivers and couriers,
and the authorities that regulate them.
Rules:
- Write short English bullets, one fact each. Keep every number, name, place and date exactly as written.
- Only facts stated in the text: no background knowledge, no opinions of your own.
- Ignore menus, cookie notices, ads, "related articles" and other page furniture.
- If the text has nothing relevant (a paywall, an error page, an unrelated story), reply with only: NONE"""

MAP_USER = """Article: {title}
Publisher: {publisher} | Date: {date} | URL: {url}

Extract any of these that the text states:
{fields}

Text (part {part} of {parts}):
{text}"""

REDUCE_SYSTEM = """You merge notes taken from the parts of one news article into one list of facts.
Write short English bullets, one fact each, and drop repeats. Keep every number, name, place and date exactly.
Add nothing that is not in the notes. If no note has a relevant fact, reply with only: NONE"""

REDUCE_USER = """Article: {title}

Notes from each part:
{notes}

Merged list of facts:"""

PAGE_MAX_CHARS = 40_000   # read at most this much of a page
CHUNK_CHARS = 12_000      # one fast-model call per chunk (~3k tokens)
FACTS_MAX_CHARS = 1_500   # facts kept per article in the digest


@cached
def resolve_gnews_url(url: str) -> str:
    """
    The publisher's URL behind a Google News link (uber_scraper.resolve_gnews_url),
    kept on disk so a rerun asks Google nothing. "" if it can't be found; that's
    not cached, so the next run tries again.
    """
    return scraper_resolve_gnews_url(url)


@cached
def fetch_article_text(url: str) -> str:
    """
    The story's text on a page, without menus, banners and "related" lists
    (uber_scraper.article_text). "" if it can't be fetched; that's not cached.
    """
    try:
        soup = BeautifulSoup(_get(url).content, "html.parser")
    except Exception as e:
        log.info("Could not read %s: %s", url, e)
        return ""
    return article_text(soup)[:PAGE_MAX_CHARS]


def _chunks(text, size=CHUNK_CHARS, overlap=500):
    if len(text) <= size:
        return [text]
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


def _is_none(text):
    return not text.strip() or text.strip().strip(".").upper() == "NONE"


def read_article(item, ask: Ask, model_key: str, fields=None) -> tuple[str, int, int]:
    """
    The facts in one article: map (one fast-model call per chunk of the page),
    then reduce (merge the notes) when the page had more than one chunk.
    Returns (facts, input_tokens, output_tokens); facts is "" when nothing relevant was found.
    """
    text = fetch_article_text(item.url)
    if len(text) < 200:  # an error page or a bare paywall: nothing to read
        return "", 0, 0
    field_list = "\n".join(f"- {f}" for f in (fields or ARTICLE_FIELDS))
    parts = _chunks(text)
    notes, tokens_in, tokens_out = [], 0, 0
    for n, part in enumerate(parts, 1):
        user = MAP_USER.format(title=item.title, publisher=item.publisher or item.source,
                               date=item.published[:10] or "unknown", url=item.url,
                               fields=field_list, part=n, parts=len(parts), text=part)
        answer, i, o = ask_cached(ask, model_key, MAP_SYSTEM, user)
        tokens_in, tokens_out = tokens_in + i, tokens_out + o
        if not _is_none(answer):
            notes.append(answer.strip())
    if not notes:
        return "", tokens_in, tokens_out
    if len(notes) == 1:
        return notes[0][:FACTS_MAX_CHARS], tokens_in, tokens_out
    user = REDUCE_USER.format(title=item.title, notes="\n\n".join(f"Part {n}:\n{t}" for n, t in enumerate(notes, 1)))
    merged, i, o = ask_cached(ask, model_key, REDUCE_SYSTEM, user)
    merged = "" if _is_none(merged) else merged.strip()
    return merged[:FACTS_MAX_CHARS], tokens_in + i, tokens_out + o


def read_articles(items, ask: Ask, model_key: str, max_articles=40, fields=None, workers=6):
    """
    Read up to `max_articles` items (in the order given: sort them by relevance
    first) and put their facts in item.content. A Google News link is first
    resolved to the publisher's URL, which then replaces item.url, so the brief
    cites the real article; one that can't be resolved stays headline-only.
    An article with no relevant facts gets empty content, and the brief treats it
    as a headline.

    Returns stats: {"read", "with_facts", "tokens_in", "tokens_out",
    "gnews_resolved", "gnews_failed"}.
    """
    todo = items[:max_articles]
    stats = {"read": 0, "with_facts": 0, "tokens_in": 0, "tokens_out": 0, "gnews_resolved": 0, "gnews_failed": 0}

    def work(item):
        if is_gnews(item.url):
            real = resolve_gnews_url(item.url)
            if not real:
                return item, None
            item.url = real
        try:
            return item, read_article(item, ask, model_key, fields)
        except Exception as e:  # one bad article must not stop the others
            log.info("Could not extract facts from %s: %s", item.url, e)
            return item, ("", 0, 0)

    gnews = {id(i) for i in todo if is_gnews(i.url)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item, result in pool.map(work, todo):
            if id(item) in gnews:
                stats["gnews_resolved" if result else "gnews_failed"] += 1
            if result is None:
                continue
            facts, tokens_in, tokens_out = result
            item.content = facts
            stats["read"] += 1
            stats["with_facts"] += bool(facts)
            stats["tokens_in"] += tokens_in
            stats["tokens_out"] += tokens_out
    return stats


# ---------------------------------------------------------------------------
# 2. Deep dive: follow-up searches picked by a model
# ---------------------------------------------------------------------------

DEEP_DIVE_SYSTEM = """You plan follow-up news searches for the market-intelligence team of a delivery and
mobility company in Mexico, which tracks Uber.
You get this period's Uber headlines. Pick the stories that matter most for the Mexican delivery and mobility
market and where one more search would add facts: regulation, labour reform, pricing and commissions,
competition with DiDi and Rappi, safety, big product launches, results.
Rules:
- Each query is a Google News search of 2 to 6 words and must contain the word Uber.
- Plain words only: no quotes, no site:, no OR.
- Write it in Spanish for a Mexican story and in English for a global one, and start the line with [MX] or [GLOBAL].
- Don't repeat a headline word for word: search for the follow-up (the reaction, the details, the next step).
- Reply only with a numbered list, one query per line, like:
1. [MX] Uber reforma plataformas digitales IMSS
2. [GLOBAL] Uber robotaxi expansion"""

DEEP_DIVE_USER = """Headlines:
{headlines}

{previous}Give exactly {n} follow-up searches."""

_QUERY_RE = re.compile(r"^\s*\d+[.)]\s*(\[(MX|GLOBAL)\])?\s*(.+?)\s*$", re.IGNORECASE)


def parse_queries(text, n):
    """
    The searches in a model's numbered list. Lines that don't fit the format are
    skipped instead of failing the whole step (llm_osint stopped there instead).
    Returns [(market, query)], market "MX" or "GLOBAL".
    """
    queries, seen = [], set()
    for line in text.splitlines():
        m = _QUERY_RE.match(line)
        if not m:
            continue
        query = re.sub(r'["“”]|\bsite:\S+|\bOR\b', " ", m.group(3))
        query = " ".join(query.split())
        if not query:
            continue
        if not re.search(r"\buber\b", query, re.IGNORECASE):
            query = "Uber " + query
        if query.lower() in seen:
            continue
        seen.add(query.lower())
        queries.append(((m.group(2) or "MX").upper(), query))
    return queries[:n]


def plan_deep_dive(headlines: str, n: int, ask: Ask, model_key: str, previous=()):
    """
    Ask a model for `n` follow-up searches about the headlines.
    previous: queries already run in earlier rounds, so the model picks new ones.
    Returns ([(market, query)], input_tokens, output_tokens).
    """
    before = ("Already searched (pick other angles):\n" + "\n".join(f"- {q}" for _, q in previous) + "\n\n") if previous else ""
    text, tokens_in, tokens_out = ask_cached(ask, model_key, DEEP_DIVE_SYSTEM,
                                             DEEP_DIVE_USER.format(headlines=headlines, previous=before, n=n))
    return parse_queries(text, n), tokens_in, tokens_out


def deep_dive_sources(queries, round_no=1):
    """Google News sources for the follow-up searches: Mexico edition for [MX], US edition for [GLOBAL]."""
    sources = []
    for k, (market, query) in enumerate(queries, 1):
        lang, country = ("es-419", "MX") if market == "MX" else ("en-US", "US")
        sources.append(Source(f"deepdive_{round_no}_{k}", "gnews", query=query, lang=lang, country=country))
    return sources


def deep_dive(queries, max_age_days=14, max_per_query=10, db_path=None, round_no=1):
    """Run the follow-up searches. Returns the CollectResult (items, counts per query, errors)."""
    return collect(sources=deep_dive_sources(queries, round_no), max_age_days=max_age_days,
                   max_per_source=max_per_query, db_path=db_path)
