"""
Research helpers for the market brief (DiDi, Uber and Rappi): ideas borrowed from llm_osint.

The same research step as uber_research/research.py, adapted to three companies:

  1. read_articles()   A fast, cheap model reads each article (the whole page, in
                       chunks; Google News links are first resolved to the
                       publisher's page) and returns a claims ledger as JSON: every
                       claim about DiDi, Uber, Rappi, their rivals and regulators with
                       who makes it ({claim, said_by, said_by_type, number, event_date}),
                       what the article rests on (press release, own reporting, ...) and
                       the country where the story happens. Food delivery (DiDi Food,
                       Uber Eats, Rappi) and the technology behind it come first.
     find_original_reports()  Groups the stories into clusters and compares the texts
                       of the articles already read by overlapping 5-word sequences: a
                       text more than 60% the same as another is a copy. A story then
                       reads "4 outlets, 1 original report", not "in 4 sources".
     find_contradictions()  Within each cluster, groups claims by entity and metric
                       and flags figures or dates that differ, for the brief's
                       Outstanding questions. No model call.
     claims_ledger(), ledger_summary()  The ledger as CSV rows, and counts such as
                       how many stories rest on one company's word alone.
  2. plan_deep_dive()  After the first collection, a model reads the headlines of
     deep_dive()       all three companies and picks follow-up Google News searches,
                       spread across DiDi, Uber, Rappi and the industry-wide stories.
     identifier_queries()  Later rounds search instead on identifiers found in the
                       articles: people, bill, decree and court-case numbers, as exact
                       phrases. They find primary sources that headline searches miss.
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

from market_scraper import (COMPANIES, LABELS, PromoItem, Source, _get, _strip_accents, article_text, collect,
                            companies_in, format_claim, is_gnews, set_country)
from market_scraper import resolve_gnews_url as scraper_resolve_gnews_url

log = logging.getLogger("market_research")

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


def ask_cached(ask: Ask, model_key: str, system: str, user: str, validate=None) -> tuple[str, int, int]:
    """
    ask() with a disk cache keyed by model, system and user prompt. A cached answer
    reports 0 tokens, because it costs nothing this time.
    validate(text): raises on an answer that must not be kept (e.g. invalid JSON),
    so it is never cached and the next call asks the model again.
    """
    def checked(text, tokens_in, tokens_out):
        if validate:
            try:
                validate(text)
            except Exception as e:
                raise InvalidAnswer(str(e), tokens_in, tokens_out) from e
        return text, tokens_in, tokens_out

    if not cache_options["enabled"]:
        return checked(*ask(system, user))
    key = hashlib.md5(json.dumps([model_key, system, user], ensure_ascii=False).encode("utf-8")).hexdigest()
    path = Path(cache_options["dir"]) / f"answer_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["text"], 0, 0
    text, tokens_in, tokens_out = checked(*ask(system, user))
    if text.strip():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model_key, "text": text}, ensure_ascii=False), encoding="utf-8")
    return text, tokens_in, tokens_out


# ---------------------------------------------------------------------------
# 4. Retries
# ---------------------------------------------------------------------------


class EmptyAnswer(Exception):
    """The model replied, but with no text."""


class InvalidAnswer(Exception):
    """The model replied, but not in the format asked for. Carries the tokens it cost."""

    def __init__(self, message, tokens_in=0, tokens_out=0):
        super().__init__(message)
        self.tokens_in, self.tokens_out = tokens_in or 0, tokens_out or 0


def ask_json(ask: Ask, model_key: str, system: str, user: str, attempts: int = 2):
    """
    ask_cached() for a JSON answer: (parsed object or None, input_tokens, output_tokens).
    An answer that isn't a JSON object is not cached and is asked again, up to
    `attempts` times; after that the call gives None instead of failing the run.
    """
    tokens_in = tokens_out = 0
    for _ in range(max(attempts, 1)):
        try:
            text, i, o = ask_cached(ask, model_key, system, user, validate=parse_json_object)
        except InvalidAnswer as e:
            tokens_in, tokens_out = tokens_in + e.tokens_in, tokens_out + e.tokens_out
            log.info("Not a JSON object, asking again: %s", e)
            continue
        return parse_json_object(text), tokens_in + i, tokens_out + o
    return None, tokens_in, tokens_out


def parse_json_object(text: str) -> dict:
    """The JSON object in a model's answer, without ```json fences or text around it. Raises if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the answer")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    return data


def _rate_limited(error):
    """A quota or rate-limit refusal (HTTP 429): it clears within a minute, so it needs a longer wait."""
    text = str(error)[:300].lower()
    return getattr(error, "status_code", None) == 429 or "429" in text or "rate limit" in text or "quota" in text


def call_with_retries(call: Callable[[], tuple[str, int, int]], attempts: int = 3, wait: float = 2.0,
                      no_retry: tuple[type[BaseException], ...] = (RuntimeError,), rate_limit_wait: float = 20.0):
    """
    Run call() -> (text, input_tokens, output_tokens) until it returns some text,
    at most `attempts` times. Errors in `no_retry` (the notebook raises RuntimeError
    for a missing key, Ollama not running, a refusal, ...) fail at once: trying
    again can't fix them. Tokens of every attempt are added up, since every
    attempt is billed. After a rate-limit refusal the wait is `rate_limit_wait`
    seconds times the attempt (20 s, then 40 s): per-minute quotas need that long.
    """
    total_in = total_out = 0
    error: BaseException = EmptyAnswer("The model returned an empty answer")
    for attempt in range(max(attempts, 1)):
        if attempt:
            time.sleep((rate_limit_wait if _rate_limited(error) else wait) * attempt)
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
    "what happened, in one line, and which of DiDi, Uber and Rappi it concerns",
    "food delivery (the focus): DiDi Food, Uber Eats and Rappi orders and growth, restaurants and merchants, "
    "grocery and quick commerce (Rappi Turbo), couriers' pay and conditions, delivery fees, restaurant commissions, "
    "promotions and memberships (Rappi Prime, Uber One, DiDi Club), other delivery players (iFood, PedidosYa, DoorDash, ...)",
    "delivery technology and optimisation: dispatch and order batching, routing, delivery times, AI in ordering "
    "or support, delivery robots, drones and autonomous delivery, and their effect on cost per order or speed",
    "numbers: prices, fees, commissions, earnings, market share, users, orders, investment",
    "places: cities, states, countries",
    "who: companies, executives, regulators, unions, other players (Cabify, inDrive, DoorDash, iFood, Mercado Libre, ...)",
    "dates and deadlines: when a law, launch, promotion or ruling takes effect",
    "positions: what each company says, and what regulators, drivers, couriers or rivals say",
]

# The claims ledger. Every article becomes a list of claims, each with WHO makes it,
# so the brief can write "Uber says..." or "IMSS reports..." instead of turning a
# company projection into a fact, and so the ledger can count what rests on one company's
# word alone (newsletter: separate confirmed facts from claims).
CLAIM_KEYS = ("claim", "said_by", "said_by_type", "entity", "metric", "number", "event_date")
# Identifiers: what a follow-up search can look up exactly (newsletter: search the IMO number, not the vessel name)
IDENTIFIER_TYPES = ("person", "bill", "decree", "court_case", "filing", "other")
SAID_BY_TYPES = ("company", "government", "union", "analyst", "reporter", "other")
BASIS_KINDS = ("press_release", "company_statement", "interview", "own_reporting", "wire", "unknown")

# Words a model may use instead of the types above
_TYPE_ALIASES = {
    "business": "company", "competitor": "company", "executive": "company", "corporate": "company",
    "regulator": "government", "authority": "government", "court": "government", "legislator": "government",
    "official": "government", "public": "government", "association": "union", "drivers": "union",
    "workers": "union", "industry group": "union", "expert": "analyst", "academic": "analyst",
    "consultant": "analyst", "research": "analyst", "media": "reporter", "journalist": "reporter",
    "outlet": "reporter", "newspaper": "reporter",
}

MAP_SYSTEM = """You read news articles for the market-intelligence team of a delivery and mobility company in Mexico.
From the text you get, list the claims about DiDi (DiDi Food, DiDi Card), Uber (Uber Eats) and Rappi (Turbo,
RappiCard), their competitors, their drivers and couriers, and the authorities that regulate them, and WHO makes
each claim.
Reply with one JSON object and nothing else:
{"country": "<two-letter ISO code of the country where the story's events happen (MX, CR, CL, US, ...); empty if several or unclear>",
 "basis": "<what the article rests on: press_release | company_statement | interview | own_reporting | wire | unknown>",
 "basis_party": "<whose press release, statement or interview it is, e.g. Rappi; empty if none>",
 "identifiers": [{"type": "person | bill | decree | court_case | filing | other", "value": "..."}],
 "claims": [{"claim": "...", "said_by": "...", "said_by_type": "company | government | union | analyst | reporter | other",
             "entity": "...", "metric": "...", "number": "...", "event_date": "..."}]}
Rules:
- country: where the events happen, not where the outlet is. A Costa Rican bill is CR even in a Mexican paper.
- One claim per entry, a short English sentence. Keep every number, name, place and date exactly as written.
- said_by: who the article says makes the claim, organisation first: "Uber", "Uber (Félix Olmo)", "IMSS",
  "Secretaría de Movilidad CDMX", "bus operators". A projection or estimate keeps its author: an Uber projection
  is said_by "Uber", type company; a Rappi forecast is said_by "Rappi". Use the outlet's name with type reporter ONLY for what the article states
  without attributing it to anyone.
- said_by_type: company (DiDi, Uber, Rappi, rivals, any business or its executives), government (ministries, regulators,
  legislators, courts, public institutes such as IMSS), union (unions; driver, courier, taxi or bus operator
  groups), analyst (analysts, consultants, academics, research firms), reporter (the outlet itself, unattributed),
  other (individual passengers, drivers, witnesses).
- entity: who or what the claim is about, 1-4 words, naming the company when it is one of the three:
  "Uber drivers in Mexico", "DiDi Food", "Rappi Turbo", "bill 23.736".
- metric: what the number or date measures, 1-4 lowercase words, WITHOUT qualifiers such as average, maximum
  or up to (those stay in number): "monthly earnings", "commission", "trip demand change", "registered workers",
  "jobs at risk", "effective date". "" if the claim has neither a number nor a date.
- number: the claim's key figure with its unit and qualifier as written ("up to 12,750 pesos per month",
  "11,000 pesos on average", "40% drop in demand"); "" if none.
- event_date: when it happened or takes effect, as precise as the text allows (2026-12-11, 2026-11, 2027);
  "" if not stated. Not the article's publication date.
- identifiers: names and numbers that identify the story's primary sources, exactly as written: people named
  or quoted, with full names ("Félix Olmo"), bill or file numbers ("expediente 23.736"), decree numbers
  ("46022-MP"), court cases and rulings ("amparo Tamaulipas"), regulator resolutions, company filings.
  Not organisations on their own (DiDi, Uber, Rappi, IMSS, the government) and not places.
- Focus on food delivery: give every claim about DiDi Food, Uber Eats and Rappi, food and grocery delivery and
  quick commerce, restaurants and merchants, couriers, delivery fees and commissions, other delivery players, and
  how delivery is run and optimised (dispatch, order batching, routing, delivery times, AI, delivery robots and
  drones: what they do, where, and any figure on speed or cost per order), and list them first. Claims about
  rides, autonomous vehicles, fintech or finances: only the most important few, unless they bear on delivery
  (a courier labour reform, delivery's share of results).
- "Didi" can also be a person's name: ignore claims about people or places named Didi.
- Only what the text states: no background knowledge, no opinions of your own.
- Ignore menus, cookie notices, ads, "related articles" and other page furniture.
- If the text has nothing relevant (a paywall, an error page, an unrelated story), reply with an empty claims list."""

MAP_USER = """Article: {title}
Publisher: {publisher} | Date: {date} | URL: {url} | Companies named: {companies}

Look especially for:
{fields}

Text (part {part} of {parts}):
{text}"""

PAGE_MAX_CHARS = 40_000   # read at most this much of a page
CHUNK_CHARS = 12_000      # one fast-model call per chunk (~3k tokens)
MAX_CLAIMS = 15           # claims kept per article in the digest
MAX_IDENTIFIERS = 10      # identifiers kept per article


@cached
def resolve_gnews_url(url: str) -> str:
    """
    The publisher's URL behind a Google News link (market_scraper.resolve_gnews_url),
    kept on disk so a rerun asks Google nothing. "" if it can't be found; that's
    not cached, so the next run tries again.
    """
    return scraper_resolve_gnews_url(url)


@cached
def fetch_article_text(url: str) -> str:
    """
    The story's text on a page, without menus, banners and "related" lists
    (market_scraper.article_text). "" if it can't be fetched; that's not cached.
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


def _text(value):
    return " ".join(str(value).split()) if value not in (None, "") else ""


def _said_by_type(value):
    kind = _text(value).lower()
    if kind in SAID_BY_TYPES:
        return kind
    return next((t for word, t in _TYPE_ALIASES.items() if word in kind), "other")


def normalise_claims(raw, publisher=""):
    """
    Clean the claims a model returned: only the CLAIM_KEYS, strings, a known
    said_by_type, and an unattributed claim credited to the outlet as reporter.
    """
    claims = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict) or not _text(entry.get("claim")):
            continue
        claim = {key: _text(entry.get(key)) for key in CLAIM_KEYS}
        claim["said_by_type"] = _said_by_type(claim["said_by_type"])
        if not claim["said_by"]:
            claim["said_by"], claim["said_by_type"] = publisher, "reporter"
        claims.append(claim)
    return claims


def _basis_text(kind, party):
    kind = _text(kind).lower().replace(" ", "_")
    if kind not in BASIS_KINDS or kind == "unknown":
        return ""
    return kind.replace("_", " ") + (f" ({_text(party)})" if _text(party) else "")


def _country_code(value):
    code = _text(value).upper()
    return code if re.fullmatch(r"[A-Z]{2}", code) else ""


def _companies(item):
    return ", ".join(LABELS.get(c, c) for c in (getattr(item, "companies", None) or [])) or "unknown"


def read_article(item, ask: Ask, model_key: str, fields=None):
    """
    The claims in one article, with who makes each: one fast-model call per chunk
    of the page, each returning JSON; the chunks' claims are merged here, in Python,
    dropping repeats (no extra "reduce" call).

    Returns ({"country", "basis", "claims", "identifiers"}, input_tokens, output_tokens);
    claims is [] when nothing relevant was found. A chunk whose answer is never valid
    JSON is skipped.
    """
    text = fetch_article_text(item.url)
    if len(text) < 200:  # an error page or a bare paywall: nothing to read
        return _nothing(), 0, 0
    field_list = "\n".join(f"- {f}" for f in (fields or ARTICLE_FIELDS))
    parts = _chunks(text)
    publisher = item.publisher or item.source
    claims, seen, countries, basis = [], set(), [], ""
    identifiers, seen_ids = [], set()
    tokens_in = tokens_out = 0
    for n, part in enumerate(parts, 1):
        user = MAP_USER.format(title=item.title, publisher=publisher, companies=_companies(item),
                               date=(item.published or "")[:10] or "unknown", url=item.url,
                               fields=field_list, part=n, parts=len(parts), text=part)
        answer, i, o = ask_json(ask, model_key, MAP_SYSTEM, user)
        tokens_in, tokens_out = tokens_in + i, tokens_out + o
        if answer is None:
            continue
        if code := _country_code(answer.get("country")):
            countries.append(code)
        basis = basis or _basis_text(answer.get("basis"), answer.get("basis_party"))
        for ident in normalise_identifiers(answer.get("identifiers")):
            if (key := _id_key(ident["value"])) not in seen_ids:
                seen_ids.add(key)
                identifiers.append(ident)
        for claim in normalise_claims(answer.get("claims"), publisher):
            key = re.sub(r"\W+", " ", claim["claim"].lower()).strip()
            if key not in seen:
                seen.add(key)
                claims.append(claim)
    country = max(set(countries), key=countries.count) if countries else ""
    return ({"country": country, "basis": basis, "claims": claims[:MAX_CLAIMS], "identifiers": identifiers[:MAX_IDENTIFIERS]},
            tokens_in, tokens_out)


def _nothing():
    return {"country": "", "basis": "", "claims": [], "identifiers": []}


def _id_key(value):
    return " ".join(re.findall(r"\w+", _strip_accents(value).lower()))


def normalise_identifiers(raw):
    """Identifiers a model returned, cleaned: a known type and a value of at least 4 characters."""
    found = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict) or len(value := _text(entry.get("value"))) < 4:
            continue
        kind = _text(entry.get("type")).lower().replace(" ", "_")
        found.append({"type": kind if kind in IDENTIFIER_TYPES else "other", "value": value})
    return found


def read_articles(items, ask: Ask, model_key: str, max_articles=40, fields=None, workers=6):
    """
    Read up to `max_articles` items (in the order given: sort them by relevance
    first) and fill each one's claims ledger: item.claims (who said what),
    item.basis (press release, own reporting, ...) and, when the text says where
    the story happens, item.country (country_basis "story"). item.content gets the
    claims as text, for the CSV and for code that reads content.

    A Google News link is first resolved to the publisher's URL, which then
    replaces item.url, so the brief cites the real article and the outlet's domain
    can tell its country; one that can't be resolved stays headline-only.

    Rappi's promotions are skipped: they already carry their terms.

    Returns stats: {"read", "with_facts", "tokens_in", "tokens_out",
    "gnews_resolved", "gnews_failed", "by_company"}; by_company counts the
    articles with claims per company.
    """
    todo = [i for i in items if not isinstance(i, PromoItem)][:max_articles]
    stats = {"read": 0, "with_facts": 0, "tokens_in": 0, "tokens_out": 0, "gnews_resolved": 0, "gnews_failed": 0,
             "by_company": {c: 0 for c in COMPANIES}}

    def work(item):
        if is_gnews(item.url):
            real = resolve_gnews_url(item.url)
            if not real:
                return item, None
            item.url = real
            set_country(item)  # the publisher's domain is known now
        try:
            return item, read_article(item, ask, model_key, fields)
        except Exception as e:  # one bad article must not stop the others
            log.info("Could not extract claims from %s: %s", item.url, e)
            return item, (_nothing(), 0, 0)

    gnews = {id(i) for i in todo if is_gnews(i.url)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item, result in pool.map(work, todo):
            if id(item) in gnews:
                stats["gnews_resolved" if result else "gnews_failed"] += 1
            if result is None:
                continue
            found, tokens_in, tokens_out = result
            item.claims, item.basis, item.identifiers = found["claims"], found["basis"], found["identifiers"]
            if found["country"]:
                item.country, item.country_basis = found["country"], "story"
            item.content = "\n".join(f"- {format_claim(c, item)}" for c in item.claims)
            stats["read"] += 1
            stats["with_facts"] += bool(item.claims)
            if item.claims:
                for c in item.companies:
                    if c in stats["by_company"]:
                        stats["by_company"][c] += 1
            stats["tokens_in"] += tokens_in
            stats["tokens_out"] += tokens_out
    return stats


# ---------------------------------------------------------------------------
# 1b. Story clusters: original reports vs copies (newsletter: exact-phrase search
#     to catch reused text)
# ---------------------------------------------------------------------------
# Five outlets carrying a story are not five confirmations when four of them
# reprint the same Uber press release. So the stories are grouped into clusters,
# and within each cluster the outlets' texts are compared by their overlapping
# 5-word sequences (shingles), the way an exact-phrase search catches reused text.

COPY_THRESHOLD = 0.6      # share of the shorter text's shingles found in the other: above it, a copy
SHINGLE_WORDS = 5
MIN_SHINGLES = 25         # texts shorter than this (~30 words) are not compared
HEADLINE_LINK = 0.5       # headline word overlap (Jaccard) that puts two stories in one cluster
LINK_ID_TYPES = ("bill", "decree", "court_case", "filing")  # identifiers that tie two stories together;
# people are left out: one Uber executive is quoted in many unrelated stories

_STOPWORDS = set("""a an the of in on for to and or with by at from as is are be its it this that after over
    de la el los las del en y o con por para un una se su sus al lo que es como mas sobre tras ante""".split())
_HEADLINE_SKIP = _STOPWORDS | {"uber", "eats", "didi", "rappi", "cabify", "indrive"}


def shingles(text, n=SHINGLE_WORDS):
    """The set of n-word sequences in a text (accents, case and punctuation ignored)."""
    words = re.findall(r"\w+", _strip_accents(text or "").lower())
    return {hash(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}


def text_overlap(a, b):
    """How much of the shorter text is in the other one (0-1), from their shingle sets."""
    if len(a) < MIN_SHINGLES or len(b) < MIN_SHINGLES:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _words(text, skip=_HEADLINE_SKIP):
    return {w for w in re.findall(r"\w+", _strip_accents(text or "").lower()) if len(w) > 2 and w not in skip}


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _page_text(item):
    """The article text of an item already read (its page is in the cache), or "" if unreadable."""
    if is_gnews(item.url):  # never resolved: not read
        return ""
    text = fetch_article_text(item.url)
    return text if len(text) >= 200 else ""


def _outlet(entry):
    return _strip_accents(entry.publisher or entry.source).lower().strip()


def find_original_reports(items, workers=6):
    """
    Group the items into story clusters and count each story's original reports.

    Two items are in one cluster when their headlines share most of their words,
    when they name the same bill, decree or court case, or when their texts are
    copies. Within a cluster, the texts of the articles the fast model read are
    compared with each other: more than COPY_THRESHOLD of shared 5-word sequences
    makes them one report. Only pages already fetched (and cached) are compared, so
    this adds no requests and no model calls. Outlets that ran the same headline
    (Item.also_in_publishers) count as outlets, but their texts are not compared.

    Sets on each item: cluster ("K3"), outlets, original_reports, unread_reports,
    origin (the report its text belongs to) and, for a copy, copy_of (the URL of the
    earliest outlet with that text) and copy_similarity.
    Returns a list of clusters with more than one outlet, for research_<date>.json.
    Rappi's promotions are left out: they are terms, not reports.
    """
    items = [i for i in items if not isinstance(i, PromoItem)]
    texts = {}  # id(entry) -> shingles; only for entries whose page could be read

    # 1. texts of the articles already read (cached pages: no new requests)
    read = [i for i in items if i.claims or i.content]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item, text in zip(read, pool.map(_page_text, read)):
            if text:
                texts[id(item)] = shingles(text)

    # 2. clusters of items
    uf = _UnionFind()
    heads = {i.id: _words(i.title) for i in items}
    ids = {}
    for item in items:
        uf.find(item.id)
        for ident in item.identifiers:
            if ident.get("type") in LINK_ID_TYPES:
                ids.setdefault(_id_key(ident["value"]), []).append(item.id)
    for linked in ids.values():
        for other in linked[1:]:
            uf.union(linked[0], other)
    for n, a in enumerate(items):
        for b in items[n + 1:]:
            if _jaccard(heads[a.id], heads[b.id]) >= HEADLINE_LINK or \
                    text_overlap(texts.get(id(a), set()), texts.get(id(b), set())) > COPY_THRESHOLD:
                uf.union(a.id, b.id)
    clusters = {}
    for item in items:
        clusters.setdefault(uf.find(item.id), []).append(item)

    # 3. original reports within each cluster
    summary = []
    for k, members in enumerate(clusters.values(), 1):
        cluster = f"K{k}"
        readable = [m for m in members if id(m) in texts]
        reports = _UnionFind()
        best = {}
        for n, a in enumerate(readable):
            reports.find(id(a))
            for b in readable[n + 1:]:
                if (share := text_overlap(texts[id(a)], texts[id(b)])) > COPY_THRESHOLD:
                    reports.union(id(a), id(b))
                    for x, y in ((a, b), (b, a)):
                        best[id(x)] = max(best.get(id(x), (0, None)), (share, y), key=lambda t: t[0])
        groups = {}
        for e in readable:
            groups.setdefault(reports.find(id(e)), []).append(e)
        origin_of, first_of = {}, {}
        for g, (root, group) in enumerate(groups.items(), 1):
            first = min(group, key=lambda e: e.published or "9999")
            for e in group:
                origin_of[id(e)], first_of[id(e)] = f"{cluster}.{g}", first
        outlets = len({_outlet(m) for m in members}
                      | {_strip_accents(p).lower().strip() for m in members for p in m.also_in_publishers})
        unread = sum(1 for m in members if id(m) not in texts)  # not read by the fast model, or unreadable
        for m in members:
            m.cluster, m.outlets, m.original_reports, m.unread_reports = cluster, outlets, len(groups), unread
            m.origin = origin_of.get(id(m), "")
            first = first_of.get(id(m))
            if first is not None and first is not m:
                m.copy_of = first.url
                m.copy_similarity = round(text_overlap(texts[id(m)], texts[id(first)]), 2)
            else:
                m.copy_of, m.copy_similarity = "", 0.0
        if outlets > 1:
            summary.append({"cluster": cluster, "outlets": outlets, "original_reports": len(groups),
                            "unread": unread, "titles": [m.title for m in members][:5]})
    return summary


# ---------------------------------------------------------------------------
# 1c. Contradictions (newsletter: check your sources against each other)
# ---------------------------------------------------------------------------
# Within each story cluster, claims about the same entity and metric are compared:
# figures that differ (12,750 vs 11,000 pesos), dates that differ, or one figure
# credited to different parties (a 40% demand drop: bus operators or Uber?). They go
# to the brief's Outstanding questions instead of letting the model pick one.

_QUALIFIERS = [
    ("maximum", r"\bup to\b|\bhasta\b|\bmaximum\b|\bmax\b|\bat most\b|\bcomo maximo\b"),
    ("average", r"\baverage\b|\bpromedio\b|\bmean\b"),
    ("median", r"\bmedian\b|\bmediana\b"),
    ("minimum", r"\bat least\b|\bmore than\b|\bover\b|\bmas de\b|\bminimum\b|\bal menos\b"),
    ("approximate", r"\babout\b|\baround\b|\bapproximately\b|\bnearly\b|\balmost\b|\bcerca de\b"
                    r"|\balrededor de\b|\bcasi\b|~"),
]
_SCALES = [("mil millones", 1e9), ("billion", 1e9), ("bn", 1e9), ("millones", 1e6), ("millon", 1e6),
           ("million", 1e6), ("mdp", 1e6), ("m", 1e6), ("thousand", 1e3), ("mil", 1e3), ("k", 1e3)]
_NUMBER_RE = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:([.,])\d{3})(?:\2\d{3})*(?![.,]?\d)|\d+(?:[.,]\d+)?)\s*"
    r"(" + "|".join(re.escape(w) for w, _ in _SCALES) + r")?\b")
_METRIC_SYNONYMS = {
    "income": "earning", "ingreso": "earning", "pay": "earning", "wage": "earning", "salary": "earning",
    "salarie": "earning", "ganancia": "earning", "fee": "commission", "comision": "commission",
    "fare": "price", "tarifa": "price", "precio": "price", "trip": "ride", "viaje": "ride",
    "courier": "driver", "repartidor": "driver", "conductor": "driver", "worker": "driver",
}
_METRIC_SKIP = _STOPWORDS | {"average", "avg", "mean", "median", "maximum", "max", "minimum", "min", "up",
                             "estimated", "projected", "approximate", "approximately", "total", "promedio"}
_DIFFERENT = 0.02  # figures more than 2% apart differ


def parse_figure(text):
    """'up to 12,750 pesos per month' -> (12750.0, 'MXN', 'maximum'); None without a number."""
    plain = _strip_accents(text or "").lower()
    m = _NUMBER_RE.search(plain)
    if not m:
        return None
    raw, sep, scale = m.group(1), m.group(2), m.group(3)
    value = float(raw.replace(sep, "") if sep else raw.replace(",", "."))
    value *= dict(_SCALES).get(scale or "", 1)
    if re.search(r"%|percent|por ciento|porcentual", plain):
        unit = "%"
    elif re.search(r"\bpesos?\b|\bmxn\b|\bmdp\b|mx\$", plain):
        unit = "MXN"
    elif re.search(r"\busd\b|us\$|dollars?|dolares?", plain):
        unit = "USD"
    elif "$" in plain:
        unit = "$"       # pesos or dollars: comparable with either
    else:
        unit = "count"
    qualifier = next((name for name, rx in _QUALIFIERS if re.search(rx, plain)), "")
    return value, unit, qualifier


def _units_match(a, b):
    return a == b or ("$" in (a, b) and {a, b} <= {"$", "MXN", "USD"})


def _metric_words(text):
    words = set()
    for w in re.findall(r"\w+", _strip_accents(text or "").lower()):
        if w in _METRIC_SKIP or len(w) < 3:
            continue
        w = w[:-1] if w.endswith("s") and len(w) > 3 else w
        words.add(_METRIC_SYNONYMS.get(w, w))
    return words


def _same_quantity(a, b):
    """Two claims measure the same thing: their metrics match and their entities overlap (or one is blank)."""
    ma, mb = _metric_words(a["metric"]), _metric_words(b["metric"])
    if not ma or not mb or _jaccard(ma, mb) < 0.6:
        return False
    ea, eb = _words(a["entity"], _STOPWORDS), _words(b["entity"], _STOPWORDS)
    return not ea or not eb or bool(ea & eb)


def _dates_differ(dates):
    """Dates that can't both be right: '2026-11' and '2026-11-30' agree, '2026-07' and '2027-01' don't."""
    dates = sorted(set(dates))
    return any(not b.startswith(a) and not a.startswith(b) for n, a in enumerate(dates) for b in dates[n + 1:])


def _org(claim):
    return _strip_accents(claim.get("said_by", "").split("(")[0]).lower().strip()


def find_contradictions(items):
    """
    Within each story cluster (find_original_reports() sets them; without it every
    item is its own cluster), group the claims by entity and metric and flag:
      - figures that differ: "contradiction", or "different measure" when one is a
        maximum and the other an average, or "different period" when their dates differ
      - dates that differ for the same thing: "dates differ"
      - the same figure credited to different parties: "different attribution"
    No model call. Marks each claim in a group with claim["conflict"] = {"id": "Q1",
    "what", "kind", "note"}, which build_digest() lists under Outstanding questions.
    Returns [{"id", "what", "kind", "note", "claims": [(item, claim), ...]}].
    """
    clusters = {}
    for item in items:
        for claim in item.claims:
            claim.pop("conflict", None)  # from an earlier run on the same items
        clusters.setdefault(item.cluster or item.id, []).append(item)

    found = []
    for members in clusters.values():
        rows = [(item, c) for item in members for c in item.claims
                if c.get("metric") and (c.get("number") or c.get("event_date"))]
        uf = _UnionFind()
        for n, (ia, a) in enumerate(rows):
            uf.find(n)
            for k in range(n + 1, len(rows)):
                ib, b = rows[k]
                if ia.url != ib.url and _same_quantity(a, b):
                    uf.union(n, k)
        groups = {}
        for n, row in enumerate(rows):
            groups.setdefault(uf.find(n), []).append(row)
        for group in groups.values():
            if len({item.url for item, _ in group}) < 2:
                continue
            verdict = _judge(group)
            if verdict:
                kind, note = verdict
                first = group[0][1]
                what = first["metric"] + (f" ({first['entity']})" if first.get("entity") else "")
                found.append({"what": what, "kind": kind, "note": note, "claims": group})

    for n, conflict in enumerate(found, 1):
        conflict["id"] = f"Q{n}"
        marker = {k: conflict[k] for k in ("id", "what", "kind", "note")}
        for _, claim in conflict["claims"]:
            claim.setdefault("conflict", marker)  # a claim stays in its first group
    return found


def _judge(group):
    """(kind, note) when the claims of one quantity disagree, else None."""
    figures = [(parse_figure(c.get("number")), c) for _, c in group if c.get("number")]
    figures = [(f, c) for f, c in figures if f]
    dates = [c["event_date"] for _, c in group if c.get("event_date")]
    for n, (fa, ca) in enumerate(figures):
        for fb, cb in figures[n + 1:]:
            if not _units_match(fa[1], fb[1]):
                continue
            if abs(fa[0] - fb[0]) > _DIFFERENT * max(abs(fa[0]), abs(fb[0])):
                if fa[2] != fb[2]:
                    return "different measure", f"{fa[2] or 'plain figure'} vs {fb[2] or 'plain figure'}"
                if ca.get("event_date") and cb.get("event_date") and _dates_differ([ca["event_date"], cb["event_date"]]):
                    return "different period", f"{ca['event_date']} vs {cb['event_date']}"
                return "contradiction", f"{ca['number']} vs {cb['number']}"
    if _dates_differ(dates) and not figures:
        return "dates differ", " vs ".join(sorted(set(dates)))
    same = len(figures) >= 2 and all(_units_match(fa[1], fb[1]) for (fa, _), (fb, _) in zip(figures, figures[1:]))
    orgs = {_org(c) for f, c in figures if c.get("said_by_type") != "reporter"}
    if same and len(orgs) >= 2:
        return "different attribution", " vs ".join(sorted({c["said_by"] for _, c in figures}))
    return None


# ---------------------------------------------------------------------------
# 1d. The ledger: what rests on one company's word alone
# ---------------------------------------------------------------------------


def claim_company(claim):
    """Which of DiDi, Uber and Rappi makes a claim ("didi", ...), or "" for anyone else."""
    if claim.get("said_by_type") != "company":
        return ""
    named = companies_in(claim.get("said_by", ""))
    return named[0] if len(named) == 1 else ""


def claims_ledger(refs):
    """
    Every claim of the digest, one row each, for the CSV in briefs/: the story's id
    in the digest ([S12]), the outlet, where the story happens, and who said what.
    refs: the {"S12": Item} map that build_digest() returns.
    """
    rows = []
    for ref, item in refs.items():
        for claim in item.claims:
            rows.append({
                "ref": ref, "publisher": item.publisher or item.source, "published": item.published[:10],
                "country": item.country, "country_basis": item.country_basis, "basis": item.basis,
                "cluster": item.cluster, "original_reports": item.original_reports, "copy_of": item.copy_of,
                **{key: claim.get(key, "") for key in CLAIM_KEYS},
                "companies": ", ".join(LABELS.get(c, c) for c in item.companies),
                "said_by_company": LABELS.get(claim_company(claim), ""),
                "conflict": (claim.get("conflict") or {}).get("id", ""),
                "title": item.title, "url": item.url,
            })
    return rows


def ledger_summary(items):
    """
    Counts for research_<date>.json and the log: how many claims, by who made them,
    how many each company makes about itself, and how many stories rest on one
    company's word alone (every claim in them is that company's).
    """
    read = [i for i in items if i.claims]
    claims = [c for i in read for c in i.claims]
    by_type = {t: sum(c["said_by_type"] == t for c in claims) for t in SAID_BY_TYPES}
    own_word = {c: 0 for c in COMPANIES}
    for item in read:
        makers = {claim_company(c) for c in item.claims}
        if len(makers) == 1 and (maker := makers.pop()):
            own_word[maker] += 1
    return {
        "stories_with_claims": len(read),
        "claims": len(claims),
        "by_said_by_type": {t: n for t, n in by_type.items() if n},
        "claims_by_company": {c: sum(claim_company(x) == c for x in claims) for c in COMPANIES},
        "stories_on_company_word_only": own_word,
        "stories_from_press_releases": sum("press release" in i.basis for i in read),
        "country_from_story": sum(i.country_basis == "story" for i in items),
        "country_from_headline": sum(i.country_basis == "headline" for i in items),
        "country_from_publisher": sum(i.country_basis == "publisher" for i in items),
        "country_unverified": sum(i.country_basis == "edition" for i in items),
        "stories_with_several_outlets": len({i.cluster for i in items if i.cluster and i.outlets > 1}),
        "stories_with_one_original_report": len({i.cluster for i in items
                                                 if i.cluster and i.outlets > 1 and i.original_reports == 1}),
        "copies": sum(bool(i.copy_of) for i in items),
        "identifiers": sum(len(i.identifiers) for i in items),
    }


# ---------------------------------------------------------------------------
# 2. Deep dive: follow-up searches picked by a model
# ---------------------------------------------------------------------------

DEEP_DIVE_SYSTEM = """You plan follow-up news searches for the market-intelligence team of a delivery and
mobility company in Mexico, which tracks DiDi, Uber and Rappi.
You get this period's headlines, grouped by company, with industry-wide stories (naming more than one company)
first. The focus is food delivery: DiDi Food, Uber Eats and Rappi (including Turbo), restaurants and merchants,
grocery and quick commerce, couriers, delivery fees and commissions, competition between the three, and the
technology that runs and optimises delivery (dispatch, batching, routing, delivery times, AI, robots, drones).
Pick the stories where one more search would add facts, food delivery first: at least half the searches are
about food delivery (in Mexico when there is news there). Use the rest for the biggest other stories:
regulation and labour reform that affect couriers and drivers, pricing, safety, results.
Rules:
- Spread the searches: cover each of DiDi, Uber and Rappi when its headlines allow, and the industry-wide stories.
- Each query is a Google News search of 2 to 6 words and must name DiDi, Uber or Rappi (or more than one).
- Plain words only: no quotes, no site:, no OR.
- Write it in Spanish for a Mexican story and in English for a global one, and start the line with [MX] or [GLOBAL].
- Don't repeat a headline word for word: search for the follow-up (the reaction, the details, the next step).
- Reply only with a numbered list, one query per line, like:
1. [MX] DiDi Food Uber Eats Rappi comisiones restaurantes
2. [MX] Rappi Turbo expansion ciudades
3. [MX] DiDi Uber reforma plataformas IMSS
4. [GLOBAL] Uber Eats delivery robots"""

DEEP_DIVE_USER = """Headlines:
{headlines}

{previous}Give exactly {n} follow-up searches."""

_QUERY_RE = re.compile(r"^\s*\d+[.)]\s*(\[(MX|GLOBAL)\])?\s*(.+?)\s*$", re.IGNORECASE)


def parse_queries(text, n, companies=tuple(COMPANIES)):
    """
    The searches in a model's numbered list. Lines that don't fit the format are
    skipped instead of failing the whole step (llm_osint stopped there instead).
    A query that names none of the chosen companies is dropped: the scraper would
    throw its stories away anyway, and a guess at the company could be wrong.
    Returns [(market, query)], market "MX" or "GLOBAL".
    """
    queries, seen = [], set()
    for line in text.splitlines():
        m = _QUERY_RE.match(line)
        if not m:
            continue
        query = re.sub(r'["“”]|\bsite:\S+|\bOR\b', " ", m.group(3))
        query = " ".join(query.split())
        if not query or query.lower() in seen:
            continue
        if not set(companies_in(query)) & set(companies):
            log.info("Deep-dive query names none of %s, dropped: %s", ", ".join(companies), query)
            continue
        seen.add(query.lower())
        queries.append(((m.group(2) or "MX").upper(), query))
    return queries[:n]


def plan_deep_dive(headlines: str, n: int, ask: Ask, model_key: str, previous=(), companies=tuple(COMPANIES)):
    """
    Ask a model for `n` follow-up searches about the headlines.
    previous: queries already run in earlier rounds, so the model picks new ones.
    Returns ([(market, query)], input_tokens, output_tokens).
    """
    before = ("Already searched (pick other angles):\n" + "\n".join(f"- {q}" for _, q in previous) + "\n\n") if previous else ""
    text, tokens_in, tokens_out = ask_cached(ask, model_key, DEEP_DIVE_SYSTEM,
                                             DEEP_DIVE_USER.format(headlines=headlines, previous=before, n=n))
    return parse_queries(text, n, companies), tokens_in, tokens_out


# Google News editions in Spanish (es-419) for Latin American markets; other markets
# and GLOBAL use the US edition in English, BR the Brazilian one in Portuguese.
SPANISH_EDITIONS = {"MX", "AR", "CL", "CO", "PE", "VE", "CU"}


def edition_for(market):
    """(lang, country) of the Google News edition to search for a market: "MX", "CL", "GLOBAL", ..."""
    market = (market or "GLOBAL").upper()
    if market in SPANISH_EDITIONS:
        return "es-419", market
    if market == "BR":
        return "pt-BR", "BR"
    if market == "ES":
        return "es", "ES"
    if market in ("CR", "PA", "GT", "HN", "SV", "NI", "DO", "EC", "UY", "BO", "PY", "PR"):
        return "es-419", "MX"   # no Google News edition of its own: the Spanish Latin American one
    return "en-US", "US"


def deep_dive_sources(queries, round_no=1, require_keyword=True):
    """
    Google News sources for the follow-up searches, in the edition of each query's
    market (see edition_for). A query is (market, query) or (market, query, companies).

    require_keyword=True: shared outlets (companies=()), so the scraper tags each story
    with the companies it names and keeps it only if it names one of the chosen ones.
    require_keyword=False (identifier searches): the story is kept even when its headline
    names no company, and is tagged with the companies of the story the identifier came from.
    """
    sources = []
    for k, (market, query, *rest) in enumerate(queries, 1):
        lang, country = edition_for(market)
        companies = tuple(rest[0]) if rest and not require_keyword else ()
        sources.append(Source(f"deepdive_{round_no}_{k}", "gnews", query=query, lang=lang, country=country,
                              companies=companies, require_keyword=require_keyword))
    return sources


def deep_dive(queries, companies=tuple(COMPANIES), max_age_days=14, max_per_query=10, db_path=None, round_no=1,
              require_keyword=True):
    """Run the follow-up searches. Returns the CollectResult (items, counts per query, errors)."""
    return collect(companies, sources=deep_dive_sources(queries, round_no, require_keyword), max_age_days=max_age_days,
                   max_per_source=max_per_query, db_path=db_path, include_promos=False)


# Which identifiers are worth a search, best first: a bill or decree number finds the
# primary documents and every outlet that cites them; a person finds interviews and
# statements, so a person's name is searched together with their company's name.
ID_SEARCH_WEIGHT = {"bill": 3, "decree": 3, "court_case": 3, "filing": 2, "person": 1}


def identifier_queries(items, n, previous=()):
    """
    Follow-up searches on identifiers found in the articles (newsletter: search the
    IMO number, not the vessel name; the DOI, not the title). Each is an exact-phrase
    Google News search: '"expediente 23.736"', '"46022-MP"', '"Félix Olmo" Uber',
    in the edition of the country where the stories that name it happen, tagged
    with the companies of those stories.

    items: in order of relevance (the first ones count a little more).
    previous: queries already run, skipped.
    Returns [(market, query, companies)], at most n; deep_dive() takes them as they are.
    """
    done = {_id_key(q) for _, q in previous}
    scores, firsts, countries, companies = {}, {}, {}, {}
    for rank, item in enumerate(items):
        for ident in item.identifiers:
            weight = ID_SEARCH_WEIGHT.get(ident.get("type"))
            key = _id_key(ident.get("value", ""))
            if not weight or len(key) < 4:
                continue
            scores[key] = scores.get(key, 0) + weight * 10 + 1 / (1 + rank)
            firsts.setdefault(key, ident)
            companies.setdefault(key, set()).update(item.companies)
            if item.country_verified:
                countries.setdefault(key, []).append(item.country)
    queries = []
    for key in sorted(scores, key=scores.get, reverse=True):
        ident = firsts[key]
        named = [c for c in COMPANIES if c in companies.get(key, ())]
        query = f'"{ident["value"]}"' + (f" {LABELS[named[0]]}" if ident["type"] == "person" and named else "")
        if _id_key(query) in done:
            continue
        found = countries.get(key, [])
        market = max(set(found), key=found.count) if found else "GLOBAL"
        queries.append((market, query, tuple(named)))
        if len(queries) == n:
            break
    return queries
