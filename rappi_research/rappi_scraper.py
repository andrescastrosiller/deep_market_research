"""
Rappi market-intelligence collector for DiDi Mexico: the news about Rappi, a leading delivery super-app in
Mexico, plus Rappi's own promotion terms and conditions (promos.rappi.com).
Built from the Uber collector (uber_research/uber_scraper.py), with Rappi's own keywords,
topics and sources from the first version (mx-delivery-briefs/rappi/rappi_scraper.py).

What it does:
  * Sources live in one registry (SOURCES). Adding a source is one line, not new code.
  * RSS comes first (stable and structured). HTML scraping is only for sites
    without a feed.
  * Google News RSS localised to Mexico (es-419 / MX), plus `site:` queries
    for the main Mexican business outlets.
  * Fetches run in parallel with retries, timeouts and a shared session.
  * Items get one schema (Item), duplicates are dropped across sources (the same
    story appears in 5 outlets), and items are filtered by date.
  * Topic tagging (pricing, regulation, drivers, delivery, ...) in Spanish and English,
    plus a flag for competitors (DiDi, Uber, ...) mentioned in the same story.
  * SQLite history, so every run can report only what is NEW.
  * CSV export for Power BI and a Markdown digest for an LLM prompt.

Quick start:
    from rappi_scraper import collect, export_csv, build_digest
    result = collect(max_age_days=14)
    export_csv(result.items, "rappi_intel.csv")
    digest, refs = build_digest(result.new_items)

Command line:
    python rappi_scraper.py --days 14 --new --csv rappi_intel.csv
"""

from __future__ import annotations

import base64
import binascii
import csv
import functools
import hashlib
import html as html_lib
import json
import logging
import os
import re
import sqlite3
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------------------------
# Course helpers (used by the week 1 notebooks: keep these unchanged)
# ---------------------------------------------------------------------------

# Standard headers to fetch a website
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
}


def fetch_website_contents(url):
    """
    Return the title and contents of the website at the given url;
    truncate to 2,000 characters as a sensible limit
    """
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.content, "html.parser")
    title = soup.title.string if soup.title else "No title found"
    if soup.body:
        for irrelevant in soup.body(["script", "style", "img", "input"]):
            irrelevant.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    else:
        text = ""
    return (title + "\n\n" + text)[:2_000]


def fetch_website_links(url):
    """
    Return the links on the webiste at the given url
    I realize this is inefficient as we're parsing twice! This is to keep the code in the lab simple.
    Feel free to use a class and optimize it!
    """
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.content, "html.parser")
    links = [link.get("href") for link in soup.find_all("a")]
    return [link for link in links if link]


# ---------------------------------------------------------------------------
# Rappi market-intelligence collector
# ---------------------------------------------------------------------------

log = logging.getLogger("rappi_intel")

# Browser-like headers for news sites (some sites return 406 without Accept)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-MX,es;q=0.9,en;q=0.8",
}

DEFAULT_DB = Path(__file__).with_name("rappi_intel.db")


# ---------------------------------------------------------------------------
# Keywords & topics
# ---------------------------------------------------------------------------

KEYWORD_RE = re.compile(r"\b(rappi|rappipay|rappicard|rappitenderos?|rappimall)\b", re.IGNORECASE)

# Competitors to flag in the same story. Uber is included on purpose: a story
# about "Rappi vs Uber Eats" is a head-to-head read for DiDi Food.
COMPETITOR_RE = re.compile(
    r"\b(didi(?:\s*food)?|uber(?:\s*eats)?|ifood|pedidos\s*ya|cornershop|jokr"
    r"|mercado\s*(?:libre|pago)|nubank|stori|oxxo\s*premia|spin\s*by\s*oxxo)\b",
    re.IGNORECASE,
)

# Topic -> regex (Spanish + English), matched on accent-stripped lower-case text.
TOPICS = {
    "pricing_promos": r"tarifa|precio|descuento|promocion|cupon|rappi prime|prime\b|suscripcion|comision"
                      r"|envio gratis|costo de envio|pricing|price|discount|promo|fee|subscription|free delivery",
    "regulation_legal": r"regulaci|regular\b|\bley\b|reforma|imss|plataformas digitales|impuesto|\bsat\b"
                        r"|sancion|profeco|congreso|senado|legisla|cofece|antimonopolio|\bsic\b|superintendencia"
                        r"|demanda|juez|tribunal|suprema corte|condusef|cnbv"
                        r"|regulat|\blaw\b|legislat|court|lawsuit|antitrust|\btax",
    "couriers": r"repartidor|rappitendero|domiciliario|trabajador|socio|courier|gig worker|seguridad social"
                r"|paro|protesta|huelga|strike",
    # "entrega" alone is not delivery ("entregar un padrón" = hand over a list)
    "delivery_restaurants": r"delivery|entregas? a domicilio|domicilio|comida|restaurante|\bpedidos?\b|dark kitchen|cocina oculta"
                            r"|food\b|restaurant",
    "quick_commerce": r"\bturbo\b|minutos|dark store|tienda oscura|supermercado|despensa|farmacia"
                      r"|retail|grocery|quick commerce|q-commerce|ultra ?rapid",
    "fintech": r"rappipay|rappicard|rappi pay|rappi card|tarjeta|credito|banco|bancari|fintech|pagos?\b"
               r"|billetera|wallet|prestamo|ahorro|inversion en cuenta|card|lending|payments?",
    # How delivery works: robots, drones, dispatch and batching, routing, delivery times, AI for orders.
    # Only delivery-specific terms: plain "AI" or "algorithm" would pull in robotaxi and finance stories.
    "delivery_tech": r"robots?\b|robo courier|drones?\b|serve robotics|avride|coco robot|flytrex|\bwing\b"
                     r"|agentic|ai agents?|ai-native|ordering (app|platform)"
                     r"|starship|nuro|drone deliver|entrega con drones?|batching|batched|dispatch|routing|ruteo"
                     r"|delivery times?|tiempos? de entrega|tiempo estimado|\beta\b|order (batching|assignment)"
                     r"|optimi[sz]|optimiza",
    "financials": r"ingreso|ganancia|utilidad|rentab|resultados|ronda|financiamiento|levanta|valuacion|valoracion"
                  r"|unicornio|softbank|\bipo\b|oferta publica|salida a bolsa|revenue|profit|funding|raise[sd]?"
                  r"|valuation|investor|round|ebitda|gmv",
    "expansion_product": r"lanza|nueva funcion|expansion|ciudad|llega a|launch|new feature|expan|partnership"
                         r"|alianza|acuerdo|adquisi|acquisi|deal|inteligencia artificial|\bia\b|\bai\b",
    "leadership_org": r"despid|recorte|layoff|cofundador|co-founder|\bceo\b|director|nombra|nombramiento"
                      r"|simon borrero|sebastian mejia|juan pablo ortega|reestructura|restructur",
    "competition": r"compet|rival|cuota de mercado|participacion de mercado|market share|frente a\b|\bvs\b",
    "safety_incidents": r"seguridad|asalto|\brobo|asesina|homicidio|secuestr|denuncia|accidente|choque|multa"
                        r"|fraude|hackeo|filtracion|safety|assault|robbery|crash|fraud|breach|\bfine[sd]?\b",
}
TOPIC_RES = {k: re.compile(v, re.IGNORECASE) for k, v in TOPICS.items()}


def _strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------

@dataclass
class Source:
    name: str
    kind: str                    # "gnews" | "rss" | "html" | "promos"
    url: str = ""                # for rss / html
    site: str = ""               # for gnews: restrict to a domain
    query: str = ""
    lang: str = "es-419"         # gnews language
    country: str = "MX"          # gnews edition
    article_pattern: str = ""    # for html: regex the link path must match
    title_pattern: str = ""      # optional regex the title must match
    require_keyword: bool = True # set False for feeds that are already about Rappi
    publisher: str = ""          # for rss / html: the outlet's name, when its items don't carry one
    enabled: bool = True



RAPPI_QUERY = "Rappi OR RappiPay OR RappiCard"


def _gn(name, site="", lang="es-419", country="MX", query=RAPPI_QUERY, enabled=True):
    return Source(name, "gnews", site=site, lang=lang, country=country, query=query, enabled=enabled)


SOURCES: list[Source] = [
    # --- Broad news: Mexico first, then Colombia (HQ) and global English ----
    _gn("gnews_mx"),
    _gn("gnews_mx_vs_didi", query='Rappi ("DiDi Food" OR DiDi) México'),
    _gn("gnews_mx_regulation", query='Rappi ("plataformas digitales" OR repartidores) reforma'),
    _gn("gnews_mx_fintech", query='RappiCard OR RappiPay OR "Rappi" tarjeta México'),
    _gn("gnews_mx_turbo", query='"Rappi Turbo" OR "Turbo de Rappi"'),
    _gn("gnews_co", country="CO"),
    _gn("gnews_global", lang="en-US", country="US", query="Rappi"),
    # --- Mexican business press ---------------------------------------------
    _gn("el_financiero", site="elfinanciero.com.mx"),
    _gn("el_economista", site="eleconomista.com.mx"),
    _gn("expansion", site="expansion.mx"),
    _gn("forbes_mx", site="forbes.com.mx"),
    _gn("el_universal", site="eluniversal.com.mx"),
    _gn("milenio", site="milenio.com"),
    _gn("xataka_mx", site="xataka.com.mx"),
    _gn("bloomberg_linea", site="bloomberglinea.com"),
    # --- Colombian business press (corporate, funding and IPO news) ---------
    _gn("la_republica", site="larepublica.co", country="CO"),
    _gn("portafolio", site="portafolio.co", country="CO"),
    _gn("valora_analitik", site="valoraanalitik.com", country="CO"),
    _gn("el_tiempo", site="eltiempo.com", country="CO"),
    # --- LatAm startup / global business and tech ---------------------------
    _gn("contxto", site="contxto.com"),
    _gn("latam_list", site="latamlist.com", lang="en-US", country="US", query="Rappi"),
    _gn("rest_of_world", site="restofworld.org", lang="en-US", country="US", query="Rappi"),
    _gn("bloomberg", site="bloomberg.com", lang="en-US", country="US", query="Rappi"),
    _gn("reuters", site="reuters.com", lang="en-US", country="US", query="Rappi"),
    # TechCrunch's tag feed is Rappi-only and carries summaries (Google News gives headlines only)
    Source("techcrunch", "rss", url="https://techcrunch.com/tag/rappi/feed/", require_keyword=False,
           publisher="TechCrunch"),
    # No Rappi newsroom source: rappi.com/newsroom redirects to the delivery storefront.
    _gn("financial_times", site="ft.com", lang="en-US", country="US", query="Rappi"),
    # --- Restaurant / retail trade press ------------------------------------
    _gn("trade_press", query=(
        "Rappi (site:merca20.com OR site:mundoejecutivo.com.mx OR site:elempresario.mx "
        "OR site:pymempresario.com OR site:entrepreneur.com)")),
    # --- Other Rappi markets (off by default: DiDi Mexico focus) ------------
    _gn("gnews_br", lang="pt-BR", country="BR", enabled=False),
    _gn("gnews_ar", country="AR", enabled=False),
    _gn("gnews_cl", country="CL", enabled=False),
    _gn("gnews_pe", country="PE", enabled=False),
    _gn("gnews_ec", country="EC", enabled=False),
    # --- Courier sentiment (Reddit often blocks bots: off by default) -------
    Source("reddit_rappi", "rss", url="https://www.reddit.com/search.rss?q=rappi&sort=new",
           enabled=False),
    # --- Rappi promotions: terms & conditions (primary source) --------------
    # One page per country on promos.rappi.com; other countries off by default.
    Source("promos_mx", "promos", url="https://promos.rappi.com/mexico", country="MX", lang="es",
           require_keyword=False),
    Source("promos_co", "promos", url="https://promos.rappi.com/colombia", country="CO", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_ar", "promos", url="https://promos.rappi.com/argentina", country="AR", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_br", "promos", url="https://promos.rappi.com/brasil", country="BR", lang="pt",
           require_keyword=False, enabled=False),
    Source("promos_cl", "promos", url="https://promos.rappi.com/chile", country="CL", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_pe", "promos", url="https://promos.rappi.com/peru", country="PE", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_ec", "promos", url="https://promos.rappi.com/ecuador", country="EC", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_uy", "promos", url="https://promos.rappi.com/uruguay", country="UY", lang="es",
           require_keyword=False, enabled=False),
    Source("promos_cr", "promos", url="https://promos.rappi.com/costa-rica", country="CR", lang="es",
           require_keyword=False, enabled=False),
]


# Coupon-aggregator posts ("Código Promocional Rappi: $100 Menos en Diciembre"), from coupon
# sites, often carried by the Google News searches: vague, empty offers.
# Matched on the accent-stripped, lower-case headline.
COUPON_TITLE_RE = re.compile(
    r"\bcupon(es)?\b|\bcodigos? (promocional(es)?|de descuento)\b|\bpromo ?codes?\b|\bcoupons?\b")


def get_source(name):
    return next(s for s in SOURCES if s.name == name)


# ---------------------------------------------------------------------------
# Item schema
# ---------------------------------------------------------------------------


@dataclass
class Item:
    source: str
    title: str
    url: str
    published: str = ""          # ISO 8601, UTC; empty if the source gives no date
    publisher: str = ""
    publisher_url: str = ""      # the outlet's home page, from Google News' <source url=...>
    summary: str = ""
    lang: str = ""
    country: str = ""            # where the story happens, as far as we know (see country_basis)
    topics: list[str] = field(default_factory=list)
    competitors: list[str] = field(default_factory=list)
    also_in: list[str] = field(default_factory=list)  # other sources (feeds) carrying the same headline
    also_in_publishers: list[str] = field(default_factory=list)  # the distinct outlets behind them
    content: str = ""            # article text, filled by add_article_contents()
    is_new: bool = True          # not seen in a previous run (SQLite history)
    first_seen: str = ""
    # The Google News edition that was searched ("MX" for gl=MX). It says which
    # search found the story, NOT where the story happens: the MX edition also
    # returns Costa Rican, Chilean and Californian stories in Spanish.
    edition: str = ""
    # How `country` was decided: "story" (the article text, read by the fast model),
    # "headline" (a place named in the headline), "publisher" (the outlet's domain or
    # name), "edition" (only the search edition: unverified) or "" (unknown).
    country_basis: str = ""
    # Filled by research.read_articles(): what the article's claims rest on
    # e.g. "press release (Rappi)", "own reporting", and the claims themselves with
    # who made them (see research.CLAIM_KEYS).
    basis: str = ""
    claims: list[dict] = field(default_factory=list)
    # Names and numbers that identify the story's primary sources (people, bill and
    # decree numbers, court cases), filled by research.read_articles() and searched
    # in the deep dive's later rounds: [{"type": "bill", "value": "expediente 23.736"}]
    identifiers: list[dict] = field(default_factory=list)
    # Filled by research.find_original_reports(): the story cluster this item belongs to
    # ("K3"), how many outlets ran it, how many of their texts are original reports
    # (not copies of each other) and how many couldn't be read; and, for a copy,
    # the id of the item it copies and how much of the text is the same.
    cluster: str = ""
    outlets: int = 0
    original_reports: int = 0
    unread_reports: int = 0
    origin: str = ""             # id of the original report this item's text belongs to
    copy_of: str = ""            # URL of the original, when this item's text is a copy
    copy_similarity: float = 0.0

    @property
    def country_verified(self):
        return bool(self.country) and self.country_basis in ("story", "headline", "publisher")

    @property
    def key(self):
        return _normalise_title(self.title)

    @property
    def id(self):
        return hashlib.sha1(self.key.encode("utf-8")).hexdigest()[:16]

    @property
    def date(self):
        return datetime.fromisoformat(self.published) if self.published else None


def _normalise_title(title):
    text = _strip_accents(title).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _parse_date(text):
    if not text:
        return None
    try:
        dt = parsedate_to_datetime(text)  # RSS: "Tue, 01 Dec 2026 02:44:00 GMT"
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))  # Atom
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_MONTH_RX = "|".join(sorted(_MONTHS, key=len, reverse=True))
_TEXT_DATE_RES = [
    re.compile(rf"(?P<d>\d{{1,2}}) de (?P<m>{_MONTH_RX}) de (?P<y>20\d\d)", re.IGNORECASE),  # 13 de enero de 2026
    re.compile(rf"(?P<m>{_MONTH_RX}) (?P<d>\d{{1,2}}), (?P<y>20\d\d)", re.IGNORECASE),       # January 13, 2026
]


def _parse_text_date(text):
    """Find a human-written date ("13 de enero de 2026", "January 13, 2026") in text."""
    for rx in _TEXT_DATE_RES:
        m = rx.search(text or "")
        if m:
            try:
                return datetime(int(m["y"]), _MONTHS[m["m"].lower()], int(m["d"]), tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _html_to_text(html):
    return BeautifulSoup(html or "", "html.parser").get_text(" ", strip=True)


# ---------------------------------------------------------------------------
# Where a story happens
# ---------------------------------------------------------------------------
# A Google News edition is a geotag on the *search*, not on the story: the Mexico
# edition (gl=MX) returns any Spanish-language story it finds relevant, including
# Costa Rican (La Nación, Delfino.cr), Chilean (BioBioChile) and Californian
# (CalMatters en español) ones. So the country comes from the story where possible:
#   1. the article text, when the fast model reads it (research.read_articles) -> "story"
#   2. a place named in the headline ("... en Veracruz", "Costa Rica ...")      -> "headline"
#   3. the outlet's domain (.cr, .cl, .com.mx, ...) or name ("BioBioChile")    -> "publisher"
#   4. only the edition that was searched                                     -> "edition" (unverified)
# The outlet's country comes after the headline because a Mexican paper also
# reports on Chile or the US: the outlet says where it is, not where the story is.

# Country-code top-level domains of the markets the brief may see. Generic ones
# (.com, .org, .net, .news, ...) say nothing and are not listed. A bare ".co" is
# used worldwide as a short ".com" (modernretail.co is American), so only
# ".com.co", ".gov.co", ... count as Colombia (see _domain_country).
CCTLD_COUNTRY = {
    "mx": "MX", "cr": "CR", "cl": "CL", "pe": "PE", "ar": "AR", "br": "BR", "es": "ES",
    "ec": "EC", "gt": "GT", "uy": "UY", "ve": "VE", "bo": "BO", "py": "PY", "do": "DO", "pa": "PA",
    "hn": "HN", "sv": "SV", "ni": "NI", "pr": "PR", "uk": "GB", "ca": "CA", "au": "AU", "in": "IN",
}

# Country names that show up in outlet names ("La Nación Costa Rica", "BioBioChile",
# "Infobae México"). Matched on the accent-stripped, lower-case publisher name.
_NAME_COUNTRY = [
    (r"costa ?rica", "CR"), (r"chile", "CL"), (r"colombia", "CO"), (r"peru\b", "PE"), (r"argentin", "AR"),
    (r"brasil|brazil", "BR"), (r"espana|spain", "ES"), (r"ecuador", "EC"), (r"guatemala", "GT"),
    (r"uruguay", "UY"), (r"venezuela", "VE"), (r"bolivia", "BO"), (r"paraguay", "PY"),
    (r"dominicana", "DO"), (r"panama", "PA"), (r"honduras", "HN"), (r"el salvador", "SV"),
    (r"nicaragua", "NI"), (r"puerto rico", "PR"), (r"mexic|\bmx\b", "MX"),
]

# Outlets whose name and domain don't give their country away. Add to it as you meet them.
KNOWN_PUBLISHERS = {
    "calmatters": "US", "los angeles times": "US", "reuters": "", "bloomberg linea": "",
    "milenio": "MX", "el universal": "MX", "el financiero": "MX", "el economista": "MX", "expansion": "MX",
    "forbes mexico": "MX", "xataka mexico": "MX", "la jornada": "MX", "proceso": "MX", "excelsior": "MX",
    "el ceo": "MX", "sin embargo": "MX", "infobae": "",
}

# The same, by domain: Google News gives the outlet's home page, and a resolved link
# its article URL. "La Nación" alone could be Costa Rican or Argentinian; nacion.com is Costa Rican.
KNOWN_DOMAINS = {
    "nacion.com": "CR", "crhoy.com": "CR", "teletica.com": "CR", "elobservador.cr": "CR",
    "lanacion.com.ar": "AR", "calmatters.org": "US", "latimes.com": "US", "sfchronicle.com": "US",
    "milenio.com": "MX", "laverdadnoticias.com": "MX", "eltiempo.com": "CO", "semana.com": "CO",
    "latercera.com": "CL", "emol.com": "CL",
}

# Places named in a headline: country names and unambiguous Mexican states and cities.
# Ambiguous names (Santiago, Córdoba, León, San José, Guerrero, Hidalgo, ...) are left out
# on purpose: no country is better than a wrong one. Accent-stripped, lower case.
HEADLINE_PLACES = {
    "MX": r"mexico|mexican[oa]s?|cdmx|edomex|jalisco|guadalajara|monterrey|nuevo leon|veracruz|puebla"
          r"|queretaro|yucatan|cancun|quintana roo|tijuana|baja california|chihuahua|sonora|oaxaca|chiapas"
          r"|guanajuato|coahuila|sinaloa|culiacan|tabasco|michoacan|morelos|aguascalientes|san luis potosi"
          r"|tamaulipas|zacatecas|acapulco|imss|semovi|sheinbaum",
    "CR": r"costa ?rica|costarricense\w*",
    "CL": r"chile|chilen[oa]s?",
    "CO": r"colombia\w*|bogota|medellin",
    "AR": r"argentin\w*|buenos aires",
    "PE": r"peru|peruan[oa]s?",
    "BR": r"brasil\w*|brazil\w*|sao paulo",
    "ES": r"espana|madrid|barcelona",
    "US": r"estados unidos|eeuu|ee uu|united states|california\w*|nueva york|new york|texas|florida"
          r"|san francisco|chicago",
}
_HEADLINE_PLACE_RES = {c: re.compile(rf"\b(?:{p})\b") for c, p in HEADLINE_PLACES.items()}


def headline_country(title):
    """The country a headline names, or "" when it names none or several."""
    text = _strip_accents(title or "").lower()
    found = {c for c, rx in _HEADLINE_PLACE_RES.items() if rx.search(text)}
    return found.pop() if len(found) == 1 else ""


def _domain_country(url_or_host):
    """Country from a domain: KNOWN_DOMAINS, Rappi's regional pages, then its country-code TLD, or ""."""
    parsed = urlparse(url_or_host if "//" in url_or_host else f"//{url_or_host}")
    host = parsed.netloc.lower().rstrip(".").removeprefix("www.")
    if not host or host == "news.google.com":
        return ""
    for domain, code in KNOWN_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return code
    if host.endswith("rappi.com") and (m := re.match(r"/([a-z]{2})/", parsed.path)):
        return m.group(1).upper()  # rappi.com/mx/es/newsroom/... -> MX
    if re.search(r"\.(com|gov|org|edu|net)\.co$", host):
        return "CO"
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    return CCTLD_COUNTRY.get(tld, "")


def publisher_country(publisher="", url="", site="", publisher_url=""):
    """
    The outlet's country from its domain or name, or "" when they don't say.
    The URL of a Google News item is a news.google.com link until it is resolved;
    publisher_url (Google News' <source url=...>) gives the outlet's domain before that.
    """
    name = _strip_accents(publisher).lower().strip()
    for candidate in (publisher_url, site, "" if is_gnews(url) else url):
        if candidate and (found := _domain_country(candidate)):
            return found
    if name in KNOWN_PUBLISHERS:
        return KNOWN_PUBLISHERS[name]
    if re.fullmatch(r"[\w.-]+\.[a-z]{2}", name):  # an outlet named after its domain: "Delfino.cr"
        if found := _domain_country(name):
            return found
    for pattern, code in _NAME_COUNTRY:
        if re.search(pattern, name):
            return code
    return ""


def set_country(item, site=""):
    """
    Set item.country / item.country_basis from the best evidence there is: a place
    in the headline, then the outlet, then (unverified) the search edition.
    A country read from the story itself is never overwritten.
    """
    if item.country_basis == "story":
        return item
    if found := headline_country(item.title):
        item.country, item.country_basis = found, "headline"
    elif found := publisher_country(item.publisher, item.url, site, item.publisher_url):
        item.country, item.country_basis = found, "publisher"
    elif item.edition:
        item.country, item.country_basis = item.edition, "edition"
    return item


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _make_session():
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_session = _make_session()


def _get(url, timeout=20):
    response = _session.get(url, timeout=timeout)
    response.raise_for_status()
    return response


# ---------------------------------------------------------------------------
# Fetchers: each returns a list of Item for one source
# ---------------------------------------------------------------------------


def _gnews_url(src, max_age_days):
    query = f"({src.query}) site:{src.site}" if src.site else src.query
    if max_age_days:
        query += f" when:{max_age_days}d"
    lang = src.lang if src.lang.endswith("-419") else src.lang.split("-")[0]
    return (
        f"https://news.google.com/rss/search?q={quote_plus(query)}"
        f"&hl={src.lang}&gl={src.country}&ceid={src.country}:{lang}"
    )


def _clean_link(link):
    """Unwrap Bing News redirect links to the publisher's URL."""
    if "bing.com" in link and "url=" in link:
        return parse_qs(urlparse(link).query).get("url", [link])[0]
    return link


def _parse_feed(content, src):
    """Parse RSS 2.0 or Atom into Items."""
    root = ET.fromstring(content)
    atom = "{http://www.w3.org/2005/Atom}"
    lang = src.lang if src.kind == "gnews" else ""
    edition = src.country if src.kind == "gnews" else ""  # the search's edition, not the story's country
    items = []
    for node in root.iter("item"):
        title = (node.findtext("title") or "").strip()
        source_node = node.find("source")
        publisher = (source_node.text or "").strip() if source_node is not None else src.publisher
        # Google News gives the outlet's home page here (<source url="https://www.nacion.com">),
        # so its domain is known before the news.google.com link is resolved.
        publisher_url = source_node.get("url", "") if source_node is not None else ""
        if publisher:
            title = title.removesuffix(f" - {publisher}")  # Google News appends the outlet
        date = _parse_date(node.findtext("pubDate"))
        summary = "" if src.kind == "gnews" else _html_to_text(node.findtext("description"))
        items.append(set_country(Item(
            source=src.name, title=title, url=_clean_link((node.findtext("link") or "").strip()),
            published=date.isoformat() if date else "", publisher=publisher, publisher_url=publisher_url,
            summary=summary[:500], lang=lang, edition=edition,
        ), site=src.site))
    for node in root.iter(f"{atom}entry"):
        link = node.find(f"{atom}link")
        date = _parse_date(node.findtext(f"{atom}published") or node.findtext(f"{atom}updated"))
        items.append(Item(
            source=src.name, title=(node.findtext(f"{atom}title") or "").strip(),
            publisher=src.publisher,
            url=link.get("href", "") if link is not None else "",
            published=date.isoformat() if date else "",
            summary=_html_to_text(node.findtext(f"{atom}summary"))[:500],
        ))
    return items


def _card_date(link, pattern):
    """
    Date shown next to an article link on a listing page. Walks up from the
    link while the container still holds only this one article, so a date
    from a neighbouring card is never picked up.
    """
    href = link["href"]
    node = link
    for _ in range(6):
        node = node.parent
        if node is None:
            return None
        hrefs = {a["href"] for a in node.find_all("a", href=True)
                 if not pattern or pattern.search(urlparse(urljoin("https://x", a["href"])).path)}
        if len(hrefs - {href}) > 0:
            return None
        found = _parse_text_date(node.get_text(" ", strip=True))
        if found:
            return found
    return None


_PUBLISHED_RES = [
    re.compile(r'"publishedAt"\s*:\s*"([^"]+)"'),
    re.compile(r'<meta[^>]+property="article:published_time"[^>]+content="([^"]+)"'),
    re.compile(r'"datePublished"\s*:\s*"([^"]+)"'),
    re.compile(r'<time[^>]+datetime="([^"]+)"'),
]


_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL)  # og:title on company sites is often just the brand


def _article_meta(url):
    """(date, title) read from the article page itself: a fallback for listing pages."""
    try:
        page = html_lib.unescape(_get(url).text)
    except Exception as e:
        log.info("No metadata for %s: %s", url, e)
        return None, ""
    date = None
    for rx in _PUBLISHED_RES:
        m = rx.search(page)
        if m and (date := _parse_date(m.group(1))):
            break
    m = _H1_RE.search(page)
    return date, (_html_to_text(m.group(1)) if m else "")


def _weak_title(title):
    """Listing titles that are a bare word ("Rappi") or cut off ("La colaboración que..."). """
    return len(title.split()) < 3 or title.endswith(("...", "…"))


def _fetch_html(src):
    soup = BeautifulSoup(_get(src.url).content, "html.parser")
    domain = urlparse(src.url).netloc
    pattern = re.compile(src.article_pattern) if src.article_pattern else None
    items, by_url = [], {}
    for a in soup.find_all("a", href=True):
        href = urljoin(src.url, a["href"]).split("#")[0]
        if urlparse(href).netloc != domain:
            continue
        if pattern and not pattern.search(urlparse(href).path):
            continue
        title = a.get("title") or a.get_text(" ", strip=True)
        item = by_url.get(href)
        if item is None:
            if not title:  # e.g. an image link; the titled link to the same article comes later
                continue
            item = by_url[href] = Item(source=src.name, title=title, url=href, publisher=_site_name(domain))
            items.append(item)
        if not item.published and (dt := _card_date(a, pattern)):
            item.published = dt.isoformat()

    todo = [i for i in items if not i.published or _weak_title(i.title)]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for item, (date, title) in zip(todo, pool.map(lambda i: _article_meta(i.url), todo)):
                if not item.published and date:
                    item.published = date.isoformat()
                if title and _weak_title(item.title):
                    item.title = title
    return items


# ---------------------------------------------------------------------------
# Promotions: terms & conditions on promos.rappi.com
# ---------------------------------------------------------------------------
# Each country page is a Squarespace events calendar where every "event" is
# one promotion: start / end date = validity window, body = the legal T&C.
# Its JSON view (?format=json) lists every promo active in the current month,
# which is more complete than the RSS feed (20 items, and broken entities on
# the Mexico page).


@dataclass
class PromoItem(Item):
    valid_from: str = ""         # ISO date
    valid_to: str = ""           # ISO date
    updated: str = ""            # last edit of the T&C page, ISO 8601 UTC
    promo_name: str = ""         # name given in the legal text
    coupons: list[str] = field(default_factory=list)
    discounts: list[str] = field(default_factory=list)   # e.g. ["15%"]
    benefits: list[str] = field(default_factory=list)    # descuento, envio_gratis, cashback, ...
    partner: str = ""            # brand that sponsors / funds the promo
    audience: list[str] = field(default_factory=list)    # pro_black, pro, rappicard, new_users
    min_order: str = ""
    max_benefit: str = ""

    @property
    def key(self):
        # Many T&C share near-identical titles ("Envío Gratis", "Cupón"), so the
        # title-based de-duplication would merge different promos. The URL is
        # unique, and as a single token it is never "similar" to another key.
        return self.url

    @property
    def is_active(self):
        today = datetime.now(timezone.utc).date().isoformat()
        return (not self.valid_from or self.valid_from <= today) and (not self.valid_to or self.valid_to >= today)


_TC_PREFIX_RE = re.compile(
    r"^\s*(?:bases legales:?\s*)?t[ée]rminos\s*(?:y|&|e)\s*condi[cç](?:iones|[õo]es)"
    r"(?:\s+(?:de la promoci[oó]n|generales|del?)\b)?\s*[-–—:]*\s*", re.IGNORECASE)
_QUOTES = "“”\"«»'‘’"

_PROMO_NAME_RE = re.compile(
    r"(?:promoci[oó]n|campa[ñn]a|din[aá]mica|concurso|promo[cç][aã]o)\s+(?:denominada|denominado|llamada)\s+"
    r"[“\"«]\s*(.+?)\s*[”\"»]", re.IGNORECASE)
_COUPON_RES = [
    re.compile(r"c[oó]digo[^“\"]{0,40}[“\"]\s*([A-Z0-9][A-Z0-9_-]{2,30})\s*[”\"]"),
    re.compile(r"cup[oó]n:?\s*[“\"]?([A-Z0-9][A-Z0-9_-]{3,30})\b"),
]
_PERCENT_RE = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*%")
_PARTNER_RES = [
    re.compile(r"\by por\s+(.{3,90}?),?\s*\(en adelante,?\s*[“\"]Aliado", re.IGNORECASE),
    re.compile(r"[“\"]Aliado Comercial[”\"]\)?,?\s*(?:es|ser[aá])?\s*(.{3,60}?)[,.;]", re.IGNORECASE),
    re.compile(r"patrocinad[ao] por\s+(.{3,60}?)[,.;(]", re.IGNORECASE),
]
_MIN_ORDER_RE = re.compile(
    r"(?:monto\s+)?m[ií]nimo\s+de\s+compra\s+(?:de\s+)?(?:\$\s*)?([\d.,]+\s*(?:pesos|MXN|COP|M\.N\.)?)", re.IGNORECASE)
_MAX_BENEFIT_RE = re.compile(
    r"(?:no podr[aá] ser superior a|tope (?:m[aá]ximo )?de|hasta un m[aá]ximo de)\s+\$?\s*([\d.,]+)"
    r"(?:\s*\([^)]*\))?\s*(Cr[eé]ditos(?: de Rappi)?|pesos|MXN|COP)?", re.IGNORECASE)

# Benefit type -> regex on accent-stripped lower text
_BENEFITS = {
    "descuento": r"descuento|\d+\s*% ?off|\boff\b|rebaja",
    "envio_gratis": r"envio gratis|envios gratis|sin costo de envio|frete gratis",
    "cashback": r"cashback|cash back|devolucion",
    "creditos": r"creditos",
    "msi": r"meses sin intereses",
    "nxm": r"\b[2-4]x[1-3]\b",
    "membresia": r"membresia|suscripcion|rappi ?pro\b|pro black|prime",
    "regalo": r"regalo|obsequio",
    "sorteo": r"sorteo|concurso|ganador|carrera de compras",
}
_BENEFIT_RES = {k: re.compile(v) for k, v in _BENEFITS.items()}
_AUDIENCE = {
    "pro_black": r"pro black",
    "pro": r"(?:rappi ?|usuarios? |membresia )pro\b(?!\s*black)",
    "rappicard": r"rappicard|tarjeta rappi",
    "new_users": r"nuevos usuarios|primera (?:orden|compra)|usuarios nuevos",
}
_AUDIENCE_RES = {k: re.compile(v) for k, v in _AUDIENCE.items()}


def _ms_to_dt(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc) if ms else None


def _clean_promo_title(title):
    title = html_lib.unescape(title or "").replace("\xa0", " ")
    title = _TC_PREFIX_RE.sub("", title).strip().strip(_QUOTES + " –-").strip()
    return re.sub(r"\s+", " ", title)


def _uniq(values):
    return list(dict.fromkeys(v for v in values if v))


def _promo_details(title, text):
    """Pull the commercial terms out of a T&C text (Spanish legal boilerplate)."""
    name_m = _PROMO_NAME_RE.search(text)
    name = name_m.group(1).strip() if name_m else ""
    head = f"{title} {name}"

    coupons = []
    for rx in _COUPON_RES:
        coupons += rx.findall(f"{title} {text[:4000]}")
    discounts = _PERCENT_RE.findall(head) or _PERCENT_RE.findall(text[:1500])[:3]

    partner = ""
    for rx in _PARTNER_RES:
        if m := rx.search(text):
            partner = re.split(r"\s+con domicilio|\s+\(|,\s*S\.?A\.?|,\s*con\b", m.group(1))[0].strip(" ,.")
            break

    # Benefit from the title / promo name; the start of the T&C only as a fallback
    # (it mentions Rappi Pro and Créditos as boilerplate, so membership is skipped there)
    benefits = [k for k, rx in _BENEFIT_RES.items() if rx.search(_strip_accents(head).lower())]
    if not benefits:
        low_start = _strip_accents(text[:600]).lower()
        benefits = [k for k, rx in _BENEFIT_RES.items() if k != "membresia" and rx.search(low_start)]
    low_all = _strip_accents(text).lower()
    min_m, max_m = _MIN_ORDER_RE.search(text), _MAX_BENEFIT_RE.search(text)
    return {
        "promo_name": name,
        "coupons": _uniq(c.upper() for c in coupons),
        "discounts": _uniq(d.replace(",", ".") + "%" for d in discounts),
        "benefits": benefits,
        "partner": partner if len(partner) > 2 else "",
        "audience": [k for k, rx in _AUDIENCE_RES.items() if rx.search(low_all)],
        "min_order": min_m.group(1).strip() if min_m else "",
        "max_benefit": " ".join(g for g in max_m.groups() if g).strip() if max_m else "",
    }


def _promo_summary(p):
    parts = [f"Vigencia {p.valid_from or '?'} -> {p.valid_to or '?'}"]
    benefit = ", ".join(p.benefits)
    if p.discounts:
        benefit += (" " if benefit else "") + "/".join(p.discounts)
    if benefit:
        parts.append(f"Beneficio: {benefit}")
    if p.coupons:
        parts.append("Cupón: " + ", ".join(p.coupons))
    if p.partner:
        parts.append(f"Aliado: {p.partner}")
    if p.audience:
        parts.append("Para: " + ", ".join(p.audience))
    if p.min_order:
        parts.append(f"Mínimo: {p.min_order}")
    if p.max_benefit:
        parts.append(f"Tope: {p.max_benefit}")
    return " | ".join(parts)


def _fetch_promos(src, months_ahead=1, max_chars=4_000):
    """
    Read a promos.rappi.com country page through its JSON view: the current
    month plus `months_ahead` months (to catch promos already announced).
    """
    items, seen = [], set()
    url = f"{src.url}?format=json"
    for _ in range(months_ahead + 1):
        data = _get(url, timeout=30).json()
        for raw in data.get("items", []):
            if raw.get("id") in seen:
                continue
            seen.add(raw.get("id"))
            text = re.sub(r"\s+", " ", html_lib.unescape(_html_to_text(raw.get("body")))).strip()
            title = _clean_promo_title(raw.get("title"))
            details = _promo_details(title, text)
            # Generic titles ("Cupón", "Envío Gratis") -> use the name from the legal text
            name = details["promo_name"]
            if name and name.lower() not in title.lower() and len(title.split()) < 4:
                title = f"{title}: {name}" if title else name
            published, start, end, updated = (_ms_to_dt(raw.get(k)) for k in
                                              ("publishOn", "startDate", "endDate", "updatedOn"))
            item = PromoItem(
                source=src.name, title=f"T&C Rappi {src.country}: {title}",
                url=f"https://promos.rappi.com{raw.get('fullUrl', '')}",
                published=published.isoformat() if published else "", publisher="Rappi (T&C)",
                lang=src.lang, country=src.country, content=text[:max_chars],
                valid_from=start.date().isoformat() if start else "",
                valid_to=end.date().isoformat() if end else "",
                updated=updated.isoformat() if updated else "", **details,
            )
            item.summary = _promo_summary(item)
            # build_digest() prints content over summary: lead with the extracted terms
            item.content = f"{item.summary}\n{text}"[:max_chars]
            items.append(item)
        next_url = (data.get("pagination") or {}).get("nextPageUrl")
        if not next_url:
            break
        url = f"{src.url}{next_url}&format=json"
    return items



def fetch_source(src, max_age_days=None):
    """Fetch one source and return its raw Items (no filtering)."""
    if src.kind == "gnews":
        return _parse_feed(_get(_gnews_url(src, max_age_days)).content, src)
    if src.kind == "rss":
        return _parse_feed(_get(src.url).content, src)
    if src.kind == "html":
        return _fetch_html(src)
    if src.kind == "promos":
        return _fetch_promos(src)
    raise ValueError(f"Unknown source kind: {src.kind}")


# ---------------------------------------------------------------------------
# Filtering, tagging, de-duplication
# ---------------------------------------------------------------------------


def _tag(item):
    text = _strip_accents(f"{item.title} {item.summary}").lower()
    item.topics = [topic for topic, rx in TOPIC_RES.items() if rx.search(text)]
    item.competitors = sorted({m.lower().replace(" ", "") for m in COMPETITOR_RE.findall(text)})
    return item


def _is_coupon_post(item):
    """A coupon-aggregator headline (see COUPON_TITLE_RE)."""
    return bool(COUPON_TITLE_RE.search(_strip_accents(item.title).lower()))


def _keep(item, src, cutoff):
    if not item.title or not item.url:
        return False
    if src.kind != "promos" and _is_coupon_post(item):  # Rappi's own promo pages are kept
        return False
    if src.title_pattern and not re.search(src.title_pattern, item.title):
        return False
    if src.require_keyword and not KEYWORD_RE.search(f"{item.title} {urlparse(item.url).path}"):
        return False
    if cutoff and item.date and item.date < cutoff:
        return False
    if cutoff and not item.date and src.kind == "html":
        # Listing pages link old articles too; a missing date means the article
        # lookup failed (timeout, throttling), not that the story is recent.
        log.info("Dropping undated %s item: %s", src.name, item.url)
        return False
    return True


def _similar(a, b, threshold=0.8):
    """Token Jaccard similarity: catches the same headline with small edits."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= threshold


def _site_name(domain):
    """The outlet's name for a page scraped directly: "Rappi" for rappi.com, else the domain."""
    host = domain.lower().removeprefix("www.")
    return "Rappi" if host == "rappi.com" or host.endswith(".rappi.com") else host


def _outlet_key(name):
    """Outlet names compared without case and accents ("EL CEO" = "El Ceo")."""
    return _strip_accents(name or "").lower().strip()


def deduplicate(items):
    """
    Drop the same story carried by several sources. The first occurrence wins
    (sources earlier in the registry have priority); the others are recorded in
    `also_in` (the feeds) and `also_in_publishers` (the distinct outlets).

    What this is NOT: confirmation. Items are matched on near-identical headlines,
    and outlets that run the same headline are usually reprinting one wire story
    or one Rappi press release, not reporting it independently. Two searches that
    find the same outlet's article count once in `also_in_publishers`. Read it as
    "how widely the story spread", never as "how many sources confirm it".
    """
    kept, by_key, by_url = [], {}, {}
    for item in items:
        match = by_key.get(item.key) or by_url.get(item.url)
        if match is None and not isinstance(item, PromoItem):  # different promos share boilerplate titles
            match = next((k for k in kept if not isinstance(k, PromoItem) and _similar(k.key, item.key)), None)
        if match is not None:
            if item.source != match.source and item.source not in match.also_in:
                match.also_in.append(item.source)
            outlet = item.publisher or item.source
            if _outlet_key(outlet) != _outlet_key(match.publisher or match.source) \
                    and _outlet_key(outlet) not in map(_outlet_key, match.also_in_publishers):
                match.also_in_publishers.append(outlet)
            continue
        kept.append(item)
        by_key[item.key] = item
        by_url[item.url] = item
    return kept


# ---------------------------------------------------------------------------
# SQLite history
# ---------------------------------------------------------------------------


def _mark_history(items, db_path):
    """Set is_new / first_seen from the history database and record new items."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS items (
                   id TEXT PRIMARY KEY, first_seen TEXT, source TEXT, title TEXT,
                   url TEXT, published TEXT, publisher TEXT, topics TEXT, competitors TEXT)"""
        )
        known = dict(db.execute("SELECT id, first_seen FROM items"))
        for item in items:
            if item.id in known:
                item.is_new, item.first_seen = False, known[item.id]
            else:
                item.is_new, item.first_seen = True, now
                db.execute(
                    "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (item.id, now, item.source, item.title, item.url, item.published,
                     item.publisher, "; ".join(item.topics), "; ".join(item.competitors)),
                )


def load_history(db_path=DEFAULT_DB, days=None):
    """Read past items from the history database (newest first), e.g. for trend charts."""
    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        query, args = "SELECT * FROM items", ()
        if days:
            query += " WHERE first_seen >= ?"
            args = ((datetime.now(timezone.utc) - timedelta(days=days)).isoformat(),)
        return [dict(r) for r in db.execute(query + " ORDER BY first_seen DESC", args)]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@dataclass
class CollectResult:
    items: list[Item]
    counts: dict[str, int]       # items kept per source, before de-duplication
    errors: dict[str, str]       # source name -> error message

    @property
    def new_items(self):
        return [i for i in self.items if i.is_new]

    def by_topic(self, topic):
        return [i for i in self.items if topic in i.topics]

    def summary(self):
        lines = [f"{len(self.items)} unique items, {len(self.new_items)} new"]
        for name, n in self.counts.items():
            lines.append(f"  {name:22} {n:3}" + (f"  ERROR: {self.errors[name]}" if name in self.errors else ""))
        return "\n".join(lines)


def collect(sources=None, max_age_days=14, workers=6, db_path=DEFAULT_DB, max_per_source=None):
    """
    Fetch every enabled source in parallel, then filter by keyword and date,
    tag topics and competitors, drop duplicates and mark what is new.

    sources:        list of Source (default: SOURCES)
    max_age_days:   drop items older than this (undated feed items are kept; undated
                    HTML items are dropped, since their date lookup failed)
    db_path:        SQLite history file; None to skip history (everything is "new")
    max_per_source: keep only the newest N items of each source
    """
    sources = [s for s in (sources or SOURCES) if s.enabled]
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days) if max_age_days else None
    raw, errors = {}, {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_source, s, max_age_days): s for s in sources}
        for future in as_completed(futures):
            src = futures[future]
            try:
                raw[src.name] = future.result()
            except Exception as e:
                errors[src.name] = f"{type(e).__name__}: {e}"[:200]
                log.warning("%s failed: %s", src.name, errors[src.name])

    newest_first = lambda i: i.date.timestamp() if i.date else 0  # noqa: E731
    counts, ordered = {}, []
    for src in sources:  # registry order decides which source "owns" a duplicate
        kept = [_tag(i) for i in raw.get(src.name, []) if _keep(i, src, cutoff)]
        if src.kind == "promos":  # own digest section, ahead of the regex topics
            for i in kept:
                i.topics = ["promos_tc"] + [t for t in i.topics if t != "promos_tc"]
        kept.sort(key=newest_first, reverse=True)  # undated (HTML) items keep page order at the end
        if max_per_source:
            kept = kept[:max_per_source]
        counts[src.name] = len(kept)
        ordered.extend(kept)

    items = deduplicate(ordered)
    items.sort(key=newest_first, reverse=True)
    if db_path:
        _mark_history(items, db_path)
    return CollectResult(items, counts, errors)


def collect_promos(countries=("MX",), include_upcoming=True, db_path=DEFAULT_DB, workers=6):
    """
    Snapshot of Rappi promotions currently in force (and, by default, those
    already announced with a future start date), whatever their publish date.
    collect() only reports T&C *published* in its window; this gives the full
    picture of what a Rappi user can get today.

    countries: country codes of the promo pages ("MX", "CO", ...), or None for all
    """
    sources = [s for s in SOURCES if s.kind == "promos" and (countries is None or s.country in countries)]
    sources = [Source(**{**asdict(s), "enabled": True}) for s in sources]
    result = collect(sources, max_age_days=None, workers=workers, db_path=db_path)
    today = datetime.now(timezone.utc).date().isoformat()
    result.items = [i for i in result.items
                    if i.is_active or (include_upcoming and i.valid_from and i.valid_from > today)]
    result.items.sort(key=lambda i: (i.valid_from, i.published), reverse=True)
    return result


# Google News feed links (news.google.com/rss/articles/<id>) don't redirect over
# HTTP: the page runs JavaScript that asks Google for the publisher's URL. Old ids
# hold the URL in base64; current ones ("AU_yqL...") need that same request,
# made here without a browser: read the signature and timestamp from the article
# page, then call the batchexecute endpoint the page itself calls.
GNEWS_PAGE = "https://news.google.com/rss/articles/{id}"
GNEWS_BATCH = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
_gnews_slots = threading.Semaphore(2)  # at most 2 lookups at a time, so Google doesn't rate-limit us


def is_gnews(url):
    return urlparse(url).netloc == "news.google.com"


def _gnews_base64(gid):
    """The publisher URL of an old-format id, which carries it in base64 ("" for a current id)."""
    try:
        raw = base64.urlsafe_b64decode(gid + "=" * (-len(gid) % 4))
    except (ValueError, binascii.Error):
        return ""
    if b"AU_yqL" in raw[:12]:
        return ""
    m = re.search(rb"https?://[\x21-\x7e]+", raw)
    return m.group(0).decode("ascii") if m else ""


@functools.lru_cache(maxsize=4096)
def resolve_gnews_url(url):
    """
    The publisher's URL behind a Google News link, or "" if it can't be found.
    Two small requests to Google per link, remembered for the rest of the session.
    """
    path = urlparse(url).path.rstrip("/").split("/")
    gid = path[-1] if len(path) >= 2 and path[-2] == "articles" else ""
    if not gid:
        return ""
    if found := _gnews_base64(gid):
        return found
    try:
        with _gnews_slots:
            page = BeautifulSoup(_get(GNEWS_PAGE.format(id=gid)).text, "html.parser")
            node = page.select_one("c-wiz > div[jscontroller][data-n-a-sg]")
            if node is None:
                raise ValueError("no signature on the article page")
            request = ["garturlreq",
                       [["X", "X", ["X", "X"], None, None, 1, 1, "US:en", None, 1, None, None, None, None, None, 0, 1],
                        "X", "X", 1, [1, 1, 1], 1, 1, None, 0, 0, None, 0],
                       gid, int(node["data-n-a-ts"]), node["data-n-a-sg"]]
            body = json.dumps([[["Fbv4je", json.dumps(request), None, "generic"]]])
            response = _session.post(GNEWS_BATCH, data={"f.req": body}, timeout=20,
                                     headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"})
            response.raise_for_status()
        # The answer is ")]}'" then JSON whose first row holds another JSON string: ["garturlres", "<url>", ...]
        payload = json.loads(response.text.split("\n\n", 1)[1])
        found = json.loads(payload[0][2])[1]
    except Exception as e:
        log.info("Could not resolve Google News link %s: %s", url, e)
        return ""
    return found if isinstance(found, str) and found.startswith("http") and not is_gnews(found) else ""


# Page furniture removed before reading an article
NOISE_TAGS = ["script", "style", "noscript", "template", "svg", "img", "picture", "video", "iframe",
              "input", "button", "select", "form", "nav", "footer", "header", "aside"]
NOISE_ROLES = ["navigation", "banner", "contentinfo", "complementary", "search", "menu", "menubar"]
MIN_LINE_CHARS = 40   # shorter lines are mostly menus, bylines, share buttons, tags
MIN_ARTICLE_CHARS = 300


def _paragraph_chars(node):
    """How much real prose a node holds: the text of its <p> of at least MIN_LINE_CHARS."""
    return sum(len(t) for p in node.find_all("p") if len(t := p.get_text(" ", strip=True)) >= MIN_LINE_CHARS)


def _link_list(node):
    """A list whose text is mostly links: a menu, tags, or "related articles"."""
    text = len(node.get_text(" ", strip=True))
    links = sum(len(a.get_text(" ", strip=True)) for a in node.find_all("a"))
    return text and links / text >= 0.8


def article_text(soup):
    """
    The story's text, without the page around it. Most news pages start with
    menus, breaking-news tickers and cookie banners, so the first characters of
    <body> are often not the article at all. Instead:
      1. drop page furniture (NOISE_TAGS, ARIA roles of menus and banners, lists of links);
      2. read the <article>, <main> or articleBody element with the most paragraph
         text, if it holds at least half of the page's (else the whole page);
      3. keep its lines of MIN_LINE_CHARS or more, unless that leaves too little.
    """
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    for tag in soup.select(",".join(f'[role="{r}"]' for r in NOISE_ROLES)):
        tag.decompose()
    for tag in soup.find_all(["ul", "ol"]):
        if not tag.decomposed and _link_list(tag):
            tag.decompose()

    page = soup.body or soup
    candidates = page.find_all(["article", "main"]) + page.select('[itemprop="articleBody"]')
    best = max(candidates, key=_paragraph_chars, default=None)
    if best is None or _paragraph_chars(best) < 0.5 * _paragraph_chars(page):
        best = page

    lines = best.get_text("\n", strip=True).splitlines()
    long_lines = [l for l in lines if len(l) >= MIN_LINE_CHARS]
    return "\n".join(long_lines if sum(map(len, long_lines)) >= MIN_ARTICLE_CHARS else lines)


def add_article_contents(items, max_chars=2_000, workers=8, max_gnews=40, rank=None):
    """
    Download the text of each article in place.

    Google News links are first resolved to the publisher's page, which then
    replaces item.url, so the brief cites the real article. Most stories come from
    Google News, so only `max_gnews` of them are read (the highest `rank(item)`
    first, else in the order given): reading them all would make the full digest
    several times bigger. The others, and links that can't be resolved, stay
    headline-only. max_gnews=0 skips Google News, as before.

    Returns {"gnews_resolved": n, "gnews_failed": n}.
    """
    gnews = [i for i in items if is_gnews(i.url)]
    if rank:
        gnews.sort(key=rank, reverse=True)
    gnews = gnews[:max(max_gnews or 0, 0)]

    def resolve(item):
        real = resolve_gnews_url(item.url)
        if real:
            item.url = real
            set_country(item)  # the publisher's domain is known now
        return bool(real)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        resolved = list(pool.map(resolve, gnews))
    stats = {"gnews_resolved": sum(resolved), "gnews_failed": len(resolved) - sum(resolved)}

    def fetch(item):
        try:
            item.content = article_text(BeautifulSoup(_get(item.url).content, "html.parser"))[:max_chars]
        except Exception as e:
            item.content = ""
            log.info("No content for %s: %s", item.url, e)

    todo = [i for i in items if not is_gnews(i.url)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, todo))
    log.info("Google News links: %(gnews_resolved)d resolved, %(gnews_failed)d not", stats)
    return stats


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

CSV_FIELDS = ["id", "is_new", "first_seen", "published", "source", "publisher", "title", "url",
              "topics", "competitors", "also_in", "also_in_publishers", "lang", "country", "country_basis",
              "edition", "basis", "cluster", "outlets", "original_reports", "unread_reports", "copy_of",
              "summary"]


def export_csv(items, path):
    """
    Write items to CSV for Power BI / Excel. UTF-8 with BOM so accents display
    correctly in Excel; list fields are joined with "; ".
    """
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            row = asdict(item)
            row["id"] = item.id
            for key in ("topics", "competitors", "also_in", "also_in_publishers"):
                row[key] = "; ".join(row[key])
            writer.writerow(row)
    return path


PROMO_CSV_FIELDS = ["id", "is_new", "first_seen", "country", "title", "promo_name", "valid_from", "valid_to",
                    "benefits", "discounts", "coupons", "partner", "audience", "min_order", "max_benefit",
                    "topics", "competitors", "published", "updated", "url", "content"]


def export_promos_csv(items, path):
    """Write promo items with their extracted terms to CSV (UTF-8 with BOM, for Excel / Power BI)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=PROMO_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            if not isinstance(item, PromoItem):
                continue
            row = asdict(item)
            row["id"] = item.id
            for key in ("benefits", "discounts", "coupons", "audience", "topics", "competitors"):
                row[key] = "; ".join(row[key])
            writer.writerow(row)
    return path


def _claims_to_show(refs, ref_of, foreign_claims=None, merge_repeats=True):
    """
    The claims each read article shows in the digest: {ref: [(claim, [refs that also report it])]}, and
    {ref: {earlier ref: n}} for the claims an article repeats from articles listed before it.
    A COPY shows none (its original has them); an article from outside Mexico shows the first `foreign_claims`.
    With embeddings, a claim stating the same fact as one already listed under another article, with the same
    figures, is listed once and credited to both. Claims in an outstanding question are always listed.
    """
    try:
        import embeddings  # imported here: the scraper also runs on its own, without it
    except ImportError:
        embeddings = None

    shown = {}
    for ref, item in refs.items():
        if not item.claims:
            continue
        claims = [] if item.copy_of and item.copy_of in ref_of else item.claims
        if foreign_claims is not None and item.country != "MX":
            claims = claims[:foreign_claims]
        shown[ref] = [(c, []) for c in claims]
    repeated = {}
    flat = [(ref, n, c) for ref, lst in shown.items() for n, (c, _) in enumerate(lst)
            if c.get("claim") and not c.get("conflict")]
    vectors = embeddings.embed([c["claim"] for _, _, c in flat]) if embeddings and merge_repeats and flat else None
    if vectors is None:
        return shown, repeated
    matcher, drop = embeddings.Matcher(embeddings.SAME_CLAIM, same_numbers=True), set()
    for k, (ref, n, claim) in enumerate(flat):
        match = matcher.find(vectors[k], claim["claim"], skip=lambda key: key[0] == ref)
        if match is None:
            matcher.add((ref, n), vectors[k], claim["claim"])
            continue
        home, home_n = match
        shown[home][home_n][1].append(ref)
        drop.add((ref, n))
        repeated.setdefault(ref, {})
        repeated[ref][home] = repeated[ref].get(home, 0) + 1
    shown = {ref: [x for n, x in enumerate(lst) if (ref, n) not in drop] for ref, lst in shown.items()}
    return shown, repeated


def build_digest(items, group_by="topic", with_content=True, similar=None, foreign_claims=None, merge_repeats=True):
    """
    Markdown digest for an LLM prompt. Every item gets a short id like [S12]
    so the model can cite it; pass the returned refs to link_citations() to
    turn the ids back into links.

    group_by: "topic" (an item appears under its first topic) or "source"
    similar: {url: n} from rappi_brief.trim_digest_items, shown as "+n similar headlines"
    foreign_claims: most claims shown per article from outside Mexico, the first (most central) ones; a COPY
    shows none, since its original carries the same claims. None = every claim.
    merge_repeats: list a claim once when several articles state it (with embeddings; see _claims_to_show).
    Returns (markdown, refs) where refs maps "S12" -> Item.
    """
    similar = similar or {}
    groups = {}
    for item in items:
        key = item.source if group_by == "source" else (item.topics[0] if item.topics else "other")
        groups.setdefault(key, []).append(item)
    refs = {f"S{n}": item for n, item in enumerate((i for g in groups.values() for i in g), 1)}
    ref_of = {item.url: ref for ref, item in refs.items()}
    outlet_of = {i.url: i.publisher or i.source for i in items}
    shown, repeated = (_claims_to_show(refs, ref_of, foreign_claims, merge_repeats) if with_content else ({}, {}))

    lines, refs_iter = [], iter(refs)
    for group, group_items in groups.items():
        lines.append(f"## {group}")
        for item in group_items:
            ref = next(refs_iter)
            meta = [item.publisher or item.source, item.published[:10] if item.published else "", country_label(item)]
            tags = []
            if item.topics:
                tags.append("topics: " + ", ".join(item.topics))
            if item.competitors:
                tags.append("competitors: " + ", ".join(item.competitors))
            if with_content and item.cluster and item.outlets > 1:  # one outlet: nothing to say
                tags.append(story_label(item))
            elif item.also_in_publishers:
                tags.append(f"same headline in {len(item.also_in_publishers)} other outlet(s), "
                            "likely copies: not independent confirmation")
            if with_content and item.copy_of:
                original = ref_of.get(item.copy_of)
                source = f"[{original}]" if original else outlet_of.get(item.copy_of, "another outlet")
                tags.append(f"COPY of {source} ({item.copy_similarity:.0%} same text): not an independent source")
            if similar.get(item.url):
                tags.append(f"+{similar[item.url]} similar headlines")
            if with_content and item.basis:
                tags.append(f"based on: {item.basis}")
            for home, n in repeated.get(ref, {}).items():
                tags.append(f"{n} more claim{'s' if n > 1 else ''} listed under [{home}]")
            new = "NEW " if item.is_new else ""
            lines.append(f"- [{ref}] {new}{item.title} ({', '.join(m for m in meta if m)})"
                         + (f" | {' | '.join(tags)}" if tags else ""))
            if with_content and item.claims:
                for claim, also in shown.get(ref, []):
                    lines.append(f"  - {format_claim(claim, item)}"
                                 + (f" (also reported in {''.join(f'[{r}]' for r in also)})" if also else ""))
            elif with_content and (item.content or item.summary):
                lines.append(f"  {item.content or item.summary}".replace("\n", " ")[:2_000])
        lines.append("")
    if with_content:
        lines.extend(_conflict_lines(refs))
    return "\n".join(lines).rstrip() + "\n", refs


def story_label(item):
    """'story K3: 4 outlets, 1 original report (2 not compared)': how many independent sources a story has."""
    outlets = f"{item.outlets} outlet" + ("s" if item.outlets != 1 else "")
    if not item.original_reports:
        return f"story {item.cluster}: {outlets}, texts not compared"
    reports = f"{item.original_reports} original report" + ("s" if item.original_reports != 1 else "")
    unread = f" ({item.unread_reports} not read)" if item.unread_reports else ""
    return f"story {item.cluster}: {outlets}, {reports}{unread}"


def country_label(item):
    """The country as the digest shows it: a bare code when it comes from the story or the outlet, "MX?" otherwise."""
    if item.country_verified:
        return item.country
    if item.edition:
        return f"{item.edition}?"  # unverified: only the Google News edition that found it (explained in the prompt)
    return ""


def _who(claim, item):
    said_by = (claim.get("said_by") or "").strip()
    kind = claim.get("said_by_type") or ""
    if not said_by or kind == "reporter":
        return f"reported by {said_by or item.publisher or item.source}"
    return f"{said_by} ({kind}) says" if kind else f"{said_by} says"


def format_claim(claim, item):
    """One claim of the ledger as a digest line: 'Rappi (company) says: ... [12,750 pesos; 2026-11] (see N1)'."""
    extra = [x for x in (claim.get("number"), claim.get("event_date")) if x]
    text = f"{_who(claim, item)}: {claim.get('claim', '').strip()}"
    if extra:
        text += f" [{'; '.join(extra)}]"
    if conflict := claim.get("conflict"):
        text += f" (see {conflict['id']})"
    return text


def _conflict_lines(refs):
    """
    The 'Outstanding questions' section: claims about the same thing that disagree,
    as research.find_contradictions() grouped them. Left for the reader to resolve,
    not for the brief model to pick a winner.
    """
    groups = {}
    for ref, item in refs.items():
        for claim in item.claims:
            if conflict := claim.get("conflict"):
                groups.setdefault(conflict["id"], (conflict, []))[1].append((ref, item, claim))
    lines = []
    for cid, (conflict, rows) in sorted(groups.items(), key=lambda g: int(re.sub(r"\D", "", g[0]) or 0)):
        if len({ref for ref, _, _ in rows}) < 2:
            continue  # the other side of the disagreement didn't make it into this digest
        lines.append(f"- {cid} {conflict.get('what', '')}: {conflict.get('kind', 'conflict')}"
                     + (f" ({conflict['note']})" if conflict.get("note") else ""))
        for ref, item, claim in rows:
            figure = "; ".join(x for x in (claim.get("number"), claim.get("event_date")) if x)
            lines.append(f"  - [{ref}] {_who(claim, item)}: {figure or claim.get('claim', '')}")
    if not lines:
        return []
    return ["## Outstanding questions: figures and dates that disagree",
            "Sources give different figures or dates for the same thing, or credit one figure to different parties.",
            "Report both sides with who says each. Do not pick one.",
            "", *lines, ""]


MAX_SOURCES = 3  # links shown per point: the primary sources only (see primary_sources)


def primary_sources(items, limit=MAX_SOURCES):
    """
    The `limit` items that best stand for a point's sources: original reports before
    copies, one per original report (research.find_original_reports sets origin),
    articles that were read before bare headlines, then the earliest first, so the
    outlet that broke the story leads. limit=None keeps them all, in the order cited.
    """
    if limit is None or len(items) <= limit:
        return items
    order = {id(item): n for n, item in enumerate(items)}
    ranked = sorted(items, key=lambda i: (bool(i.copy_of), not (i.claims or i.content),
                                          i.date.timestamp() if i.date else float("inf"), order[id(i)]))
    kept, origins = [], set()
    for item in ranked:
        if item.origin and item.origin in origins:
            continue  # another outlet with the same text is already shown
        origins.add(item.origin or id(item))
        kept.append(item)
    kept = kept[:limit] if len(kept) >= limit else (kept + [i for i in ranked if i not in kept])[:limit]
    return sorted(kept, key=lambda i: order[id(i)])


def link_citations(text, refs, max_named=1, max_sources=MAX_SOURCES):
    """
    Replace [S12] ids in LLM output with Markdown links. A point that cites up to
    `max_named` items (by default, a single one) names it after the publisher and
    the item's publication date:
        ([El Financiero, Dec 3](url))

    A point that cites more gets numbered links only, in the order cited
    (hovering a number shows its publisher and date):
        ([1](url "El Financiero, Dec 3") [2](url "Expansión, Dec 2") [3](url "Milenio, Dec 1"))

    max_named=None names every source, however many. A point citing more than
    `max_sources` items links only its primary ones (primary_sources); the brief's
    scoring still sees every id the model cited.
    """
    def name(item):
        label = item.publisher or item.source
        if item.date:
            label += f", {item.date:%b} {item.date.day}"
        return label

    def link(match):
        ids = list(dict.fromkeys(re.findall(r"S\d+", match.group(0))))  # in order, without repeats
        found = primary_sources([refs[i] for i in ids if i in refs], max_sources)
        unknown = "".join(f"[{i}]" for i in ids if i not in refs)  # left as they are: evaluate() counts them
        if not found:
            return unknown
        if max_named is None or len(found) <= max_named:
            return "(" + "; ".join(f"[{name(item)}]({item.url})" for item in found) + ")" + unknown
        numbered = " ".join(
            f'[{n}]({item.url} "{name(item).replace(chr(34), chr(39))}")' for n, item in enumerate(found, 1)
        )
        return f"({numbered})" + unknown

    # a run of ids cited together: [S3][S12], [S3], [S12] or [S3, S12]
    return re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\](?:[ ,;]*\[S\d+(?:\s*,\s*S\d+)*\])*", link, text)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Collect Rappi news for DiDi Mexico market intelligence")
    parser.add_argument("--days", type=int, default=14, help="maximum age of items in days")
    parser.add_argument("--new", action="store_true", help="only show items not seen in earlier runs")
    parser.add_argument("--csv", help="write the items to this CSV file")
    parser.add_argument("--no-history", action="store_true", help="don't read or write the SQLite history")
    parser.add_argument("--list-sources", action="store_true", help="list the source registry and exit")
    parser.add_argument("--promos", action="store_true",
                        help="show the promotions in force now (promos.rappi.com) instead of the news")
    parser.add_argument("--countries", default="MX", help="promo countries for --promos, e.g. MX,CO (or ALL)")
    parser.add_argument("--promos-csv", help="with --promos: write the promotions and their terms to this CSV")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if args.list_sources:
        for s in SOURCES:
            print(f"{'on ' if s.enabled else 'off'}  {s.kind:6}  {s.name:22} {s.site or s.url or s.query}")
        sys.exit()

    if args.promos:
        countries = None if args.countries.upper() == "ALL" else tuple(args.countries.upper().split(","))
        result = collect_promos(countries, db_path=None if args.no_history else DEFAULT_DB)
        items = result.new_items if args.new else result.items
        print(f"{len(items)} promotions in force or upcoming" + (f"  ERRORS: {result.errors}" if result.errors else ""))
        if args.promos_csv:
            print(f"Wrote {len(items)} promotions to {export_promos_csv(items, args.promos_csv)}")
        print()
        for p in items:
            print(f"- {'NEW ' if p.is_new else ''}{p.title}\n  {p.summary}\n  {p.url}")
        sys.exit()

    result = collect(max_age_days=args.days, db_path=None if args.no_history else DEFAULT_DB)
    print(result.summary(), "\n")
    items = result.new_items if args.new else result.items
    if args.csv:
        print(f"Wrote {len(items)} items to {export_csv(items, args.csv)}\n")
    print(build_digest(items, with_content=False)[0])
