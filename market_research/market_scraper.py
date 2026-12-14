"""
One market-intelligence collector for DiDi Mexico, covering Uber, DiDi and Rappi.


  * One source registry. Shared outlets are fetched ONCE with a combined query
    ((Uber ...) OR (DiDi ...) OR (Rappi ...)); only the searches and feeds that are
    specific to one company (DiDi Card, Rappi Turbo, Uber's newsroom, ...) stay separate.
  * Every item gets `companies`: which of the three it concerns (from its keywords
    and, for company-only feeds, from the source). A story naming several is kept once.
  * One topic taxonomy (pricing, regulation, couriers, fintech, quick commerce, ...)
    for all three, so topic counts compare across companies.
  * One SQLite history (market_intel.db),
  * Rappi's promotions and their terms & conditions (promos.rappi.com) as before.

Quick start:
    from market_scraper import collect, collect_promos, export_csv, build_digest
    result = collect(max_age_days=14)                 # all three companies
    result = collect(companies=("didi",))             # one company: only its queries run
    export_csv(result.items, "market_intel.csv")
    digest, refs = build_digest(result.new_items, group_by="company")
    promos = collect_promos()                         # Rappi promotions in force

Command line:
    python market_scraper.py --days 14 --new --csv market_intel.csv
    python market_scraper.py --companies didi,uber --list-sources
    python market_scraper.py --promos --promos-csv rappi_promos.csv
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
import re
import sqlite3
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger("market_intel")

HERE = Path(__file__).parent
DEFAULT_DB = HERE / "market_intel.db"
LEGACY_DBS = [HERE / f"{c}_intel.db" for c in ("uber", "didi", "rappi")]

# Browser-like headers (uber.com returns 406 without Accept)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-MX,es;q=0.9,en;q=0.8",
}


def _strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# ---------------------------------------------------------------------------
# Companies tracked
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Company:
    key: str
    label: str
    keyword: re.Pattern          # the company or one of its products is named
    query_es: str                # Google News query, Spanish editions
    query_en: str                # Google News query, English editions
    noise: re.Pattern | None = None  # titles where the keyword means something else


COMPANIES: dict[str, Company] = {
    "didi": Company(
        "didi", "DiDi",
        # \b keeps "Didier" out; the products ("DiDi Food", "DiDi Card", ...) all start with "DiDi".
        keyword=re.compile(r"\b(didi|didichuxing|xiaoju)\b", re.IGNORECASE),
        query_es='DiDi OR "DiDi Food" OR "DiDi Card"',
        # In English a bare "Didi" mostly finds Indian politics and music: name the company.
        query_en='"DiDi Global" OR "Didi Chuxing" OR "DiDi Food" OR "DiDi ride-hailing" OR "DiDi Mexico"',
        # "Didi" is also a first name, a nickname (Mamata Banerjee), a rapper and a place name.
        noise=re.compile(
            r"\bdidi[\s-]+(?:b|gregorius|hamann|conn|wong|benami|mahlangu|taylor|lazarus|o'?neil|huberman|romero)\b"
            r"|\b(?:actress|actor|singer|cantante|actriz|futbolista|beisbolista|mp|police|lata|lakhpati)\s+didi\b"
            r"|mamata|banerjee|\btmc\b|\bbjp\b|trinamool|lok sabha|rajya sabha|bengal|delimitation|didgori|maldiv",
            re.IGNORECASE),
    ),
    "uber": Company(
        "uber", "Uber",
        # Cornershop: bought by Uber and folded into Uber grocery in Mexico.
        keyword=re.compile(r"\b(uber|uber\s*eats|cornershop|postmates)\b", re.IGNORECASE),
        query_es='Uber OR "Uber Eats"',
        query_en="Uber",
    ),
    "rappi": Company(
        "rappi", "Rappi",
        keyword=re.compile(r"\b(rappi|rappipay|rappicard|rappitenderos?|rappimall)\b", re.IGNORECASE),
        query_es="Rappi OR RappiPay OR RappiCard",
        query_en="Rappi",
    ),
}
LABELS = {k: c.label for k, c in COMPANIES.items()}

# Other players flagged when a story names them (the three tracked companies go in `companies`).
# "Beat" is left out: it left Latin America in 2022 and matches "beat estimates".
OTHERS_RE = re.compile(
    r"\b(cabify|indrive|doordash|ifood|pedidos\s*ya|bolt|jokr|mercado\s*(?:libre|pago)|nubank|stori|klar"
    r"|oxxo\s*premia|spin\s*by\s*oxxo)\b",
    re.IGNORECASE,
)

# Topic -> regex (Spanish + English), one taxonomy for all three companies.
# Matched on accent-stripped, lower-case text, so write patterns without accents.
TOPICS = {
    "pricing_promos": r"tarifa|precio|descuento|promocion|cupon|suscripcion|comision|envio gratis|costo de envio"
                      r"|uber one|didi club|pon tu precio|rappi prime|pricing|price|fare|discount|promo|fee"
                      r"|subscription|free delivery",
    "regulation_legal": r"regulaci|regular\b|\bley\b|reforma|imss|plataformas digitales|impuesto|\bsat\b"
                        r"|autorizaci|permiso|sancion|semovi|profeco|congreso|senado|legisla|cofece|antimonopolio"
                        r"|sin autorizacion|retendra|demanda|juez|tribunal|suprema corte|condusef|cnbv"
                        r"|\bsic\b|superintendencia"
                        r"|regulat|\blaw\b|legislat|court|lawsuit|antitrust|\btax|ban\b",
    "drivers_couriers": r"repartidor|rappitendero|domiciliario|conductor|chofer|socio|trabajador|motociclista"
                        r"|seguridad social|paro|protesta|huelga|driver|courier|gig worker|earnings guarantee"
                        r"|strike",
    "food_delivery": r"\beats\b|didi food|\bfood\b|delivery|entrega|domicilio|comida|restaurante|pedido"
                     r"|dark kitchen|cocina oculta|postmates|drone|restaurant",
    "quick_commerce": r"\bturbo\b|dark store|tienda oscura|supermercado|despensa|farmacia|cornershop"
                      r"|retail|grocery|quick commerce|q-commerce|ultra ?rapid",
    "mobility": r"viaje|movilidad|taxi|\bmoto\b|didi moto|\brides?\b|ride-hailing|aeropuerto|airport|robotaxi"
                r"|autonom|self-driving|driverless|waymo|vehiculo electrico|\bev\b|uber x\b",
    "fintech": r"didi card|didi prestamos|didi cuenta|didi pay|didi ahorro|rappipay|rappicard|rappi pay"
               r"|rappi card|paga despues|prestamo|credito|tarjeta|banco|bancari|fintech|sofipo|billetera"
               r"|wallet|lending|loan|credit card|payments?",
    "financials": r"ingreso|ganancia|utilidad|rentab|resultados|trimestr|\baccion(es)?\b|ronda|financiamiento"
                  r"|levanta|valuacion|valoracion|unicornio|\bipo\b|oferta publica|salida a bolsa"
                  r"|revenue|earnings|quarter|profit|loss|guidance|stock|shares|10-q|10-k|8-k|bookings"
                  r"|ebitda|gmv|listing|hong kong|nyse|\badr\b|valuation|funding|raise[sd]?|investor|round",
    "china_parent": r"china|chino|beijing|pekin|didi global|didi chuxing|chuxing|xiaoju|\bcac\b"
                    r"|ciberseguridad|cybersecurity|cheng wei|jean liu|tencent",
    "expansion_product": r"lanza|nueva funcion|expansion|ciudad|llega a|launch|new feature|expan|partnership"
                         r"|alianza|acuerdo|adquisi|acquisi|deal|inteligencia artificial|\bia\b|\bai\b",
    "leadership_org": r"despid|recorte|layoff|cofundador|co-founder|\bceo\b|director|nombra|nombramiento"
                      r"|simon borrero|sebastian mejia|juan pablo ortega|dara khosrowshahi|reestructura|restructur",
    "competition": r"compet|rival|cuota de mercado|participacion de mercado|market share|frente a\b|\bvs\b",
    "safety_incidents": r"seguridad|asalto|\brobo|asesina|homicidio|secuestr|desaparec|feminicidio|acoso"
                        r"|denuncia|accidente|choque|multa|fraude|hackeo|filtracion"
                        r"|safety|assault|murder|kill|shooting|\bshot\b|charged|robbery|kidnap|crash|harass"
                        r"|fraud|breach|\bfine[sd]?\b",
}
TOPIC_RES = {k: re.compile(v, re.IGNORECASE) for k, v in TOPICS.items()}


def companies_in(text):
    """Keys of the tracked companies a text names, minus false hits (people named Didi, ...)."""
    found = []
    for key, c in COMPANIES.items():
        if c.keyword.search(text) and not (c.noise and c.noise.search(text)):
            found.append(key)
    return found


# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------


@dataclass
class Source:
    name: str
    kind: str                    # "gnews" | "rss" | "html" | "promos"
    url: str = ""                # for rss / html / promos
    site: str = ""               # for gnews: restrict to a domain
    query: str = ""              # for gnews; empty = the chosen companies' queries, OR-ed
    lang: str = "es-419"         # gnews language
    country: str = "MX"          # gnews edition
    companies: tuple = ()        # companies the source is about; () = shared outlet, all of them
    article_pattern: str = ""    # for html: regex the link path must match
    title_pattern: str = ""      # optional regex the title must match
    require_keyword: bool = True # False for feeds that are already about one company
    enabled: bool = True


def _gn(name, site="", lang="es-419", country="MX", query="", companies=(), enabled=True):
    return Source(name, "gnews", site=site, lang=lang, country=country, query=query,
                  companies=companies, enabled=enabled)


def _promos(code, slug, lang="es", enabled=False):
    return Source(f"promos_{code.lower()}", "promos", url=f"https://promos.rappi.com/{slug}", country=code,
                  lang=lang, companies=("rappi",), require_keyword=False, enabled=enabled)


# Registry order decides which source "owns" a story found by several.
SOURCES: list[Source] = [
    # --- Broad Mexico searches, one per company (a combined one would hit Google News' 100-item cap)
    _gn("gnews_mx_didi", query='DiDi OR "DiDi Food" OR "DiDi Card"', companies=("didi",)),
    _gn("gnews_mx_uber", query='Uber OR "Uber Eats"', companies=("uber",)),
    _gn("gnews_mx_rappi", query="Rappi OR RappiPay OR RappiCard", companies=("rappi",)),
    # --- Cross-company searches (were run once per scraper) ----------------
    _gn("gnews_mx_head_to_head", query='(DiDi OR "DiDi Food") (Uber OR "Uber Eats" OR Rappi) M\u00e9xico'),
    _gn("gnews_mx_regulation", query='(DiDi OR Uber OR Rappi) ("plataformas digitales" OR repartidores '
                                     'OR conductores) reforma'),
    # --- Company-specific searches ------------------------------------------
    _gn("gnews_mx_didi_fintech", query='"DiDi Card" OR "DiDi Pr\u00e9stamos" OR "DiDi Cuenta" OR "DiDi Pay"',
        companies=("didi",)),
    _gn("gnews_mx_didi_food", query='"DiDi Food"', companies=("didi",)),
    _gn("gnews_mx_rappi_fintech", query='RappiCard OR RappiPay OR "Rappi" tarjeta M\u00e9xico', companies=("rappi",)),
    _gn("gnews_mx_rappi_turbo", query='"Rappi Turbo" OR "Turbo de Rappi"', companies=("rappi",)),
    _gn("gnews_co_rappi", country="CO", query="Rappi OR RappiPay OR RappiCard", companies=("rappi",)),
    # --- Global English editions ---------------------------------------------
    _gn("gnews_global", lang="en-US", country="US"),
    # --- Mexican business press: one combined query per outlet --------------
    _gn("el_financiero", site="elfinanciero.com.mx"),
    _gn("el_economista", site="eleconomista.com.mx"),
    _gn("expansion", site="expansion.mx"),
    _gn("forbes_mx", site="forbes.com.mx"),
    _gn("el_universal", site="eluniversal.com.mx"),
    _gn("milenio", site="milenio.com"),
    _gn("xataka_mx", site="xataka.com.mx"),
    _gn("bloomberg_linea", site="bloomberglinea.com"),
    # --- Colombian business press (Rappi's home market) ---------------------
    _gn("la_republica", site="larepublica.co", country="CO", companies=("rappi",)),
    _gn("portafolio", site="portafolio.co", country="CO", companies=("rappi",)),
    _gn("valora_analitik", site="valoraanalitik.com", country="CO", companies=("rappi",)),
    _gn("el_tiempo", site="eltiempo.com", country="CO", companies=("rappi",)),
    # --- Global finance / tech ----------------------------------------------
    _gn("bloomberg", site="bloomberg.com", lang="en-US", country="US"),
    _gn("reuters", site="reuters.com", lang="en-US", country="US"),
    _gn("rest_of_world", site="restofworld.org", lang="en-US", country="US"),
    _gn("cnbc", site="cnbc.com", lang="en-US", country="US", companies=("uber", "didi")),
    _gn("financial_times", site="ft.com", lang="en-US", country="US", companies=("rappi",)),
    _gn("scmp", site="scmp.com", lang="en-US", country="US", companies=("didi",)),
    _gn("caixin", site="caixinglobal.com", lang="en-US", country="US", companies=("didi",)),
    _gn("contxto", site="contxto.com", companies=("rappi",)),
    _gn("latam_list", site="latamlist.com", lang="en-US", country="US", companies=("rappi",)),
    Source("techcrunch_uber", "rss", url="https://techcrunch.com/tag/uber/feed/",
           companies=("uber",), require_keyword=False),
    Source("techcrunch_uber_eats", "rss", url="https://techcrunch.com/tag/uber-eats/feed/",
           companies=("uber",), require_keyword=False),
    Source("techcrunch_didi", "rss", url="https://techcrunch.com/tag/didi/feed/",
           companies=("didi",), require_keyword=False),
    Source("techcrunch_didi_chuxing", "rss", url="https://techcrunch.com/tag/didi-chuxing/feed/",
           companies=("didi",), require_keyword=False),
    Source("techcrunch_rappi", "rss", url="https://techcrunch.com/tag/rappi/feed/",
           companies=("rappi",), require_keyword=False),
    Source("the_verge_uber", "rss", url="https://www.theverge.com/rss/uber/index.xml",
           companies=("uber",), require_keyword=False),
    Source("yahoo_finance_uber", "rss", url="https://feeds.finance.yahoo.com/rss/2.0/headline?s=UBER&region=US&lang=en-US",
           companies=("uber",)),
    # --- Trade press ---------------------------------------------------------
    _gn("trade_press_us", lang="en-US", country="US", companies=("uber",), query=(
        '"Uber Eats" (site:restaurantdive.com OR site:nrn.com OR site:pymnts.com '
        "OR site:modernretail.co OR site:grocerydive.com)")),
    _gn("trade_press_mx", query=(
        "(DiDi OR Uber OR Rappi) (site:merca20.com OR site:mundoejecutivo.com.mx OR site:elempresario.mx "
        "OR site:pymempresario.com OR site:entrepreneur.com)")),
    # --- Official / primary --------------------------------------------------
    Source("uber_newsroom_mx", "html", url="https://www.uber.com/mx/es/newsroom/", companies=("uber",),
           article_pattern=r"/newsroom/(?!media-assets|feed)[a-z0-9-]+/?$", require_keyword=False),
    Source("uber_newsroom_us", "html", url="https://www.uber.com/us/en/newsroom/", companies=("uber",),
           article_pattern=r"/newsroom/(?!media-assets|feed)[a-z0-9-]+/?$", require_keyword=False),
    Source("uber_blog_us", "html", url="https://www.uber.com/us/en/blog/", companies=("uber",),
           article_pattern=r"^/us/en/blog/(?!(?:advertising|business|community-support|deliver|drive|earn|eat"
                           r"|engineering|freight|health|higher-education|merchants|ride|safety|transit)/?$)"
                           r"[a-z0-9-]+/?$",
           require_keyword=False),
    # DiDi Mexico's newsroom: off, its listing shows undated COVID-era posts.
    Source("didi_newsroom_mx", "html", url="https://web.didiglobal.com/mx/newsroom/", companies=("didi",),
           article_pattern=r"^/mx/newsroom/[a-z0-9-]+/?$", require_keyword=False, enabled=False),
    # No Rappi newsroom: rappi.com/newsroom redirects to the delivery storefront.
    Source("infoq_uber", "html", url="https://www.infoq.com/uber/", companies=("uber",),
           article_pattern=r"/(news|articles|presentations|podcasts)/[^/]+"),
    Source("lavx_uber", "html", url="https://news.lavx.hu/?s=uber", companies=("uber",), article_pattern=r"/article/"),
    Source("yahoo_finance_es_uber", "html", url="https://es.finance.yahoo.com/quote/UBER/news/", companies=("uber",),
           article_pattern=r"/noticias/[^/]+\.html"),
    # --- Rappi promotions: terms & conditions (primary source) --------------
    _promos("MX", "mexico", enabled=True),
    _promos("CO", "colombia"), _promos("AR", "argentina"), _promos("BR", "brasil", lang="pt"),
    _promos("CL", "chile"), _promos("PE", "peru"), _promos("EC", "ecuador"), _promos("UY", "uruguay"),
    _promos("CR", "costa-rica"),
    # --- Other Latin American markets (off by default: Mexico focus) --------
    _gn("gnews_br", lang="pt-BR", country="BR", enabled=False,
        query='Uber OR DiDi OR "99Food" OR "app 99" OR Rappi'),
    _gn("gnews_co", country="CO", enabled=False),
    _gn("gnews_cl", country="CL", enabled=False),
    _gn("gnews_pe", country="PE", enabled=False),
    _gn("gnews_ar", country="AR", enabled=False),
    _gn("gnews_cr", country="CR", enabled=False),
    _gn("gnews_ec", country="EC", enabled=False),
    # --- Driver / courier sentiment (Reddit often blocks bots: off) ---------
    Source("reddit_uberdrivers", "rss", url="https://www.reddit.com/r/uberdrivers/.rss",
           companies=("uber",), require_keyword=False, enabled=False),
    Source("reddit_rappi", "rss", url="https://www.reddit.com/search.rss?q=rappi&sort=new",
           companies=("rappi",), enabled=False),
]


# Coupon-aggregator posts ("Cupon Rappi: hasta 50%...", "Codigo Promocional Uber Eats: $100 Menos"),
# from any outlet: vague, empty offers. Matched on the accent-stripped, lower-case headline.
# Rappi's own promotion T&C (promos sources) are kept: those are real terms.
COUPON_TITLE_RE = re.compile(
    r"\bcupon(es)?\b|\bcodigos? (promocional(es)?|de descuento)\b|\bpromo ?codes?\b|\bcoupons?\b")


def get_source(name):
    return next(s for s in SOURCES if s.name == name)


def serves(src, companies):
    """The chosen companies a source covers (empty: skip the source)."""
    return tuple(c for c in companies if not src.companies or c in src.companies)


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
    summary: str = ""
    lang: str = ""
    country: str = ""
    companies: list[str] = field(default_factory=list)    # tracked companies concerned: didi, uber, rappi
    topics: list[str] = field(default_factory=list)
    competitors: list[str] = field(default_factory=list)  # other players named: cabify, ifood, ...
    also_in: list[str] = field(default_factory=list)      # other sources carrying the same story
    content: str = ""            # article text, filled by add_article_contents()
    is_new: bool = True          # not seen in a previous run (SQLite history)
    first_seen: str = ""

    @property
    def key(self):
        return _normalise_title(self.title)

    @property
    def id(self):
        return hashlib.sha1(self.key.encode("utf-8")).hexdigest()[:16]

    @property
    def date(self):
        return datetime.fromisoformat(self.published) if self.published else None


@dataclass
class PromoItem(Item):
    """A Rappi promotion, from its terms & conditions page."""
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
        # Many T&C share near-identical titles ("Envio Gratis", "Cupon"): the URL is
        # unique, and as a single token it is never "similar" to another key.
        return self.url

    @property
    def is_active(self):
        today = datetime.now(timezone.utc).date().isoformat()
        return (not self.valid_from or self.valid_from <= today) and (not self.valid_to or self.valid_to >= today)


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
    re.compile(rf"(?P<d>\d{{1,2}}) de (?P<m>{_MONTH_RX}) de (?P<y>20\d\d)", re.IGNORECASE),  # 13 de enero de 2026
    re.compile(rf"(?P<m>{_MONTH_RX}) (?P<d>\d{{1,2}}), (?P<y>20\d\d)", re.IGNORECASE),       # January 13, 2026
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

GNEWS_CAP = 100  # Google News RSS returns at most this many items per query


def _query_for(src, companies):
    """The source's own query, or the chosen companies' queries OR-ed together."""
    if src.query:
        return src.query
    english = src.lang.startswith("en")
    parts = [COMPANIES[c].query_en if english else COMPANIES[c].query_es for c in serves(src, companies)]
    return parts[0] if len(parts) == 1 else " OR ".join(f"({p})" for p in parts)


def _gnews_url(src, companies, max_age_days):
    query = _query_for(src, companies)
    query = f"({query}) site:{src.site}" if src.site else query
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
    country = src.country if src.kind == "gnews" else ""
    items = []
    for node in root.iter("item"):
        title = (node.findtext("title") or "").strip()
        publisher = (node.findtext("source") or "").strip()
        if publisher:
            title = title.removesuffix(f" - {publisher}")  # Google News appends the outlet
        date = _parse_date(node.findtext("pubDate"))
        summary = "" if src.kind == "gnews" else _html_to_text(node.findtext("description"))
        items.append(Item(
            source=src.name, title=title, url=_clean_link((node.findtext("link") or "").strip()),
            published=date.isoformat() if date else "", publisher=publisher,
            summary=summary[:500], lang=lang, country=country,
        ))
    for node in root.iter(f"{atom}entry"):
        link = node.find(f"{atom}link")
        date = _parse_date(node.findtext(f"{atom}published") or node.findtext(f"{atom}updated"))
        items.append(Item(
            source=src.name, title=(node.findtext(f"{atom}title") or "").strip(),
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
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL)  # og:title on uber.com is often just "Uber"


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
    """Listing titles that are a bare word ("Uber") or cut off ("La colaboraci\u00f3n que...")."""
    return len(title.split()) < 3 or title.endswith(("...", "\u2026"))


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
            item = by_url[href] = Item(source=src.name, title=title, url=href)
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


def fetch_source(src, max_age_days=None, companies=tuple(COMPANIES)):
    """Fetch one source and return its raw Items (no filtering)."""
    if src.kind == "gnews":
        items = _parse_feed(_get(_gnews_url(src, companies, max_age_days)).content, src)
        served = serves(src, companies)
        if len(items) >= GNEWS_CAP and not src.query and len(served) > 1:
            # One combined query is one request, but past Google News' cap the busiest
            # company (usually Uber) crowds out the others: query each company instead.
            log.info("%s hit the %d-item cap: querying %s separately", src.name, GNEWS_CAP, ", ".join(served))
            items = [i for c in served for i in fetch_source(src, max_age_days, (c,))]
        elif len(items) >= GNEWS_CAP:
            log.info("%s returned %d items, Google News' cap: older stories may be missing", src.name, len(items))
        return items
    if src.kind == "rss":
        return _parse_feed(_get(src.url).content, src)
    if src.kind == "html":
        return _fetch_html(src)
    if src.kind == "promos":
        return _fetch_promos(src)
    raise ValueError(f"Unknown source kind: {src.kind}")


# ---------------------------------------------------------------------------
# Rappi promotions: terms & conditions on promos.rappi.com
# ---------------------------------------------------------------------------
# Each country page is a Squarespace events calendar where every "event" is
# one promotion: start / end date = validity window, body = the legal T&C.
# Its JSON view (?format=json) lists every promo active in the current month.

_TC_PREFIX_RE = re.compile(
    r"^\s*(?:bases legales:?\s*)?t[\u00e9e]rminos\s*(?:y|&|e)\s*condi[c\u00e7](?:iones|[\u00f5o]es)"
    r"(?:\s+(?:de la promoci[o\u00f3]n|generales|del?)\b)?\s*[-\u2013\u2014:]*\s*", re.IGNORECASE)
_QUOTES = "\u201c\u201d\"\u00ab\u00bb'\u2018\u2019"

_PROMO_NAME_RE = re.compile(
    r"(?:promoci[o\u00f3]n|campa[\u00f1n]a|din[a\u00e1]mica|concurso|promo[c\u00e7][a\u00e3]o)\s+(?:denominada|denominado|llamada)\s+"
    r"[\u201c\"\u00ab]\s*(.+?)\s*[\u201d\"\u00bb]", re.IGNORECASE)
_COUPON_RES = [
    re.compile(r"c[o\u00f3]digo[^\u201c\"]{0,40}[\u201c\"]\s*([A-Z0-9][A-Z0-9_-]{2,30})\s*[\u201d\"]"),
    re.compile(r"cup[o\u00f3]n:?\s*[\u201c\"]?([A-Z0-9][A-Z0-9_-]{3,30})\b"),
]
_PERCENT_RE = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*%")
_PARTNER_RES = [
    re.compile(r"\by por\s+(.{3,90}?),?\s*\(en adelante,?\s*[\u201c\"]Aliado", re.IGNORECASE),
    re.compile(r"[\u201c\"]Aliado Comercial[\u201d\"]\)?,?\s*(?:es|ser[a\u00e1])?\s*(.{3,60}?)[,.;]", re.IGNORECASE),
    re.compile(r"patrocinad[ao] por\s+(.{3,60}?)[,.;(]", re.IGNORECASE),
]
_MIN_ORDER_RE = re.compile(
    r"(?:monto\s+)?m[i\u00ed]nimo\s+de\s+compra\s+(?:de\s+)?(?:\$\s*)?([\d.,]+\s*(?:pesos|MXN|COP|M\.N\.)?)", re.IGNORECASE)
_MAX_BENEFIT_RE = re.compile(
    r"(?:no podr[a\u00e1] ser superior a|tope (?:m[a\u00e1]ximo )?de|hasta un m[a\u00e1]ximo de)\s+\$?\s*([\d.,]+)"
    r"(?:\s*\([^)]*\))?\s*(Cr[e\u00e9]ditos(?: de Rappi)?|pesos|MXN|COP)?", re.IGNORECASE)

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
    title = _TC_PREFIX_RE.sub("", title).strip().strip(_QUOTES + " \u2013-").strip()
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
    # (it mentions Rappi Pro and Creditos as boilerplate, so membership is skipped there)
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
        parts.append("Cup\u00f3n: " + ", ".join(p.coupons))
    if p.partner:
        parts.append(f"Aliado: {p.partner}")
    if p.audience:
        parts.append("Para: " + ", ".join(p.audience))
    if p.min_order:
        parts.append(f"M\u00ednimo: {p.min_order}")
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
            # Generic titles ("Cupon", "Envio Gratis") -> use the name from the legal text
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


# ---------------------------------------------------------------------------
# Filtering, tagging, de-duplication
# ---------------------------------------------------------------------------


def _tag(item, src):
    """Set companies, topics and other players. Returns the companies named in the title / URL."""
    headline = f"{item.title} {urlparse(item.url).path}"
    named = companies_in(headline)
    item.companies = sorted(set(named) | set(src.companies if not src.require_keyword else ())
                            | set(companies_in(item.summary)))
    text = _strip_accents(f"{item.title} {item.summary}").lower()
    item.topics = [topic for topic, rx in TOPIC_RES.items() if rx.search(text)]
    if src.kind == "promos":  # own digest group, ahead of the regex topics
        item.topics = ["promos_tc"] + item.topics
    item.competitors = sorted({re.sub(r"\s+", "", m.lower()) for m in OTHERS_RE.findall(text)})
    return named


def _is_coupon_post(item, src):
    """A coupon-aggregator headline (see COUPON_TITLE_RE); Rappi's own T&C don't count."""
    return src.kind != "promos" and bool(COUPON_TITLE_RE.search(_strip_accents(item.title).lower()))


def _keep(item, src, named, companies, cutoff):
    if not item.title or not item.url:
        return False
    if _is_coupon_post(item, src):
        return False
    if src.title_pattern and not re.search(src.title_pattern, item.title):
        return False
    if src.require_keyword and not set(named) & set(companies):
        return False  # doesn't name any of the chosen companies (or only a person named Didi)
    if not set(item.companies) & set(companies):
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


def deduplicate(items):
    """
    Drop the same story carried by several sources. The first occurrence wins
    (sources earlier in the registry have priority); the others are recorded in
    `also_in` (a rough signal of how widely a story is covered) and their
    companies are merged into the copy kept.
    """
    kept, by_key, by_url = [], {}, {}
    for item in items:
        match = by_key.get(item.key) or by_url.get(item.url)
        if match is None and not isinstance(item, PromoItem):
            match = next((k for k in kept if not isinstance(k, PromoItem) and _similar(k.key, item.key)), None)
        if match is not None:
            for s in [item.source, *item.also_in]:
                if s != match.source and s not in match.also_in:
                    match.also_in.append(s)
            match.companies = sorted(set(match.companies) | set(item.companies))
            continue
        kept.append(item)
        by_key[item.key] = item
        by_url[item.url] = item
    return kept


# ---------------------------------------------------------------------------
# SQLite history
# ---------------------------------------------------------------------------

_SCHEMA = """CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY, first_seen TEXT, source TEXT, title TEXT, url TEXT, published TEXT,
    publisher TEXT, companies TEXT, topics TEXT, competitors TEXT)"""


def _open_history(db_path):
    """Open the history, creating it from the old per-company databases the first time."""
    fresh = not Path(db_path).exists()
    db = sqlite3.connect(db_path)
    db.execute(_SCHEMA)
    if fresh and Path(db_path).resolve() == DEFAULT_DB.resolve():
        for old, company in ((p, p.name.split("_")[0]) for p in LEGACY_DBS if p.exists()):
            # ids are the same hash of the normalised title, so a story already seen stays "not new"
            db.execute("ATTACH DATABASE ? AS old", (str(old),))
            db.execute(
                """INSERT INTO items SELECT id, first_seen, source, title, url, published, publisher, ?, topics, ''
                   FROM old.items WHERE true
                   ON CONFLICT(id) DO UPDATE SET companies = companies || '; ' || excluded.companies,
                       first_seen = min(first_seen, excluded.first_seen)""",
                (company,),
            )
            db.commit()
            db.execute("DETACH DATABASE old")
            log.info("Imported the history of %s", old.name)
    return db


def _mark_history(items, db_path):
    """Set is_new / first_seen from the history database and record new items."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    db = _open_history(db_path)
    try:
        with db:
            known = dict(db.execute("SELECT id, first_seen FROM items"))
            for item in items:
                if item.id in known:
                    item.is_new, item.first_seen = False, known[item.id]
                else:
                    item.is_new, item.first_seen = True, now
                    db.execute(
                        "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (item.id, now, item.source, item.title, item.url, item.published, item.publisher,
                         "; ".join(item.companies), "; ".join(item.topics), "; ".join(item.competitors)),
                    )
    finally:
        db.close()


def load_history(db_path=DEFAULT_DB, days=None, company=None):
    """Read past items from the history database (newest first), e.g. for trend charts."""
    db = _open_history(db_path)
    db.row_factory = sqlite3.Row
    try:
        query, where, args = "SELECT * FROM items", [], []
        if days:
            where.append("first_seen >= ?")
            args.append((datetime.now(timezone.utc) - timedelta(days=days)).isoformat())
        if company:
            where.append("companies LIKE ?")
            args.append(f"%{company}%")
        if where:
            query += " WHERE " + " AND ".join(where)
        return [dict(r) for r in db.execute(query + " ORDER BY first_seen DESC", args)]
    finally:
        db.close()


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

    def by_company(self, company):
        return [i for i in self.items if company in i.companies]

    def summary(self):
        lines = [f"{len(self.items)} unique items, {len(self.new_items)} new"]
        per_company = {LABELS[c]: len(self.by_company(c)) for c in COMPANIES}
        lines.append("  " + ", ".join(f"{label}: {n}" for label, n in per_company.items() if n))
        for name, n in self.counts.items():
            lines.append(f"  {name:24} {n:3}" + (f"  ERROR: {self.errors[name]}" if name in self.errors else ""))
        return "\n".join(lines)


def _apply_cap(items, served, max_per_source):
    """
    Keep the newest items of a source within a per-company budget: max_per_source is an int
    (the same for every company) or {company: N}. On a shared outlet each company gets its
    own budget, so the busiest company can't crowd the others out.
    """
    if not max_per_source:
        return items
    budget = {c: max_per_source if isinstance(max_per_source, int) else max_per_source.get(c) for c in served}
    kept = []
    for item in items:  # newest first
        concerned = [c for c in item.companies if c in budget]
        if any(budget[c] is None or budget[c] > 0 for c in concerned):
            kept.append(item)
            for c in concerned:
                if budget[c] is not None:
                    budget[c] -= 1
    return kept


def collect(companies=tuple(COMPANIES), sources=None, max_age_days=14, workers=8, db_path=DEFAULT_DB,
            max_per_source=None, include_promos=True):
    """
    Fetch every enabled source once, in parallel, then filter by keyword and
    date, tag companies, topics and other players, drop duplicates and mark what is new.

    companies:      which of "didi", "uber", "rappi" to cover; sources about the others are skipped,
                    and shared outlets are queried only for these
    sources:        list of Source (default: SOURCES)
    max_age_days:   drop items older than this (undated feed items are kept; undated
                    HTML items are dropped, since their date lookup failed)
    db_path:        SQLite history file; None to skip history (everything is "new")
    max_per_source: keep only the newest N items per company from each source: an int, or
                    {company: N}, e.g. {"didi": 30, "uber": 15, "rappi": 15}
    include_promos: also read Rappi's promotion T&C (promos sources); they are kept like news,
                    by publish date: use collect_promos() for every promo in force
    """
    if isinstance(companies, str):
        companies = (companies,)
    if not companies or set(companies) - set(COMPANIES):
        raise ValueError(f"companies must be some of {list(COMPANIES)}, got {companies!r}")
    companies = tuple(c for c in COMPANIES if c in companies)  # canonical order
    plan = [(s, serves(s, companies)) for s in (sources or SOURCES)
            if s.enabled and (include_promos or s.kind != "promos")]
    plan = [(s, served) for s, served in plan if served]
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days) if max_age_days else None
    raw, errors = {}, {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_source, s, max_age_days, companies): s for s, _ in plan}
        for future in as_completed(futures):
            src = futures[future]
            try:
                raw[src.name] = future.result()
            except Exception as e:
                errors[src.name] = f"{type(e).__name__}: {e}"[:200]
                log.warning("%s failed: %s", src.name, errors[src.name])

    newest_first = lambda i: i.date.timestamp() if i.date else 0  # noqa: E731
    counts, ordered = {}, []
    for src, served in plan:  # registry order decides which source "owns" a duplicate
        kept = [i for i in raw.get(src.name, []) if _keep(i, src, _tag(i, src), companies, cutoff)]
        kept.sort(key=newest_first, reverse=True)  # undated (HTML) items keep page order at the end
        kept = _apply_cap(kept, served, max_per_source)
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
    sources = [replace(s, enabled=True) for s in SOURCES
               if s.kind == "promos" and (countries is None or s.country in countries)]
    result = collect(("rappi",), sources, max_age_days=None, workers=workers, db_path=db_path)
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

CSV_FIELDS = ["id", "is_new", "first_seen", "published", "source", "publisher", "companies", "title", "url",
              "topics", "competitors", "also_in", "lang", "country", "summary"]
PROMO_CSV_FIELDS = ["id", "is_new", "first_seen", "country", "title", "promo_name", "valid_from", "valid_to",
                    "benefits", "discounts", "coupons", "partner", "audience", "min_order", "max_benefit",
                    "topics", "competitors", "published", "updated", "url", "content"]
_LIST_FIELDS = ("companies", "topics", "competitors", "also_in", "benefits", "discounts", "coupons", "audience")


def _write_csv(items, path, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            row = asdict(item)
            row["id"] = item.id
            for key in _LIST_FIELDS:
                if key in row:
                    row[key] = "; ".join(row[key])
            writer.writerow(row)
    return path


def export_csv(items, path):
    """Write items to CSV for Power BI / Excel (UTF-8 with BOM; list fields joined with "; ")."""
    return _write_csv(items, path, CSV_FIELDS)


def export_promos_csv(items, path):
    """Write promo items with their extracted terms to CSV."""
    return _write_csv([i for i in items if isinstance(i, PromoItem)], path, PROMO_CSV_FIELDS)


COMPANY_GROUPS = {  # group_of() key -> digest heading, in digest order
    "industry": "Industry: stories naming more than one company",
    **LABELS,
    "rappi_promos": "Rappi promotions in force (its own T&C)",
}


def group_of(item):
    """Digest group of an item: industry (several companies), one company, or Rappi promotions."""
    if isinstance(item, PromoItem):
        return "rappi_promos"
    if len(item.companies) > 1:
        return "industry"
    return item.companies[0] if item.companies else "industry"


def company_names(item):
    """'DiDi, Uber' for an item that concerns both."""
    return ", ".join(LABELS[c] for c in item.companies)


def build_digest(items, group_by="topic", with_content=True):
    """
    Markdown digest for an LLM prompt. Every item gets a short id like [S12]
    so the model can cite it; pass the returned refs to link_citations() to
    turn the ids back into links.

    group_by: "topic" (an item appears under its first topic), "source" or "company"
              (industry / DiDi / Uber / Rappi / Rappi promotions)
    Returns (markdown, refs) where refs maps "S12" -> Item.
    """
    groups = {g: [] for g in COMPANY_GROUPS} if group_by == "company" else {}
    for item in items:
        if group_by == "company":
            key = group_of(item)
        elif group_by == "source":
            key = item.source
        else:
            key = item.topics[0] if item.topics else "other"
        groups.setdefault(key, []).append(item)

    refs, lines = {}, []
    for group, group_items in groups.items():
        if not group_items:
            continue
        lines.append(f"## {COMPANY_GROUPS.get(group, group) if group_by == 'company' else group}")
        for item in group_items:
            ref = f"S{len(refs) + 1}"
            refs[ref] = item
            meta = [item.publisher or item.source, item.published[:10] if item.published else ""]
            if item.country:
                meta.append(item.country)
            tags = []
            if item.companies:
                tags.append(f"companies: {company_names(item)}")
            if item.topics:
                tags.append("topics: " + ", ".join(item.topics))
            if item.competitors:
                tags.append("other players: " + ", ".join(item.competitors))
            if item.also_in:
                tags.append(f"also in {len(item.also_in)} other sources")
            new = "NEW " if item.is_new else ""
            lines.append(f"- [{ref}] {new}{item.title} ({', '.join(m for m in meta if m)})"
                         + (f" | {' | '.join(tags)}" if tags else ""))
            if with_content:
                body = item.content or item.summary
            else:  # headlines only, except promotions, whose one-line terms are the story
                body = item.summary if isinstance(item, PromoItem) else ""
            if body:
                lines.append(f"  {body}".replace("\n", " ")[:2_000])
        lines.append("")
    return "\n".join(lines), refs


def link_citations(text, refs, max_named=2):
    """
    Replace [S12] ids in LLM output with Markdown links named after the publisher,
    followed by the item's publication date. Ids cited together ([S3][S12], [S3], [S12]
    or [S3, S12]) become one group, with repeats dropped.

    Up to max_named sources (default 2), each gets its own named link:
        ([El Financiero, Dec 3](url); [Expansion, Dec 2](url))
    Past that, the compact form: the first source named, the others as numbered links
    (hovering a number shows its publisher and date), e.g.
        ([El Financiero, Dec 3](url) +3 more: [2](url) [3](url) [4](url))
    Pass max_named=None to name every source.
    Unknown ids are left as they are, so evaluate() can still count them.
    """
    def name(item):
        label = item.publisher or item.source
        if item.date:
            label += f", {item.date:%b} {item.date.day}"
        return label

    def link(match):
        ids = list(dict.fromkeys(re.findall(r"S\d+", match.group(0))))  # in order, without repeats
        found = [refs[i] for i in ids if i in refs]
        unknown = "".join(f"[{i}]" for i in ids if i not in refs)
        if not found:
            return unknown
        if max_named is None or len(found) <= max_named:
            return "(" + "; ".join(f"[{name(item)}]({item.url})" for item in found) + ")" + unknown
        first, rest = found[0], found[1:]
        numbered = " ".join(
            f'[{n}]({item.url} "{name(item).replace(chr(34), chr(39))}")' for n, item in enumerate(rest, 2)
        )
        return f"([{name(first)}]({first.url}) +{len(rest)} more: {numbered})" + unknown

    # a run of ids cited together: [S3][S12], [S3], [S12] or [S3, S12] (also ; and / as separators)
    group = r"\[\s*S\d+(?:\s*[,;/]\s*S\d+)*\s*\]"
    return re.sub(rf"{group}(?:[ ,;]*{group})*", link, text)


REPEATS_OK_IN = ("summary",)  # sections where repeating a story is fine: the executive summary restates the main ones


def find_repeats(text, skip=REPEATS_OK_IN):
    """
    Ids cited in more than one bullet, outside the skipped sections, with where each one shows up:
    {"S12": ["DiDi > Pricing", "Signals to watch"], ...}
    Pass the brief with its [S12] ids, before link_citations().
    """
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]  # the brief's title is not a section
    path, places = {}, {}
    for line in lines:
        if heading := re.match(r"\s*(#{1,6})\s+(.*)", line):
            level = len(heading.group(1))
            path = {k: v for k, v in path.items() if k < level} | {level: heading.group(2).strip(" *#")}
            continue
        ids = dict.fromkeys(re.findall(r"S\d+", " ".join(re.findall(r"\[[^\]]*\]", line))))
        if not ids or any(s in part.lower() for part in path.values() for s in skip):
            continue
        for i in ids:
            places.setdefault(i, []).append(" > ".join(list(path.values())[-2:]) or "(no heading)")
    return {i: p for i, p in places.items() if len(p) > 1}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Collect Uber, DiDi and Rappi news for DiDi Mexico market intelligence")
    parser.add_argument("--companies", default="didi,uber,rappi", help="comma-separated: didi, uber, rappi")
    parser.add_argument("--days", type=int, default=14, help="maximum age of items in days")
    parser.add_argument("--new", action="store_true", help="only show items not seen in earlier runs")
    parser.add_argument("--csv", help="write the items to this CSV file")
    parser.add_argument("--group-by", default="company", choices=["company", "topic", "source"])
    parser.add_argument("--no-history", action="store_true", help="don't read or write the SQLite history")
    parser.add_argument("--list-sources", action="store_true", help="list the sources that would run and exit")
    parser.add_argument("--promos", action="store_true", help="show the Rappi promotions in force instead of the news")
    parser.add_argument("--countries", default="MX", help="promo countries for --promos, e.g. MX,CO (or ALL)")
    parser.add_argument("--promos-csv", help="with --promos: write the promotions and their terms to this CSV")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    chosen = tuple(c.strip().lower() for c in args.companies.split(",") if c.strip())
    db = None if args.no_history else DEFAULT_DB

    if args.list_sources:
        for s in SOURCES:
            served = serves(s, chosen)
            on = "on " if s.enabled and served else "off"
            if s.kind == "gnews" and served:
                detail = (f"site:{s.site} " if s.site else "") + _query_for(s, chosen)
            else:
                detail = s.url or s.site or s.query
            print(f"{on}  {s.kind:6}  {s.name:24} {','.join(served) or '-':16} {detail}")
        sys.exit()

    if args.promos:
        countries = None if args.countries.upper() == "ALL" else tuple(args.countries.upper().split(","))
        result = collect_promos(countries, db_path=db)
        items = result.new_items if args.new else result.items
        print(f"{len(items)} promotions in force or upcoming" + (f"  ERRORS: {result.errors}" if result.errors else ""))
        if args.promos_csv:
            print(f"Wrote {len(items)} promotions to {export_promos_csv(items, args.promos_csv)}")
        print()
        for p in items:
            print(f"- {'NEW ' if p.is_new else ''}{p.title}\n  {p.summary}\n  {p.url}")
        sys.exit()

    result = collect(chosen, max_age_days=args.days, db_path=db)
    print(result.summary(), "\n")
    items = result.new_items if args.new else result.items
    if args.csv:
        print(f"Wrote {len(items)} items to {export_csv(items, args.csv)}\n")
    print(build_digest(items, group_by=args.group_by, with_content=False)[0])
