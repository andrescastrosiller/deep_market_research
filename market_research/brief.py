"""
Market brief, research edition (DiDi, Uber and Rappi): the whole pipeline as a module.

This is the code that used to live in market_deep_research.ipynb, so it can run without
Jupyter, the way llm_osint runs: plain modules plus a small command-line script (run.py).

    collect_all()      7a  collect the news for the three companies, plus Rappi's promotions
    consolidate()      7a  one de-duplicated list, newest first
    research_step()    7f  follow-up searches and articles read by the fast model (research.py)
    prepare_inputs()   7b  the numbered digests ([S1], [S2], ...) each model gets
    compare()          7d  every chosen model writes a brief, in parallel
    results_table()    7e  one row per model: cost, citations, stories per company
    run_analysts()     9   the optional analyst agent
    save_results()     10  briefs/, named by date

    run_pipeline(cfg)  all of the above, in order

Every setting is a field of Config. Change a default here, pass flags to run.py, or build a
Config in the notebook. Prompts (SYSTEM_PROMPT, user_prompt) and the model catalogue (MODELS)
are edited here: the notebook and run.py both read them from this file.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Literal

import pandas as pd
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

import market_scraper  # one collector for Uber, DiDi and Rappi
import research  # the research step: deep-dive searches and article reading (7f)
from analyst_agent import ANALYST_SECTIONS, DEFAULT_QUESTIONS, AnalystAgent
from market_scraper import (DEFAULT_DB, LABELS, PromoItem, add_article_contents, company_names, deduplicate,
                            find_repeats, group_of, link_citations)

HERE = Path(__file__).resolve().parent
BRIEFS_DIR = HERE / "briefs"

Log = Callable[[str], None]


def load_env():
    """Load the nearest .env: this folder, or the repository's main folder above it."""
    for folder in (HERE, *HERE.parents):
        if (folder / ".env").exists():
            load_dotenv(folder / ".env", override=True)
            return folder / ".env"
    return None


load_env()


# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Every option of a run. The defaults are the notebook's old section 1, 3 and 9."""

    # --- News ---
    companies: tuple[str, ...] = ("didi", "uber", "rappi")
    max_age_days: int = 14              # how far back to look
    max_per_source: int | dict | None = None  # None: keep every story from each source (or an int, or {company: N})
    only_new: bool = False              # True: brief only on stories not seen in earlier runs
    compact_items: int = 50             # headlines given to local models (their context window is small)
    structured: bool = False            # True: models return JSON (schema in section 6), also saved as .json
    include_promos: bool = True         # add every Rappi promotion in force (its terms, one line each)
    promo_countries: tuple[str, ...] | None = ("MX",)  # promos.rappi.com pages to read, or None for all

    # --- Models (labels from MODELS) ---
    models: list[str] = field(default_factory=lambda: ["Gemini 3.1 Flash-Lite"])
    skip_unavailable: bool = True       # skip chosen models whose API key is missing or that aren't pulled in Ollama

    # --- Research step (ideas from llm_osint, see research.py) ---
    fast_model: str = "Gemini 3.1 Flash-Lite"  # cheap model that plans searches and reads articles
    deep_dive_queries: int = 6          # follow-up searches after the first collection (0 = off)
    deep_dive_rounds: int = 1           # rounds of follow-up searches; each sees what the last one found
    deep_dive_per_query: int = 8        # most stories kept from each follow-up search, per company
    read_articles: bool = True          # True: the fast model reads each article; False: raw page text
    max_articles: int = 40              # most articles read, the most relevant first
    article_fields: list[str] = field(default_factory=lambda: list(research.ARTICLE_FIELDS))
    retries: int = 2                    # extra tries when a model fails or returns an empty answer (each is billed)
    use_cache: bool = True              # reuse fetched pages and fast-model answers from ./cache

    # --- Analyst agent (optional; empty list = off) ---
    analyst_models: list[str] = field(default_factory=list)
    analyst_on: str | None = None       # label of the brief to build on; None = best scored brief
    analyst_questions: list[str] = field(default_factory=lambda: list(DEFAULT_QUESTIONS))

    # --- Output ---
    save: bool = True
    out_dir: Path = BRIEFS_DIR


# ---------------------------------------------------------------------------
# 2. Model catalogue
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    label: str                    # name shown in the comparison
    provider: str                 # openai | anthropic | gemini | deepseek | ollama
    model: str                    # the provider's model id
    price_in: float | None = None   # USD per 1M input tokens (None = unknown)
    price_out: float | None = None  # USD per 1M output tokens
    digest: str = "full"          # "full" (with article text) or "compact" (top headlines only)
    num_ctx: int = 16384          # ollama only: context window to request


# Prices: USD per 1M tokens, standard (uncached) rates, given as (input, output).
#   input  = what we send: mostly the news digest
#   output = what the model writes: the brief. Output usually costs 4-8x more than input
# "~$X a brief" assumes ~30k input + ~10k output tokens (EST_TOKENS).
# Cheap starter set (Haiku + DeepSeek + Llama): ~3 cents a run. Every paid model once: ~$0.60, more than half of it Opus.
# Check prices on each provider's pricing page before relying on the cost column; set None if unsure.
MODELS: list[ModelSpec] = [
    # --- Paid APIs ---------------------------------------------------------
    ModelSpec("GPT-4.1 mini", "openai", "gpt-4.1-mini", 0.40, 1.60),        # mid-range, no reasoning. ~$0.03 a brief
    ModelSpec("GPT-5.4 mini", "openai", "gpt-5.4-mini"),                    # reasoning model; no price set
    ModelSpec("Claude Opus 5.5", "anthropic", "claude-opus-5-5", 4.00, 20.00),    # the expensive one. ~$0.32 a brief
    ModelSpec("Claude Sonnet 5.5", "anthropic", "claude-sonnet-5-5", 2.00, 10.00),  # half of Opus. ~$0.16 a brief
    # Rises to $0.50/$2.50 only past 100K input tokens in one request; the digest is ~35K. ~$0.008 a brief
    ModelSpec("Claude Haiku 5.5", "anthropic", "claude-haiku-5-5", 0.10, 0.50),
    ModelSpec("Gemini 3.1 Flash-Lite", "gemini", "gemini-3.1-flash-lite"),  # no price set: add it to count its cost
    ModelSpec("DeepSeek V3 (chat)", "deepseek", "deepseek-chat", 0.28, 0.42),  # very low output price. ~$0.013 a brief
    # --- Local, through Ollama: free, but slow; they get the compact digest (short context windows) ---
    ModelSpec("Llama 3.2 3B (local)", "ollama", "llama3.2", 0, 0, digest="compact"),
]
MODEL_BY_LABEL = {m.label: m for m in MODELS}

OPENAI_COMPATIBLE = {
    "openai": (None, "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GOOGLE_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
}
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Claude models that support server-side refusal fallback (re-runs a declined
# request on another Claude model inside the same call).
CLAUDE_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

_clients = {}


def _openai_client(provider):
    from openai import OpenAI

    if provider not in _clients:
        base_url, key_env = OPENAI_COMPATIBLE[provider]
        if not os.getenv(key_env):
            raise RuntimeError(f"{key_env} is not set in .env")
        _clients[provider] = OpenAI(base_url=base_url, api_key=os.getenv(key_env), timeout=600)
    return _clients[provider]


def _anthropic_client():
    import anthropic

    if "anthropic" not in _clients:
        _clients["anthropic"] = anthropic.Anthropic(timeout=600)
    return _clients["anthropic"]


def get_spec(label):
    """The ModelSpec with this label, or a ValueError naming the known labels."""
    if label not in MODEL_BY_LABEL:
        raise ValueError(f"Unknown model {label!r}. Known models: {', '.join(MODEL_BY_LABEL)}")
    return MODEL_BY_LABEL[label]


# ---------------------------------------------------------------------------
# 4. Provider calls: one function per API, all returning (text, input_tokens, output_tokens)
# ---------------------------------------------------------------------------


def _call_openai(spec, system, user, schema=None):
    """
    OpenAI models, through the Responses API (OpenAI's current API; Chat Completions is the older one).
    store=False: OpenAI doesn't keep the brief on its servers, since we never fetch it back.
    """
    kwargs = {}
    if schema:
        kwargs["text"] = {"format": {"type": "json_schema", "name": "brief", "schema": schema, "strict": True}}
    response = _openai_client("openai").responses.create(
        model=spec.model,
        instructions=system,
        input=user,
        store=False,
        **kwargs,
    )
    for item in response.output:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", "") == "refusal":
                raise RuntimeError(f"The model declined the request: {part.refusal[:200]}")
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None) or "unknown reason"
        raise RuntimeError(f"The answer was cut off ({reason}) before the brief was finished")
    usage = response.usage
    return (
        response.output_text or "",
        getattr(usage, "input_tokens", 0) or 0,
        getattr(usage, "output_tokens", 0) or 0,
    )


def _call_openai_compatible(spec, system, user, schema=None):
    """Gemini and DeepSeek: their OpenAI-compatible endpoints follow Chat Completions."""
    kwargs = {}
    if schema and spec.provider == "deepseek":
        kwargs["response_format"] = {"type": "json_object"}  # DeepSeek has JSON mode only: the schema is in the prompt
    elif schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "brief", "schema": schema, "strict": True}}
    response = _openai_client(spec.provider).chat.completions.create(
        model=spec.model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    )
    usage = response.usage
    return (
        response.choices[0].message.content or "",
        getattr(usage, "prompt_tokens", 0) or 0,
        getattr(usage, "completion_tokens", 0) or 0,
    )


def _call_anthropic(spec, system, user, schema=None):
    client = _anthropic_client()
    kwargs = dict(
        model=spec.model,
        # Room for the hidden thinking AND the answer: on current Claude models thinking counts
        # toward max_tokens, and long outputs (the analyst agent) overflowed 16k.
        max_tokens=64000,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    if schema:
        kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    # Streaming: the SDK needs it for a max_tokens this large (a plain request could time out).
    # get_final_message() waits for the end and returns the same object create() would.
    if spec.model in CLAUDE_FALLBACK_MODELS:
        stream = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        stream = client.messages.stream(**kwargs)
    with stream as s:
        response = s.get_final_message()
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise RuntimeError(f"Claude declined the request ({getattr(details, 'category', 'no category')})")
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"Output hit max_tokens ({kwargs['max_tokens']:,}) before the brief was finished")
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens


def ollama_models():
    """Names of the models pulled in the local Ollama, or None if Ollama isn't running."""
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).json()
    except requests.RequestException:
        return None
    return {m["name"] for m in tags.get("models", [])} | {m["name"].removesuffix(":latest") for m in tags.get("models", [])}


def _call_ollama(spec, system, user, schema=None):
    available = ollama_models()
    if available is None:
        raise RuntimeError(f"Ollama is not running at {OLLAMA_URL} (start it with `ollama serve`)")
    if spec.model not in available:
        raise RuntimeError(f"Model not pulled: run `ollama pull {spec.model}`")

    # Ollama silently drops the start of prompts longer than num_ctx, so check first
    prompt_tokens = (len(system) + len(user)) // 3  # rough; non-English text uses more tokens per character
    needed = prompt_tokens + 3_000  # room for the answer
    if needed > spec.num_ctx:
        raise RuntimeError(
            f"Prompt needs ~{needed} tokens but num_ctx is {spec.num_ctx}: "
            "use digest='compact', fewer items, or a larger num_ctx (needs more RAM)"
        )

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": spec.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"num_ctx": spec.num_ctx},
            **({"format": schema} if schema else {}),  # Ollama constrains the output to the schema
        },
        timeout=3600,
    )
    data = response.json()
    if "error" in data:
        hint = " (not enough free RAM: close other apps or use a smaller model)" if "alloc" in data["error"] else ""
        raise RuntimeError(data["error"][:200] + hint)
    text = re.sub(r"<think>.*?</think>", "", data["message"]["content"], flags=re.DOTALL).strip()
    return text, data.get("prompt_eval_count", 0), data.get("eval_count", 0)


_CALLERS = {
    "openai": _call_openai,
    "gemini": _call_openai_compatible,
    "deepseek": _call_openai_compatible,
    "anthropic": _call_anthropic,
    "ollama": _call_ollama,
}


def call_model(spec, system, user, schema=None):
    """One call to any provider: (text, input_tokens, output_tokens)."""
    return _CALLERS[spec.provider](spec, system, user, schema=schema)


def retrying_ask(spec, retries):
    """ask(system, user) -> (text, tokens_in, tokens_out) with `spec`, retried, for research.py and the agent."""
    return lambda system, user: research.call_with_retries(
        lambda: call_model(spec, system, user), attempts=retries + 1)


# ---------------------------------------------------------------------------
# 5. Check the chosen models
# ---------------------------------------------------------------------------

KEY_ENV = {provider: env for provider, (_, env) in OPENAI_COMPATIBLE.items()} | {"anthropic": "ANTHROPIC_API_KEY"}
EST_TOKENS = {"full": (30_000, 10_000), "compact": (4_000, 2_000)}  # rough (input, output) tokens per brief


def check_model(spec, local=None):
    """Return (ready, status) for one model. `local`: ollama_models(), looked up if not given."""
    if spec.provider == "ollama":
        local = ollama_models() if local is None else local
        if local is None:
            return False, f"Ollama not running at {OLLAMA_URL}"
        if spec.model not in local:
            return False, f"not pulled: ollama pull {spec.model}"
        return True, "ready"
    key = KEY_ENV[spec.provider]
    if os.getenv(key):
        return True, "ready"
    if spec.provider == "anthropic":
        return True, "no key in .env: needs `ant auth login`"  # the anthropic SDK can also use a CLI sign-in
    return False, f"{key} missing in .env"


def cost_of(spec, tokens_in, tokens_out):
    """USD for a call, or None when the model has no price in MODELS."""
    if spec.price_in is None or spec.price_out is None:
        return None
    return (tokens_in * spec.price_in + tokens_out * spec.price_out) / 1e6


def research_estimate(cfg: Config, spec=None):
    """Rough cost of the research step in USD (None if the fast model has no price)."""
    spec = spec or get_spec(cfg.fast_model)
    articles = cfg.max_articles if cfg.read_articles else 0
    calls_in = articles * 4_000 + (cfg.deep_dive_rounds if cfg.deep_dive_queries else 0) * 4_000
    calls_out = articles * 300 + cfg.deep_dive_rounds * 200
    return cost_of(spec, calls_in, calls_out)


def model_table(cfg: Config):
    """
    Every model in MODELS: whether it will run with `cfg`, its status and its estimated cost.
    Returns (table, chosen specs). Unknown labels in cfg.models raise a ValueError.
    """
    for label in cfg.models:
        get_spec(label)
    local = ollama_models()
    rows, chosen = [], []
    for m in MODELS:
        wanted = m.label in cfg.models
        ready, status = check_model(m, local)
        runs = wanted and (ready or not cfg.skip_unavailable)
        if runs:
            chosen.append(m)
        est = cost_of(m, *EST_TOKENS[m.digest])
        rows.append({"model": m.label, "run": "yes" if runs else ("SKIPPED" if wanted else "-"), "status": status,
                     "provider": m.provider, "digest": m.digest, "est_cost_usd": None if est is None else round(est, 4)})
    return pd.DataFrame(rows).set_index("model"), chosen


# ---------------------------------------------------------------------------
# 6. Prompts
# ---------------------------------------------------------------------------

# Kept free of dates and other run-specific text so providers can cache it.
SYSTEM_PROMPT = """
You are the head of market intelligence at a technology delivery company in Mexico.
You receive one consolidated digest of recent news about the three leading delivery and mobility platforms in
Mexico: DiDi (ride-hailing, DiDi Food, DiDi Card), Uber (ride-hailing, Uber Eats) and Rappi (delivery, Turbo
quick commerce, RappiCard), plus Rappi's own promotion terms.
Items are grouped: stories naming more than one of the three companies first ("Industry"), then DiDi, Uber,
Rappi and Rappi's promotions. Each item has an id like [S12], publisher, date, market, the companies it concerns,
topic tags, and how many other sources carried the same story. Items marked NEW were not seen in earlier runs.
Write a concise consolidated market-intelligence brief in English, in Markdown, for the company's leadership.
Rules:
- Use only facts in the provided material; do not invent numbers, dates or events.
- End each point with the id(s) of the items it comes from, e.g. [S3][S12]. Do not write URLs,
  a list of sources or a signature: links are added automatically.
- Write every id in its own brackets, e.g. [S4][S9][S40], never grouped as [S4, S9, S40].
- Translate Spanish headlines into English.
- Many items are headlines only (no article text): report them as headlines, and don't infer details they don't state.
- Ignore items that are not really about these companies (passing mentions, people or places named Didi,
  unrelated crime stories, stock-option listings), and merge items that describe the same story.
- The market tag is the Google News edition that found an item, not where the story happened: decide the
  country from the content, and keep Mexico apart from other markets.
- Under some items you get a list of facts another model extracted from the full article: treat them as the
  article's content. Items from deepdive_* sources come from follow-up searches on the main stories.
- Stories carried by many sources or marked NEW deserve more weight.
- Items from Uber's newsroom and blog, and Rappi's promotion terms (publisher "Rappi (T&C)"), are the companies'
  own announcements: say so. A T&C item's first line gives the validity window ("Vigencia"), the benefit, coupon
  codes ("Cupón"), the brand that funds the offer ("Aliado"), the target users ("Para") and caps ("Tope").
- When comparing the companies, rely only on what the material shows: say "unclear" rather than guess who leads.
- Recommended actions must follow from specific stories; avoid generic advice such as "monitor the situation".
- This brief replaces three single-company briefs, so it must be as complete as they are. Give the DiDi, Uber
  and Rappi sections the detail of a standalone brief (usually 8-15 bullets each when the material allows),
  and don't drop a significant story because another company has more news. Report an Industry story once,
  under Market and regulation, rather than repeating it in each company's section.
- Report each story once, in the section where it fits best; only the executive summary may repeat it.
  Head to head, Implications, Recommended actions and Signals to watch add analysis: they may refer back to a
  story in a few words, with its id, but must not restate its facts.
""".strip()

SECTIONS = ["executive summary", "market and regulation", "didi", "uber", "rappi", "head to head",
            "implications", "recommended actions", "signals to watch"]


def user_prompt(digest, max_age_days=14, today=None):
    today = today or date.today()
    return f"""Today is {today:%Y-%m-%d}. Here is the latest news on DiDi, Uber and Rappi (last {max_age_days} days), plus Rappi's promotions in force:

{digest}

Write the brief with these sections:
1. **Executive summary**: 3-5 bullets on what matters most for the delivery and mobility market in Mexico.
2. **Market and regulation**: developments that hit every platform in Mexico (labour and tax reform, IMSS,
   state enforcement, taxi conflicts). Say which companies each one exposes.
3. **DiDi**: Mexico first, then the parent (DiDi Global) and other markets that matter for Mexico.
4. **Uber**: Mexico first, then global moves that matter for Mexico.
5. **Rappi**: Mexico first, including its promotions (benefit, who funds it, end date), then corporate news and other markets.
6. **Head to head**: compare the three on pricing and promotions, drivers and couriers, delivery, fintech, and
   safety and reputation. For each area say who looks ahead on this evidence, or "unclear".
7. **Market implications**: threats and opportunities for delivery and mobility companies in Mexico.
8. **Recommended actions**: concrete moves for a delivery company competing in Mexico, each tied to specific stories.
9. **Signals to watch**: what to follow up on next.

Every bullet must end with the ids of the items it is based on, for example:
- Hidalgo's prosecutor is investigating Uber and DiDi for operating without authorisation. [S2][S7]
"""


# ---- Structured output (Config.structured = True) ----------------------------
# extra="forbid" makes the schema say additionalProperties: false, which strict schema modes require.
# Every field is required (no defaults), which strict schema modes also require.

Topic = Literal["regulation and legal", "drivers and couriers", "pricing and promotions", "delivery and grocery",
                "mobility", "fintech", "financials and corporate", "product and expansion", "safety and reputation"]


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="One sentence in English, without ids or URLs")
    sources: list[str] = Field(description='Ids of the news items it is based on, e.g. ["S3", "S12"]')


class MarketPoint(Point):
    exposed: list[Literal["didi", "uber", "rappi"]] = Field(description="Companies this development affects")


class CompanyPoint(Point):
    topic: Topic
    market: Literal["mexico", "other"] = Field(description="mexico, or other for other countries and global news")


class ComparisonPoint(Point):
    area: Literal["pricing and promotions", "drivers and couriers", "delivery", "fintech", "safety and reputation"]
    ahead: Literal["didi", "uber", "rappi", "unclear"] = Field(description="Who looks ahead on this evidence")


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    executive_summary: list[Point] = Field(description="3-5 points on what matters most for the delivery and mobility market in Mexico")
    market_and_regulation: list[MarketPoint]
    didi: list[CompanyPoint]
    uber: list[CompanyPoint]
    rappi: list[CompanyPoint] = Field(description="Including Rappi's promotions")
    head_to_head: list[ComparisonPoint]
    threats: list[Point] = Field(description="Threats for delivery and mobility companies in Mexico")
    opportunities: list[Point] = Field(description="Opportunities for delivery and mobility companies in Mexico")
    recommended_actions: list[Point] = Field(description="Concrete moves for a delivery company competing in Mexico, each tied to specific stories")
    signals_to_watch: list[Point] = Field(description="What to follow up on next")


BRIEF_SCHEMA = Brief.model_json_schema()

# Same rules as SYSTEM_PROMPT; only the output format and the way to cite change.
STRUCTURED_SYSTEM_PROMPT = SYSTEM_PROMPT.replace("in English, in Markdown,", "in English, as JSON,").replace(
    "End each point with the id(s) of the items it comes from, e.g. [S3][S12].",
    'Put the id(s) of the items each point comes from in its "sources" list, e.g. ["S3", "S12"].',
).replace("- Write every id in its own brackets, e.g. [S4][S9][S40], never grouped as [S4, S9, S40].\n", "")
assert STRUCTURED_SYSTEM_PROMPT.count("JSON") == 1 and "never grouped" not in STRUCTURED_SYSTEM_PROMPT and "[S3][S12]" not in STRUCTURED_SYSTEM_PROMPT


def structured_prompt(digest, max_age_days=14, today=None):
    today = today or date.today()
    return f"""Today is {today:%Y-%m-%d}. Here is the latest news on DiDi, Uber and Rappi (last {max_age_days} days), plus Rappi's promotions in force:

{digest}

Return the brief as one JSON object that follows this schema:
{json.dumps(BRIEF_SCHEMA)}

Every point needs at least one source id. Use an empty list for a section with no news.
"""


# ---------------------------------------------------------------------------
# 7a. Collect and consolidate
# ---------------------------------------------------------------------------

GROUPS = {  # digest group (market_scraper.group_of) -> heading, in the order the digest lists them
    "industry": "Industry: stories naming more than one of the three",
    "didi": "DiDi",
    "uber": "Uber",
    "rappi": "Rappi",
    "rappi_promos": "Rappi promotions in force (its own T&C)",
}
GROUP_SHORT = {g: t.split(":")[0].split(" (")[0] for g, t in GROUPS.items()}  # "Industry", "DiDi", ...


def collect_all(companies=("didi", "uber", "rappi"), max_age_days=14, max_per_source=None, include_promos=True,
                promo_countries=("MX",)):
    """
    One pass of the unified scraper for the chosen companies, then Rappi's promotions in force.
    Returns (CollectResult, promos CollectResult or None).
    """
    news = market_scraper.collect(companies, max_age_days=max_age_days, max_per_source=max_per_source,
                                  include_promos=include_promos)
    # after the news, not alongside: both write to market_intel.db
    promos = market_scraper.collect_promos(promo_countries) if include_promos and "rappi" in companies else None
    return news, promos


def _by_date(items):
    return sorted(items, key=lambda i: i.date.timestamp() if i.date else 0, reverse=True)


def consolidate(news, promos=None, only_new=False):
    """
    The news (already de-duplicated across sources, with `item.companies` set by the scraper) plus every
    Rappi promotion in force that isn't among them, newest first.
    """
    items = list(news.new_items if only_new else news.items)
    seen = {i.url for i in items}
    for p in (promos.items if promos is not None else []):
        if p.url in seen or (only_new and not p.is_new):
            continue
        p.content = p.summary  # terms only: the legal text of every promotion would bloat the digest
        items.append(p)
    for item in items:
        item.publisher = item.publisher or item.source.replace("_", " ")  # link label, e.g. "uber blog us"
    return _by_date(items)


def overview(items):
    """Stories per digest group and first topic: a quick read of where the news is, no LLM needed."""
    df = pd.DataFrame({
        "group": [GROUP_SHORT[group_of(i)] for i in items],
        "topic": [(i.topics or ["other"])[0] for i in items],
    })
    return pd.crosstab(df.topic, df.group, margins=True, margins_name="total")


def industry_table(items):
    """The stories that name more than one of the three companies."""
    return pd.DataFrame([
        {"published": i.published[:10], "companies": company_names(i),
         "title": i.title, "sources": 1 + len(i.also_in), "url": i.url}
        for i in items if group_of(i) == "industry"
    ])


# ---------------------------------------------------------------------------
# 7b. Build the digests
# ---------------------------------------------------------------------------


def build_consolidated_digest(items, with_content=True):
    """
    Same format as market_scraper.build_digest(), grouped by GROUPS and with the companies of each item.
    Promotions always keep their one-line terms, even without article text.
    Returns (markdown, refs) where refs maps "S12" -> Item.
    """
    by_group = {g: [] for g in GROUPS}
    for item in items:
        by_group[group_of(item)].append(item)

    refs, lines = {}, []
    for group, group_items in by_group.items():
        if not group_items:
            continue
        lines.append(f"## {GROUPS[group]}")
        for item in group_items:
            ref = f"S{len(refs) + 1}"
            refs[ref] = item
            meta = ", ".join(m for m in [item.publisher or item.source, (item.published or "")[:10], item.country] if m)
            tags = [f"companies: {company_names(item)}"]
            if item.topics:
                tags.append("topics: " + ", ".join(item.topics))
            if item.also_in:
                tags.append(f"also in {len(item.also_in)} other sources")
            new = "NEW " if item.is_new else ""
            lines.append(f"- [{ref}] {new}{item.title} ({meta}) | {' | '.join(tags)}")
            if with_content:
                body = item.content or item.summary
            else:  # headlines only, except promotions, whose one-line terms are the story
                body = item.summary if isinstance(item, PromoItem) else ""
            if body:
                lines.append(f"  {body}".replace("\n", " ")[:2_000])
        lines.append("")
    return "\n".join(lines), refs


def _priority(item):
    """Score used to pick the headlines for the compact digest and the articles to read."""
    return (
        2 * (item.country == "MX")
        + 2 * (len(item.companies) > 1)  # industry-wide
        + min(len(item.also_in), 3)
        + item.is_new
    )


def prepare_inputs(items, digests, compact_items=50, compact_promos=5):
    """
    Build only the digests the chosen models need, once:
      full    - every item, with article text (paid APIs)
      compact - the most relevant `compact_items` items, headlines only (local models), of which the
                `compact_promos` most recently published Rappi promotions (news always outscores them)
    Returns {"full": (digest, refs), "compact": (digest, refs)} for the digests asked for.
    """
    inputs = {}
    if "full" in digests:
        inputs["full"] = build_consolidated_digest(items, with_content=True)
    if "compact" in digests:
        promos = sorted((i for i in items if isinstance(i, PromoItem)), key=lambda i: i.published, reverse=True)
        news = sorted((i for i in items if not isinstance(i, PromoItem)), key=_priority, reverse=True)
        picked = promos[:compact_promos]
        inputs["compact"] = build_consolidated_digest(news[:compact_items - len(picked)] + picked, with_content=False)
    return inputs


# ---------------------------------------------------------------------------
# 7c. Score and render the briefs
# ---------------------------------------------------------------------------


@dataclass
class BriefResult:
    label: str
    digest: str
    brief: str = ""               # model output with [S12] ids turned into links
    raw: str = ""                 # the same brief with its [S12] ids, as the analyst agent reads it
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    error: str = ""
    metrics: dict = field(default_factory=dict)
    data: dict | None = None      # the brief as JSON (structured mode only)


def normalise_citations(text):
    """[S3, S12] or [S3; S12] -> [S3][S12], so link_citations() links every id and evaluate() counts them."""
    return re.sub(r"\[\s*(S\d+(?:\s*[,;/]\s*S\d+)+)\s*\]",
                  lambda m: "".join(f"[{i}]" for i in re.findall(r"S\d+", m.group(1))), text)


def evaluate(text, refs, sections=None):
    """Automatic quality checks that need no extra LLM call. `sections`: the headings the prompt asked for."""
    sections = sections or SECTIONS
    bullets = [l for l in text.splitlines() if re.match(r"\s*([-*•]|\d+\.)\s+\S", l)]
    cited = sum(bool(re.search(r"\[S\d+\]", l)) for l in bullets)
    ids = re.findall(r"\[(S\d+)\]", text)
    stories = [refs[i] for i in set(ids) if i in refs]  # each valid cited story, once
    pct = lambda part, whole: round(100 * part / whole) if whole else 0
    return {
        "bullets": len(bullets),
        "cited_bullets_pct": pct(cited, len(bullets)),
        "invalid_citations": sum(i not in refs for i in ids),
        "stories_cited": len(stories),
        "mexico_pct": pct(sum(s.country == "MX" for s in stories), len(stories)),
        "sections": sum(s in text.lower() for s in sections),
        **{f"{c}_stories": sum(c in s.companies for s in stories) for c in LABELS},
        "industry_stories": sum(len(s.companies) > 1 for s in stories),
        "cited_in_several_places": len(find_repeats(text)),
        "words": len(text.split()),
    }


def to_markdown(brief):
    """Render a Brief as Markdown with [S12] ids, so link_citations() and evaluate() work as before."""
    def ids(p):
        return "".join(f"[{s.strip('[] ')}]" for s in p.sources)

    def bullets(points, prefix=lambda p: ""):
        return [f"- {prefix(p)}{p.text} {ids(p)}" for p in points]

    def section(title, *lines):
        return [f"\n## {title}", *lines]

    def company(c):  # one section per company, sub-headed by topic in order of first appearance
        points, lines = getattr(brief, c), []
        for topic in dict.fromkeys(p.topic for p in points):
            lines += [f"\n### {topic.capitalize()}",
                      *bullets([p for p in points if p.topic == topic],
                               lambda p: "(other market) " if p.market == "other" else "")]
        return section(LABELS[c], *lines)

    exposed = lambda p: f"({', '.join(LABELS[c] for c in p.exposed)}) " if p.exposed else ""
    head_to_head = [f"- **{p.area.capitalize()}** (ahead: {LABELS.get(p.ahead, p.ahead)}): {p.text} {ids(p)}"
                    for p in brief.head_to_head]
    return "\n".join([
        "## Executive summary", *bullets(brief.executive_summary),
        *section("Market and regulation", *bullets(brief.market_and_regulation, exposed)),
        *[line for c in LABELS for line in company(c)],
        *section("Head to head", *head_to_head),
        *section("Market implications",
                 "\n### Threats", *bullets(brief.threats),
                 "\n### Opportunities", *bullets(brief.opportunities)),
        *section("Recommended actions", *bullets(brief.recommended_actions)),
        *section("Signals to watch", *bullets(brief.signals_to_watch)),
    ])


# ---------------------------------------------------------------------------
# 7d. Run the models
# ---------------------------------------------------------------------------


def run_model(spec, inputs, max_age_days=14, structured=False, retries=2):
    """Run one model on its digest and score the brief."""
    digest, refs = inputs[spec.digest]
    result = BriefResult(spec.label, spec.digest)
    if structured:
        system, user, schema = STRUCTURED_SYSTEM_PROMPT, structured_prompt(digest, max_age_days), BRIEF_SCHEMA
    else:
        system, user, schema = SYSTEM_PROMPT, user_prompt(digest, max_age_days), None

    def parse(raw):
        # some models wrap the JSON in ```json fences: keep only the object
        return Brief.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])

    def attempt():
        raw, tokens_in, tokens_out = call_model(spec, system, user, schema=schema)
        if structured and raw.strip():
            parse(raw)  # invalid JSON raises here, so it is retried like an empty answer
        return raw, tokens_in, tokens_out

    start = time.perf_counter()
    try:
        # Retried on an empty answer, a network error or invalid JSON; not on a missing key,
        # Ollama not running or a refusal (RuntimeError), which another try can't fix.
        raw, result.input_tokens, result.output_tokens = research.call_with_retries(attempt, attempts=retries + 1)
        result.cost = cost_of(spec, result.input_tokens, result.output_tokens)
        if structured:
            brief = parse(raw)
            result.data = brief.model_dump()
            raw = to_markdown(brief)
        result.raw = normalise_citations(raw)
        result.brief = link_citations(result.raw, refs)
        result.metrics = evaluate(result.raw, refs, SECTIONS)
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"[:300]
    result.seconds = round(time.perf_counter() - start, 1)
    return result


def compare(models, inputs, max_age_days=14, workers=4, on_done=None, structured=False, retries=2):
    """
    Run the given models on the same inputs and return the results in the same order.
    Paid APIs run in parallel threads; local Ollama models run one at a time on
    this thread meanwhile (they share your RAM and CPU).
    on_done(result) is called as each model finishes, e.g. to print progress.
    """
    def run(spec):
        result = run_model(spec, inputs, max_age_days, structured, retries)
        if on_done:
            on_done(result)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # submit every API job first, then run local jobs here while those wait on the network
        out = {i: pool.submit(run, m) for i, m in enumerate(models) if m.provider != "ollama"}
        out |= {i: run(m) for i, m in enumerate(models) if m.provider == "ollama"}
        return [r.result() if hasattr(r, "result") else r for _, r in sorted(out.items())]


# ---------------------------------------------------------------------------
# 7e. Results table
# ---------------------------------------------------------------------------


def results_table(results):
    """One row per model, sorted by share of cited bullets then cost."""
    df = pd.DataFrame([
        {"model": r.label, "digest": r.digest, "seconds": r.seconds,
         "tokens_in": r.input_tokens, "tokens_out": r.output_tokens,
         "cost_usd": None if r.cost is None else round(r.cost, 4),
         **r.metrics, "error": r.error}
        for r in results
    ]).set_index("model")
    if "cited_bullets_pct" in df:
        df = df.sort_values(["cited_bullets_pct", "cost_usd"], ascending=[False, True], na_position="last")
    return df


# ---------------------------------------------------------------------------
# 7f. Research step: deep-dive searches and article reading with the fast model (research.py)
# ---------------------------------------------------------------------------


def planning_headlines(items, per_group=20):
    """
    The headlines the deep dive is planned from: the most relevant `per_group` of each digest group
    (industry, DiDi, Uber, Rappi), so the busiest company doesn't fill the list. Promotions left out.
    """
    news = sorted((i for i in items if not isinstance(i, PromoItem)), key=_priority, reverse=True)
    picked = [i for group in GROUPS for i in [n for n in news if group_of(n) == group][:per_group]]
    return build_consolidated_digest(picked, with_content=False)[0]


def fast_reader(cfg: Config):
    """(ask, model_key) for cfg.fast_model, or None if it isn't ready (no key, Ollama off)."""
    spec = get_spec(cfg.fast_model)
    ready, _ = check_model(spec)
    return (retrying_ask(spec, cfg.retries), f"{spec.provider}:{spec.model}") if ready else None


def research_step(items, digests, cfg: Config, log: Log = print):
    """
    Deep-dive searches, then article reading, with cfg.fast_model.
    Returns (items, stats); stats holds what was done and what it cost.
    """
    companies = cfg.companies
    research.cache_options["enabled"] = cfg.use_cache
    stats = {"queries": [], "deep_dive_stories": 0, "deep_dive_by_company": {c: 0 for c in companies},
             "read": 0, "with_facts": 0, "facts_by_company": {c: 0 for c in companies},
             "gnews_resolved": 0, "gnews_failed": 0, "tokens_in": 0, "tokens_out": 0, "cost": None, "skipped": ""}

    queries, rounds = cfg.deep_dive_queries, cfg.deep_dive_rounds
    if not (queries and rounds) and not (cfg.read_articles and "full" in digests):
        return items, stats
    spec = get_spec(cfg.fast_model)
    ready, status = check_model(spec)
    if not ready:
        stats["skipped"] = f"{spec.label}: {status}"
        log(f"Research step skipped ({stats['skipped']})")
        return items, stats
    ask, model_key = retrying_ask(spec, cfg.retries), f"{spec.provider}:{spec.model}"

    # 1. Deep dive: follow-up searches picked from the most relevant headlines of every company
    for round_no in range(1, rounds + 1 if queries else 1):
        try:
            planned, tokens_in, tokens_out = research.plan_deep_dive(
                planning_headlines(items), queries, ask, model_key, previous=stats["queries"], companies=companies)
        except Exception as e:
            log(f"Deep dive round {round_no}: planning failed ({type(e).__name__}: {e}), skipping it")
            break
        stats["tokens_in"] += tokens_in
        stats["tokens_out"] += tokens_out
        if not planned:
            log(f"Deep dive round {round_no}: no searches could be read from the model's answer")
            break
        found = research.deep_dive(planned, companies, max_age_days=cfg.max_age_days,
                                   max_per_query=cfg.deep_dive_per_query, db_path=DEFAULT_DB, round_no=round_no)
        fresh = [i for i in found.items if i.is_new or not cfg.only_new]
        for item in fresh:
            item.publisher = item.publisher or item.source.replace("_", " ")  # link label, as in consolidate()
        before = {id(i) for i in items}
        items = _by_date(deduplicate(items + fresh))
        added = [i for i in items if id(i) not in before]
        stats["queries"] += planned
        stats["deep_dive_stories"] += len(added)
        for item in added:
            for c in item.companies:
                if c in stats["deep_dive_by_company"]:
                    stats["deep_dive_by_company"][c] += 1
        for (market, query), (name, n) in zip(planned, found.counts.items()):
            log(f"  [{market}] {query}: {n} stories" + (f" (ERROR {found.errors[name]})" if name in found.errors else ""))
        log(f"Deep dive round {round_no}: {len(added)} new stories added ({len(items)} in total) | "
            + ", ".join(f"{LABELS[c]} {n}" for c, n in stats["deep_dive_by_company"].items()))

    # 2. Read the articles with the fast model (only the full digest uses article text)
    if cfg.read_articles and "full" in digests:
        ranked = sorted(items, key=_priority, reverse=True)  # overall ranking, all three companies
        read = research.read_articles(ranked, ask, model_key, max_articles=cfg.max_articles, fields=cfg.article_fields)
        for key in ("read", "with_facts", "gnews_resolved", "gnews_failed", "tokens_in", "tokens_out"):
            stats[key] += read[key]
        for c, n in read["by_company"].items():
            if c in stats["facts_by_company"]:
                stats["facts_by_company"][c] += n
        log(f"Read {read['read']} articles with {spec.label}: {read['with_facts']} had relevant facts ("
            + ", ".join(f"{LABELS[c]} {n}" for c, n in stats["facts_by_company"].items())
            + f") | Google News links: {read['gnews_resolved']} resolved, {read['gnews_failed']} not")

    stats["cost"] = cost_of(spec, stats["tokens_in"], stats["tokens_out"])
    cost = f"${stats['cost']:.4f}" if stats["cost"] is not None else "price unknown"
    log(f"Research step: {stats['tokens_in']:,} + {stats['tokens_out']:,} tokens, {cost} (cached answers are free)")
    return items, stats


# ---------------------------------------------------------------------------
# 9. Analyst agent (optional)
# ---------------------------------------------------------------------------


def fetch_for_analyst(cfg: Config):
    """
    A fetch_content function for the analyst agent: facts from the fast model when cfg.read_articles is on
    and the fast model is ready, else the raw page text.
    """
    def fetch(picked):
        reader = fast_reader(cfg) if cfg.read_articles else None
        if reader is None:
            return add_article_contents(picked, max_gnews=len(picked))
        research.cache_options["enabled"] = cfg.use_cache
        return research.read_articles(picked, *reader, max_articles=len(picked), fields=cfg.article_fields)
    return fetch


def run_analyst(base, spec, inputs, cfg: Config, log: Log = print):
    """Run the agent with `spec` on the brief in `base` (a BriefResult). Returns (BriefResult, AnalystResult or None)."""
    refs = inputs[base.digest][1]  # the same ids the brief cites
    result = BriefResult(f"{spec.label} [analyst agent]", base.digest)
    # local models have small context windows: read fewer stories, and less of each
    budget = dict(max_stories=10, chars_per_story=600) if spec.provider == "ollama" else {}
    agent = AnalystAgent(
        llm=retrying_ask(spec, cfg.retries),
        questions=cfg.analyst_questions,
        fetch_content=fetch_for_analyst(cfg),
        log=lambda msg: log(f"{spec.label:22}{msg}"),  # models run in parallel: tag each line
        **budget,
    )
    try:
        out = agent.run(base.raw, refs, max_age_days=cfg.max_age_days)
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"[:300]
        return result, None
    result.seconds, result.input_tokens, result.output_tokens = out.seconds, out.input_tokens, out.output_tokens
    result.cost = cost_of(spec, out.input_tokens, out.output_tokens)
    result.raw = normalise_citations(out.text)
    result.brief = link_citations(result.raw, refs)
    result.metrics = evaluate(result.raw, refs, ANALYST_SECTIONS)
    result.error = next((s.note for s in out.steps if s.note.startswith("unresolved")), "")
    return result, out


def run_analysts(results, inputs, cfg: Config, log: Log = print):
    """
    Run the analyst agent with every model in cfg.analyst_models, on the same brief.
    Returns {label: (BriefResult, AnalystResult or None)}.
    """
    if not cfg.analyst_models:
        return {}
    briefs = {r.label: r for r in results if r.raw and not r.error and "[analyst agent]" not in r.label}
    if not briefs:
        log("Analyst agent skipped: no successful brief to build on.")
        return {}
    base_label = cfg.analyst_on or next(label for label in results_table(results).index if label in briefs)
    if base_label not in briefs:
        raise ValueError(f"analyst_on {base_label!r} has no successful brief. Briefs: {', '.join(briefs)}")

    local = ollama_models()
    specs = []
    for spec in map(get_spec, cfg.analyst_models):
        ready, status = check_model(spec, local)
        if ready:
            specs.append(spec)
        else:
            log(f"Skipping {spec.label}: {status}")
    log(f"Analyst agent on the brief by {base_label}: {', '.join(s.label for s in specs) or 'no model ready'}")

    runs = {}
    with ThreadPoolExecutor(max_workers=max(len(specs), 1)) as pool:  # API calls mostly wait: run them together
        for result, out in pool.map(lambda s: run_analyst(briefs[base_label], s, inputs, cfg, log), specs):
            runs[result.label] = (result, out)
    return runs


def analysis_markdown(label, result, out):
    """The agent's plan, the stories it read and its analysis, as Markdown."""
    if out is None:
        return f"# {label}\n\n**Failed:** {result.error}"
    plan = "\n".join(f"{n}. {q.get('question', '')} {''.join(f'[{s}]' for s in q.get('stories', []))}"
                     for n, q in enumerate(out.plan.get("questions", []), 1))
    return (f"# {label}\n\n**Questions the agent chose**\n\n{plan}\n\n"
            f"**Stories read in full:** {', '.join(out.stories) or 'none'}\n\n{result.brief}")


# ---------------------------------------------------------------------------
# 10. Save
# ---------------------------------------------------------------------------


def save_results(results, items, folder=BRIEFS_DIR, inputs=None, research_stats=None):
    """
    Write each brief to Markdown (and JSON, in structured mode), the comparison table and the consolidated items to CSV.
    inputs, research_stats: also save the digests the models got and what the research step did.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{date.today():%Y-%m-%d}"
    for r in results:
        name = f"intelligence_brief_{stamp}_" + re.sub(r"[^a-z0-9]+", "_", r.label.lower()).strip("_")
        if r.brief:
            (folder / f"{name}.md").write_text(r.brief, encoding="utf-8")
        if r.data:
            (folder / f"{name}.json").write_text(json.dumps(r.data, indent=2, ensure_ascii=False), encoding="utf-8")
    results_table(results).to_csv(folder / f"intelligence_model_comparison_{stamp}.csv", encoding="utf-8-sig")
    pd.DataFrame([
        {
            "id": i.id, "is_new": i.is_new, "group": group_of(i),
            "companies": "; ".join(sorted(i.companies)), "published": i.published, "source": i.source,
            "publisher": i.publisher, "title": i.title, "url": i.url, "country": i.country,
            "topics": "; ".join(i.topics), "also_in": "; ".join(i.also_in), "summary": i.summary,
        }
        for i in items
    ]).to_csv(folder / f"intelligence_items_{stamp}.csv", index=False, encoding="utf-8-sig")
    for name, (digest, _) in (inputs or {}).items():
        (folder / f"digest_{stamp}_{name}.md").write_text(digest, encoding="utf-8")
    if research_stats:
        (folder / f"research_{stamp}.json").write_text(
            json.dumps(research_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------


@dataclass
class Run:
    """Everything one run produced, for the notebook or run.py to show."""
    cfg: Config
    items: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    results: list[BriefResult] = field(default_factory=list)
    research_stats: dict = field(default_factory=dict)
    analyst_runs: dict = field(default_factory=dict)
    folder: Path | None = None

    @property
    def table(self):
        return results_table(self.results)


class NothingToDo(Exception):
    """No model is ready, or no stories were found: there is nothing to brief on."""


def run_pipeline(cfg: Config | None = None, log: Log = print) -> Run:
    """Collect, research, write the briefs, run the analyst agent (if asked) and save (if asked)."""
    cfg = cfg or Config()
    run = Run(cfg)
    selection, chosen = model_table(cfg)
    for label, row in selection[selection.run == "SKIPPED"].iterrows():
        log(f"Skipping {label}: {row.status}")
    if not chosen:
        raise NothingToDo("No model is ready to run: choose one with --models, or fix the status shown above.")

    news, promos = collect_all(cfg.companies, cfg.max_age_days, cfg.max_per_source, cfg.include_promos,
                               cfg.promo_countries)
    log(f"{len(news.counts)} sources, {len(news.items)} unique stories, {len(news.new_items)} new"
        + (f"  | failed sources: {', '.join(news.errors)}" if news.errors else ""))
    for company in cfg.companies:
        stories = news.by_company(company)
        log(f"  {LABELS[company]:6} {len(stories):4} stories, {sum(i.is_new for i in stories):4} new")
    if promos is not None:
        log(f"Rappi promotions in force or upcoming: {len(promos.items)}")

    items = consolidate(news, promos, only_new=cfg.only_new)
    if not items:
        raise NothingToDo("No new stories since the last run." if cfg.only_new else "No stories found.")
    log(f"Consolidated: {len(items)} items")

    digests = {m.digest for m in chosen}
    items, run.research_stats = research_step(items, digests, cfg, log)
    if "full" in digests and not (cfg.read_articles and run.research_stats["read"]):
        # page text instead of facts, only for the full digest; promotions already carry their terms
        found = add_article_contents([i for i in items if not isinstance(i, PromoItem)],
                                     max_gnews=cfg.max_articles, rank=_priority)
        log(f"Google News links: {found['gnews_resolved']} resolved, {found['gnews_failed']} not")
    run.items = items
    run.inputs = prepare_inputs(items, digests, compact_items=cfg.compact_items)
    log(" | ".join(f"{name} digest: ~{len(text) // 4:,} tokens" for name, (text, _) in run.inputs.items()))
    log("Running: " + ", ".join(m.label for m in chosen) + " | output: " + ("JSON" if cfg.structured else "Markdown"))

    run.results = compare(chosen, run.inputs, max_age_days=cfg.max_age_days, structured=cfg.structured,
                          retries=cfg.retries, on_done=lambda r: log(f"{r.label:24} {r.seconds:6.1f}s  {r.error or 'ok'}"))

    run.analyst_runs = run_analysts(run.results, run.inputs, cfg, log)
    run.results += [r for r, _ in run.analyst_runs.values()]

    if cfg.save:
        run.folder = save_results(run.results, run.items, cfg.out_dir, inputs=run.inputs,
                                  research_stats=run.research_stats)
        log(f"Saved to {run.folder.resolve()}")
    return run
