"""
Rappi market-intelligence brief, research edition: the whole pipeline as a module.

This is the code that used to live in rappi_deep_research.ipynb, so the brief can run without
Jupyter: from a terminal (run.py), from the web app (rappi_app.py) or from the notebook, which
now only sets the options and shows the results.

    collect()            the news (rappi_scraper.py)
    research_step()  7b  follow-up searches, articles read into a claims ledger, identifier
                         searches, original reports vs copies, contradictions (research.py)
    prepare_inputs() 7   the numbered digests ([S1], [S2], ...) each model gets
    compare()        7   every chosen model writes a brief, in parallel
    results_table()  7   one row per model: cost, citations, coverage
    save_results()   9   briefs/, named by date (Markdown, JSON, digests, claims, research log)
    save_docx()      9   the briefs as Word documents

    run_pipeline(cfg)    all of the above, in order

Every setting is a field of Config. Change a default here, pass flags to run.py, or build a
Config in the notebook. Prompts (SYSTEM_PROMPT, user_prompt) and the model catalogue (MODELS)
are edited here: the notebook, run.py and the web app all read them from this file.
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

import embeddings  # multilingual sentence embeddings: same story, same claim, in other words
import research
import rappi_scraper
from rappi_scraper import (DEFAULT_DB, PromoItem, add_article_contents, build_digest, collect, collect_promos,
                           deduplicate, export_promos_csv, link_citations)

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
    """Every option of a run. The defaults are the notebook's old sections 1 and 3."""

    # --- News ---
    max_age_days: int = 14              # how far back to look
    max_per_source: int | None = None   # None: keep every story from each source (or an int, e.g. 15)
    only_new: bool = False              # True: brief only on stories not seen in earlier runs (rappi_intel.db)
    compact_items: int = 40             # headlines given to local models (their context window is small)
    include_promos: bool = True         # add every Rappi promotion in force (its terms, one line each) to the digest
    promo_countries: tuple[str, ...] | None = ("MX",)  # promos.rappi.com pages to read, or None for all
    # Digest trimming (full digest only; see trim_digest_items). Unread headlines outside Mexico are much of the
    # digest's tokens and are rarely cited: keep the most relevant few per topic.
    foreign_headlines_per_group: int | None = 15  # None = keep them all
    merge_similar_headlines: bool = True  # fold near-identical unread headlines into one line ("+2 similar")
    foreign_claims_per_item: int | None = 5  # claims shown per article read from outside Mexico (None = all)
    use_embeddings: bool = True         # a multilingual model (embeddings.py) spots reworded headlines and repeated
                                        # claims, and spreads the articles read over different stories. False, or
                                        # sentence-transformers not installed: word overlap only
    structured: bool = False            # True: models return JSON (schema in section 6), also saved as .json

    # --- Models (labels from MODELS) ---
    models: list[str] = field(default_factory=lambda: ["Gemini 3.1 Flash-Lite", "Llama 3.2 3B (local)"])
    skip_unavailable: bool = True       # skip chosen models whose API key is missing or that aren't pulled in Ollama
    retries: int = 2                    # extra tries when a model fails or returns an empty answer (each is billed)

    # --- Research step (section 7b; ideas from llm_osint) ---
    fast_model: str = "Gemini 3.1 Flash-Lite"  # cheap model that plans the searches and reads the articles
    deep_dive_queries: int = 4          # follow-up searches per round (0 = off)
    deep_dive_rounds: int = 2           # round 1 plans from headlines; rounds 2+ search identifiers from the articles
    deep_dive_per_query: int = 8        # most stories kept from each follow-up search
    read_articles: bool = True          # the fast model reads the articles into a claims ledger; False: raw text
    max_articles: int = 40              # most articles read by the fast model, the most relevant first
    article_fields: list[str] = field(default_factory=lambda: list(research.ARTICLE_FIELDS))
    use_cache: bool = True              # reuse fetched pages and fast-model answers from ./cache (reruns are free)

    # --- Output ---
    save: bool = True
    save_docx: bool = True              # also write each brief as a Word document (needs python-docx)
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
    effort: str | None = None     # anthropic only: low | medium | high | xhigh | max (None = the model's default).
                                  # Sets how much the model thinks; hidden thinking is billed as output tokens


# Prices: USD per 1M tokens, standard (uncached) rates, given as (input, output).
#   input  = what we send: mostly the news digest
#   output = what the model writes: the brief. Output usually costs 4-8x more than input
# "~$X a brief" assumes ~35k input + ~8k output tokens (EST_TOKENS).
# Cheap starter set (Haiku + DeepSeek + Llama): ~3 cents a run. Every paid model once: ~$0.53, more than half of it Opus.
# Check prices on each provider's pricing page before relying on the cost column; set None if unsure.
MODELS: list[ModelSpec] = [
    # --- Paid APIs ---------------------------------------------------------
    ModelSpec("GPT-4.1 mini", "openai", "gpt-4.1-mini", 0.40, 1.60),              # mid-range, no reasoning. ~$0.027 a brief
    ModelSpec("GPT-5.4 mini", "openai", "gpt-5.4-mini"),                          # reasoning model; no price set
    # Effort is set explicitly: Sonnet defaults to "high", where ~70% of a brief's output tokens were hidden
    # thinking (market brief, 16 Dec). Opus already defaults to "medium"; written out so a model change can't raise it.
    ModelSpec("Claude Opus 5.5", "anthropic", "claude-opus-5-5", 4.00, 20.00, effort="medium"),    # the expensive one. ~$0.30 a brief
    ModelSpec("Claude Sonnet 5.5", "anthropic", "claude-sonnet-5-5", 2.00, 10.00, effort="medium"),  # half of Opus. ~$0.15 a brief
    # Rises to $0.50/$2.50 only past 100K input tokens in one request; the digest is ~35K. ~$0.008 a brief
    ModelSpec("Claude Haiku 5.5", "anthropic", "claude-haiku-5-5", 0.10, 0.50),
    ModelSpec("Gemini 3.1 Flash-Lite", "gemini", "gemini-3.1-flash-lite"),        # no price set: add it to count it
    ModelSpec("DeepSeek V3 (chat)", "deepseek", "deepseek-chat", 0.28, 0.42),     # very low output price. ~$0.013
    # --- Local, through Ollama: free in money, slow; compact digest (short context windows) ---
    ModelSpec("Llama 3.2 3B (local)", "ollama", "llama3.2", 0, 0, digest="compact"),
]

# Gemini and DeepSeek offer OpenAI-compatible endpoints: one openai client, another base_url and key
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
    """The ModelSpec with this label; ValueError if there is none."""
    spec = next((m for m in MODELS if m.label == label), None)
    if spec is None:
        raise ValueError(f"Unknown model {label!r}: choose one of {', '.join(m.label for m in MODELS)}")
    return spec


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
    """
    Claude. max_tokens is required; stop_reason is checked so a refusal or a brief cut off by the
    token limit is an error, not a short answer. Opus and Sonnet ask for server-side fallback.
    """
    client = _anthropic_client()
    kwargs = dict(
        model=spec.model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    output_config = {}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    if spec.effort:
        output_config["effort"] = spec.effort
    if output_config:
        kwargs["output_config"] = output_config
    if spec.model in CLAUDE_FALLBACK_MODELS:
        response = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
        )
    else:
        response = client.messages.create(**kwargs)
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise RuntimeError(f"Claude declined the request ({getattr(details, 'category', 'no category')})")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Output hit max_tokens before the brief was finished")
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
    """
    Ollama's native /api/chat, which lets us set num_ctx. Ollama silently drops the start of a
    prompt longer than num_ctx, so the size is estimated first and a clear error raised instead.
    """
    available = ollama_models()
    if available is None:
        raise RuntimeError(f"Ollama is not running at {OLLAMA_URL} (start it with `ollama serve`)")
    if spec.model not in available:
        raise RuntimeError(f"Model not pulled: run `ollama pull {spec.model}`")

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
    """One model call, whatever the provider: (text, input_tokens, output_tokens)."""
    return _CALLERS[spec.provider](spec, system, user, schema=schema)


# ---------------------------------------------------------------------------
# 5. Check the chosen models
# ---------------------------------------------------------------------------

KEY_ENV = {provider: env for provider, (_, env) in OPENAI_COMPATIBLE.items()} | {"anthropic": "ANTHROPIC_API_KEY"}
EST_TOKENS = {"full": (35_000, 8_000), "compact": (2_500, 1_500)}  # rough (input, output) tokens per brief


def check_model(spec, local=None):
    """
    (ready, status) for one model: is its API key in .env, or, for a local model, is Ollama
    running with it pulled? It can't see an account's balance or the free RAM.
    local: ollama_models(), when already known.
    """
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
    """USD for these tokens, or None when the model has no price."""
    if spec.price_in is None or spec.price_out is None:
        return None
    return (tokens_in * spec.price_in + tokens_out * spec.price_out) / 1e6


def estimate(spec):
    """Rough cost of one brief with this model (EST_TOKENS), or None."""
    cost = cost_of(spec, *EST_TOKENS[spec.digest])
    return round(cost, 4) if cost is not None else None


def model_table(cfg: Config):
    """
    (table, chosen): one row per model in MODELS (run = yes, SKIPPED or -), and the
    ModelSpecs that will run. An unknown label in cfg.models raises ValueError.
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
        rows.append({"model": m.label, "run": "yes" if runs else ("SKIPPED" if wanted else "-"), "status": status,
                     "provider": m.provider, "digest": m.digest, "est_cost_usd": estimate(m)})
    return pd.DataFrame(rows).set_index("model"), chosen


def research_estimate(cfg: Config):
    """Rough cost of the research step in USD (None if the fast model has no price)."""
    spec = get_spec(cfg.fast_model)
    articles = cfg.max_articles if cfg.read_articles else 0
    queries, rounds = cfg.deep_dive_queries, cfg.deep_dive_rounds
    # rounds 2+ search identifiers and read up to half as many new articles again
    if articles and queries:
        articles += min(queries * cfg.deep_dive_per_query, max(articles // 2, 1)) * max(rounds - 1, 0)
    cost = cost_of(spec, articles * 4_000 + (3_000 if queries and rounds else 0), articles * 400 + 150)
    return round(cost, 4) if cost is not None else None


def research_status(cfg: Config):
    """One line on the research step's fast model: ready or not, and its estimated cost."""
    spec = get_spec(cfg.fast_model)
    ready, status = check_model(spec)
    cost = research_estimate(cfg)
    return (f"Research step: {spec.label} ({status})"
            + (f" | estimated ~${cost:.3f}, less when pages are cached" if cost is not None else " | no price set")
            + ("" if ready else " -> it will be SKIPPED"))


# ---------------------------------------------------------------------------
# 6. Prompts
# ---------------------------------------------------------------------------
# The system prompt is kept free of dates and other run-specific text, so providers can cache it.
# The [S12] ids: cheap to write, easy to check (does S12 exist?), and link_citations() turns them
# back into links, so the models never copy URLs (or make them up).

SYSTEM_PROMPT = """
You are a senior market-intelligence analyst at a technology delivery company in Mexico.
You receive recent material about Rappi, one of the leading delivery super-apps in Mexico, collected from many
sources: Mexican, Colombian and global press, plus Rappi's own promotion terms and conditions. Each item has an id like [S12], publisher, date, country, topic tags,
competitors mentioned, and how many other outlets ran the same headline. Items marked NEW were not seen
in earlier runs.
Write a concise market-intelligence brief in English, in Markdown, for the company's leadership.
Rules:
- Use only facts in the provided material; do not invent numbers, dates or events.
- End each point with the id(s) of the items it comes from, e.g. [S3][S12]. Do not write URLs,
  a list of sources or a signature: links are added automatically.
- Cite at most 3 ids per point: the primary sources. Prefer, in order, the official source or the party
  itself (government, court, the company's own announcement), the original report over its copies (never
  two outlets of one original report), and the outlet that broke the story. Many outlets carrying a story
  is reach, not evidence: don't list them all.
- Translate Spanish headlines into English.
- Many items are headlines only (no article text): report them as headlines, and don't infer details they don't state.
- Ignore items that are not really about Rappi (passing mentions in lists of apps, coupon-aggregator posts,
  unrelated crime stories),
  and merge items that describe the same story.
- Report each story once, in the section where it fits best; only the executive summary may repeat it.
  Market implications and Signals to watch add analysis: they may refer back to a story in a few words, with its id,
  but must not restate its facts.
- Each read story shows "story K3: 4 outlets, 1 original report": outlets whose texts are copies of one another
  (often a wire piece or a Rappi press release) count as ONE source. Weigh stories by original reports, not by
  outlets, and treat an item marked COPY as the same source as its original. Stories marked NEW deserve more weight.
  "Same headline in N other outlets" (on stories not read) is reach, not confirmation.
- Items from sources promos_* (publisher "Rappi (T&C)") are Rappi's own legal terms for its promotions: primary
  evidence of its pricing, not press coverage. Their first line gives the validity window ("Vigencia"), the benefit,
  coupon codes ("Cupón"), the brand that funds the offer ("Aliado"), the target users ("Para") and caps ("Tope").
  Say when a brand partner funds an offer, and give its end date.
- Argentina's "Ley Rappi", for example, is an Argentine bill, not Mexican news: decide the country from the text.
- Under some items you get the article's claims, each with who makes it ("Rappi (company) says: ...",
  "IMSS (government) says: ...", "reported by <outlet>: ..."), and "based on: press release (Rappi)" when the
  article rests on one. Keep the attribution in the brief: write "Rappi says...", "Rappi projects...",
  "IMSS reports...", "bus operators claim...". Never state a company's, union's or government's claim as plain
  fact, and treat a story that rests only on Rappi's word as Rappi's claim.
- A country written with a question mark, e.g. "MX?", is unverified: it only says which Google News edition's
  search found the story, not where it happens. Put such a story under Mexico only if its text shows it is about Mexico;
  stories marked CR, CL, US, ... are not Mexican, even when written in Spanish.
- The write-up separates what is known from what is not:
  State something as plain fact only when two or more INDEPENDENT sources report it (different original reports,
  not copies of each other); everything else is a claim: attribute it.
  Possible explanations are your hypotheses, for the outstanding questions or for what the news means: word them
  as hypotheses ("may", "one explanation is") and cite what they rest on.
  Outstanding questions are what the sources leave open. When the material ends with "Outstanding questions:
  figures and dates that disagree", put each one there with both sides and who says each. Never pick one figure,
  and don't state a disputed figure as fact anywhere in the brief.
- A claim ending "(also reported in [S9])" was found in those other articles too, so it is listed once; it counts as
  confirmed only if those are independent reports, not copies. "N more claims listed under [S3]" on an item means
  its article repeats claims already listed there.
- Items from deepdive_* sources come from follow-up searches on the main stories.
""".strip()

# evaluate() counts how many of these the brief has: update it if you rename a section
SECTIONS = ["executive summary", "mexico", "promotions", "rappi latam", "implications",
            "possible explanations", "outstanding questions", "signals to watch"]


def user_prompt(digest, max_age_days=14, today=None):
    today = today or date.today()
    return f"""Today is {today:%Y-%m-%d}. Here is the latest Rappi material (news from the last {max_age_days} days, plus Rappi's promotion terms):

{digest}

Write the brief with these sections:
1. **Executive summary**: 3-5 bullets on what matters most for the delivery and mobility market in Mexico.
2. **Mexico**: the brief's focus, and its longest section, with subsections for regulation and legal, couriers
   (rappitenderos), restaurants and delivery, Turbo and quick commerce, technology and optimisation (dispatch and
   order batching, routing and delivery times, AI in ordering and support, delivery robots and drones, and what
   they mean for cost per order and speed), fintech (RappiCard, RappiPay), competition with DiDi Food/Uber Eats/others,
   and safety. Skip empty subsections.
3. **Promotions and pricing**: what Rappi offers Mexican users now, from its T&C and the news: discounts and
   coupons, free delivery, cashback and credits, Pro / Pro Black membership deals, RappiCard offers.
   Say which brands fund them and when they end.
4. **Rappi LatAm and corporate**: other markets (Colombia, Argentina, Brazil, ...), funding, IPO, leadership,
   product and technology.
5. **Market implications**: threats and opportunities for delivery and mobility companies in Mexico, e.g. offers
   competitors could match or undercut.
6. **Possible explanations**: hypotheses that could explain the outstanding questions or the main stories,
   worded as hypotheses.
7. **Outstanding questions**: figures and dates that disagree between sources (both sides, who says each),
   and important claims that rest on a single party.
8. **Signals to watch**: what to follow up on next.

Length: about 1,500 words in all, one or two sentences per bullet. Keep the most important stories and merge
the rest into fewer bullets rather than listing every item: leadership reads this in ten minutes.

Every bullet must end with the ids of the items it is based on, for example:
- Mexico's tax reform for app workers raises costs for Rappi and Uber. [S2][S7]
"""


# ---- Structured output (Config.structured = True) ----------------------------
# Brief describes the JSON we want and checks the reply. Its JSON Schema goes to every provider, which
# constrains its output to it (DeepSeek only has a plain JSON mode: there Pydantic's check matters most).
# extra="forbid" makes the schema say additionalProperties: false, which strict schema modes require.

class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="One sentence in English, without ids or URLs")
    sources: list[str] = Field(description='Ids of the news items it is based on, e.g. ["S3", "S12"]')


class MexicoPoint(Point):
    topic: Literal["regulation and legal", "couriers", "restaurants and delivery", "turbo and quick commerce",
                   "technology and optimisation", "fintech", "competition", "safety"]


class PromoPoint(Point):
    topic: Literal["discounts and coupons", "free delivery", "cashback and credits", "membership",
                   "fintech offers", "sweepstakes and games"]
    ends: str = Field(description='End date of the offer as YYYY-MM-DD, or "" if not stated')


class LatamPoint(Point):
    topic: Literal["colombia", "argentina", "brazil", "other markets", "corporate and funding",
                   "product and technology"]


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    executive_summary: list[Point] = Field(description="3-5 points on what matters most for the delivery and mobility market in Mexico")
    mexico: list[MexicoPoint] = Field(description="The focus: Rappi in Mexico")
    promotions: list[PromoPoint] = Field(description="Rappi's offers to Mexican users, from its T&C and the news")
    rappi_latam: list[LatamPoint] = Field(description="Other markets and corporate news")
    threats: list[Point] = Field(description="Threats for delivery and mobility companies in Mexico")
    opportunities: list[Point] = Field(description="Opportunities for delivery and mobility companies in Mexico")
    possible_explanations: list[Point] = Field(description="Hypotheses that could explain the outstanding questions "
                                                           "or the main stories, worded as hypotheses")
    outstanding_questions: list[Point] = Field(description="Figures or dates that disagree between sources (both sides, "
                                                           "with who says each), and key claims resting on one party")
    signals_to_watch: list[Point] = Field(description="What to follow up on next")


BRIEF_SCHEMA = Brief.model_json_schema()

# Same rules as SYSTEM_PROMPT; only the output format and the way to cite change.
STRUCTURED_SYSTEM_PROMPT = SYSTEM_PROMPT.replace("in English, in Markdown,", "in English, as JSON,").replace(
    "End each point with the id(s) of the items it comes from, e.g. [S3][S12].",
    'Put the id(s) of the items each point comes from in its "sources" list, e.g. ["S3", "S12"].',
)
assert STRUCTURED_SYSTEM_PROMPT.count("JSON") == 1 and "[S3][S12]" not in STRUCTURED_SYSTEM_PROMPT


def structured_prompt(digest, max_age_days=14, today=None):
    today = today or date.today()
    return f"""Today is {today:%Y-%m-%d}. Here is the latest Rappi material (news from the last {max_age_days} days, plus Rappi's promotion terms):

{digest}

Return the brief as one JSON object that follows this schema:
{json.dumps(BRIEF_SCHEMA)}

Every point needs at least one source id. Use an empty list for a section with no news.
"""


# ---------------------------------------------------------------------------
# 7. Digests, scoring and running the models
# ---------------------------------------------------------------------------


def _priority(item):
    """Score used to pick the most relevant stories: for the compact digest, and for what the research step reads.
    Delivery in Mexico (restaurants, Turbo and quick commerce, couriers, how delivery is run) is the focus."""
    delivery = {"delivery_restaurants", "quick_commerce", "couriers", "delivery_tech"}
    return (
        4 * bool(delivery & set(item.topics))  # the focus: read first
        + 2 * ("delivery_tech" in item.topics)  # how delivery is run and optimised
        + 2 * (item.country == "MX")
        + 2 * bool(item.competitors)
        + min(item.original_reports, 3)  # independent reports, not copies (set by the research step)
        + item.is_new
        + item.source.startswith("promos_")  # Rappi's own T&C
    )


def _by_date(items):
    return sorted(items, key=lambda i: i.date.timestamp() if i.date else 0, reverse=True)


_TITLE_WORD_RE = re.compile(r"[a-z0-9]{4,}")
_COMPANY_WORDS = {"didi", "rappi", "uber", "eats", "food", "indrive", "cabify"}


def _title_words(item):
    """Content words of a headline, without accents and company names, for spotting the same story."""
    text = rappi_scraper._strip_accents(item.title or "").lower()
    return set(_TITLE_WORD_RE.findall(text)) - _COMPANY_WORDS


def _unread(item):
    """A headline with nothing under it: no claims from the fast model and no page text. Promotions carry their terms."""
    return not isinstance(item, PromoItem) and not item.claims and not item.content


def _digest_group(item):
    """The section build_digest() lists an item under: its first topic."""
    return item.topics[0] if item.topics else "other"


def trim_digest_items(items, foreign_per_group=15, merge_similar=True, threshold=0.6):
    """
    Fewer, denser lines for the full digest, without dropping anything a model read:
      - unread headlines of one story in the same section fold into the most relevant one, which then says
        "+N similar headlines": word overlap >= threshold, or, with embeddings, the same meaning in other words or
        another language (embeddings.SAME_STORY, guarded by embeddings.compatible);
      - unread headlines outside Mexico (verified foreign, or found only via a non-MX edition) are capped at
        `foreign_per_group` per section, the most relevant first (food delivery scores highest in _priority).
    Read articles and Mexican or MX-edition stories are always kept.
    Returns (kept items, {url: number of similar headlines folded into it}).
    """
    ranked = sorted(items, key=_priority, reverse=True)
    unread = [i for i in ranked if _unread(i)] if merge_similar else []
    vectors = embeddings.embed([i.title for i in unread]) if unread else None
    vector_of = {id(i): v for i, v in zip(unread, vectors)} if vectors is not None else {}
    kept, similar, words_by_group, matchers, foreign = [], {}, {}, {}, {}
    for item in ranked:
        group = _digest_group(item)
        if merge_similar and _unread(item):
            words = _title_words(item)
            match = next((k for k, w in words_by_group.get(group, [])
                          if words and w and len(words & w) / len(words | w) >= threshold), None)
            matcher = matchers.setdefault(group, embeddings.Matcher(embeddings.SAME_STORY))
            if match is None and id(item) in vector_of:  # reworded or translated: the embeddings see it
                match = matcher.find(vector_of[id(item)], item.title)
            if match is not None:
                similar[match.url] = similar.get(match.url, 0) + 1
                continue
            words_by_group.setdefault(group, []).append((item, words))
            if id(item) in vector_of:
                matcher.add(item, vector_of[id(item)], item.title)
        if foreign_per_group is not None and _unread(item) and item.country != "MX":
            if foreign.get(group, 0) >= foreign_per_group:
                continue
            foreign[group] = foreign.get(group, 0) + 1
        kept.append(item)
    order = {id(i): n for n, i in enumerate(items)}  # back to the collection order (newest first)
    kept.sort(key=lambda i: order[id(i)])
    return kept, similar


def prepare_inputs(items, digests, compact_items=40, foreign_per_group=15, merge_similar=True, foreign_claims=5):
    """
    Build only the digests the chosen models need, once, so every model gets exactly the same input:
      full    - the items, with article text or claims (paid APIs). Trimmed first (trim_digest_items:
                foreign_per_group, merge_similar), and articles from outside Mexico show at most
                `foreign_claims` claims each
      compact - the most relevant `compact_items` headlines, no article text (local models)
    Returns {"full": (digest, refs), "compact": (digest, refs)} for the digests asked for.
    """
    inputs = {}
    if "full" in digests:
        kept, similar = trim_digest_items(items, foreign_per_group, merge_similar)
        inputs["full"] = build_digest(kept, with_content=True, similar=similar, foreign_claims=foreign_claims)
    if "compact" in digests:
        top = sorted(items, key=_priority, reverse=True)[:compact_items]
        inputs["compact"] = build_digest(top, with_content=False)
    return inputs


@dataclass
class BriefResult:
    label: str
    digest: str
    brief: str = ""               # model output with [S12] ids turned into links
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    error: str = ""
    metrics: dict = field(default_factory=dict)
    data: dict | None = None      # the brief as JSON (structured mode only)


# Sections where repeating a story is fine: the executive summary restates the main ones, and explanations
# and questions point back to the stories they are about.
REPEATS_OK_IN = ("summary", "explanations", "questions")
_BULLET = re.compile(r"\s*([-*•]|\d+\.)\s+\S")


def find_repeats(text, skip=REPEATS_OK_IN):
    """
    Ids cited in more than one bullet, outside the skipped sections, with where each one shows up:
    {"S12": ["Mexico > Regulation and legal", "Signals to watch"], ...}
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
        ids = dict.fromkeys(re.findall(r"\[(S\d+)\]", line))
        if not ids or any(s in part.lower() for part in path.values() for s in skip):
            continue
        for i in ids:
            places.setdefault(i, []).append(" > ".join(list(path.values())[-2:]) or "(no heading)")
    return {i: p for i, p in places.items() if len(p) > 1}


def evaluate(text, refs):
    """Automatic quality checks that need no extra LLM call."""
    bullets = [l for l in text.splitlines() if _BULLET.match(l)]
    cited = sum(bool(re.search(r"\[S\d+\]", l)) for l in bullets)
    ids = re.findall(r"\[(S\d+)\]", text)
    unique = {i for i in ids if i in refs}
    lowered = text.lower()
    share = lambda test: round(100 * sum(test(refs[i]) for i in unique) / len(unique)) if unique else 0  # noqa: E731
    return {
        "bullets": len(bullets),
        "cited_bullets_pct": round(100 * cited / len(bullets)) if bullets else 0,
        "invalid_citations": sum(i not in refs for i in ids),
        "stories_cited": len(unique),
        # MX only when the story or the outlet says so: a Google News edition is not a location
        "mexico_pct": share(lambda item: item.country == "MX" and item.country_verified),
        "unverified_country_pct": share(lambda item: not item.country_verified),
        "sections": sum(s in lowered for s in SECTIONS),
        "cited_in_several_places": len(find_repeats(text)),
        "words": len(text.split()),
    }


def _parse_brief(raw):
    """Check a JSON reply against Brief. Some models wrap the JSON in ```json fences: keep only the object."""
    return Brief.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])


def to_markdown(brief):
    """Render a Brief as Markdown with [S12] ids, so link_citations() and evaluate() work as in Markdown mode."""
    def bullets(points):
        return [f"- {p.text} " + "".join(f"[{s.strip('[] ')}]" for s in p.sources) for p in points]

    def promo_bullets(points):
        return [f"- {p.text}" + (f" (until {p.ends})" if p.ends else "") + " "
                + "".join(f"[{s.strip('[] ')}]" for s in p.sources) for p in points]

    def by_topic(points, render=bullets):
        lines = []
        for topic in dict.fromkeys(p.topic for p in points):
            lines += [f"\n### {topic.capitalize()}", *render([p for p in points if p.topic == topic])]
        return lines

    return "\n".join([
        "## Executive summary", *bullets(brief.executive_summary),
        "\n## Mexico", *by_topic(brief.mexico),
        "\n## Promotions and pricing", *by_topic(brief.promotions, promo_bullets),
        "\n## Rappi LatAm and corporate", *by_topic(brief.rappi_latam),
        "\n## Market implications",
        "\n### Threats", *bullets(brief.threats),
        "\n### Opportunities", *bullets(brief.opportunities),
        "\n## Possible explanations", *bullets(brief.possible_explanations),
        "\n## Outstanding questions", *bullets(brief.outstanding_questions),
        "\n## Signals to watch", *bullets(brief.signals_to_watch),
    ])


def run_model(spec, inputs, max_age_days=14, structured=False, retries=2):
    """Call one model, time it, work out its cost and score the brief. Errors are caught, not raised."""
    digest, refs = inputs[spec.digest]
    result = BriefResult(spec.label, spec.digest)
    start = time.perf_counter()
    if structured:
        system, user, schema = STRUCTURED_SYSTEM_PROMPT, structured_prompt(digest, max_age_days), BRIEF_SCHEMA
    else:
        system, user, schema = SYSTEM_PROMPT, user_prompt(digest, max_age_days), None

    def attempt():
        raw, tokens_in, tokens_out = call_model(spec, system, user, schema=schema)
        if structured and raw.strip():
            _parse_brief(raw)  # invalid JSON raises here, so it is retried like an empty answer
        return raw, tokens_in, tokens_out

    try:
        # Retried on an empty answer, a network error or invalid JSON; not on a missing key,
        # Ollama not running or a refusal (RuntimeError), which another try can't fix.
        raw, result.input_tokens, result.output_tokens = research.call_with_retries(attempt, attempts=retries + 1)
        if structured:
            brief = _parse_brief(raw)
            result.data = brief.model_dump()
            raw = to_markdown(brief)
        result.brief = link_citations(raw, refs)
        result.metrics = evaluate(raw, refs)
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"[:300]
    result.cost = cost_of(spec, result.input_tokens, result.output_tokens)  # also for runs that failed after the call
    result.seconds = round(time.perf_counter() - start, 1)
    return result


def compare(models, inputs, max_age_days=14, workers=4, on_done=None, structured=False, retries=2):
    """
    Run the given models on the same inputs and return results in the same order.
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
        cloud = {m.label: pool.submit(run, m) for m in models if m.provider != "ollama"}
        local = {m.label: run(m) for m in models if m.provider == "ollama"}
        return [local[m.label] if m.label in local else cloud[m.label].result() for m in models]


def results_table(results):
    """One row per model, sorted by share of cited bullets then cost."""
    df = pd.DataFrame([
        {
            "model": r.label,
            "digest": r.digest,
            "seconds": r.seconds,
            "tokens_in": r.input_tokens,
            "tokens_out": r.output_tokens,
            "cost_usd": round(r.cost, 4) if r.cost is not None else None,
            **r.metrics,
            "error": r.error,
        }
        for r in results
    ])
    if df.empty:
        return df
    df = df.set_index("model")
    if "cited_bullets_pct" in df:
        df = df.sort_values(["cited_bullets_pct", "cost_usd"], ascending=[False, True], na_position="last")
    return df


# ---------------------------------------------------------------------------
# 7b. Research step (research.py; ideas from llm_osint and the verification newsletter)
# ---------------------------------------------------------------------------


def fast_ask(spec, retries=2):
    """ask(system, user) -> (text, tokens_in, tokens_out) with the fast model, retried, for research.py."""
    return lambda system, user: research.call_with_retries(
        lambda: call_model(spec, system, user), attempts=retries + 1)


def research_step(items, digests, cfg: Config, log: Log = print):
    """
    Between collecting the news and writing the briefs:
      1. deep dive, round 1: the fast model picks follow-up searches from the top headlines
      2. the fast model reads the articles into a claims ledger (who said what), with identifiers
      3. deep dive, rounds 2+: exact-phrase searches on those identifiers (bill, decree, case numbers, people)
      4. original reports vs copies, by comparing the outlets' texts in each story (no model call)
      5. contradictions within each story, for the brief's Outstanding questions (no model call)
    Steps 2, 4 and 5 run only when a chosen model uses the full digest. Skipped, with a message, when
    the fast model isn't ready. Returns (items, stats); stats holds what was done and what it cost.
    """
    queries, rounds = cfg.deep_dive_queries, cfg.deep_dive_rounds
    research.cache_options["enabled"] = cfg.use_cache
    stats = {"queries": [], "deep_dive_stories": 0, "read": 0, "with_facts": 0,
             "gnews_resolved": 0, "gnews_failed": 0, "tokens_in": 0, "tokens_out": 0, "cost": None, "skipped": "",
             "stories": [], "outstanding_questions": [], "ledger": {}}
    reading = cfg.read_articles and "full" in digests
    if not (queries and rounds) and not reading:
        return items, stats
    spec = get_spec(cfg.fast_model)
    ready, status = check_model(spec)
    if not ready:
        stats["skipped"] = f"{spec.label}: {status}"
        log(f"Research step skipped ({stats['skipped']})")
        return items, stats
    ask, model_key = fast_ask(spec, cfg.retries), f"{spec.provider}:{spec.model}"

    def search(planned, round_no, require_keyword=True):
        """Run follow-up searches and add their stories; returns the new items."""
        nonlocal items
        found = research.deep_dive(planned, max_age_days=cfg.max_age_days, max_per_query=cfg.deep_dive_per_query,
                                   db_path=DEFAULT_DB, round_no=round_no, require_keyword=require_keyword)
        before = {id(i) for i in items}
        items = _by_date(deduplicate(items + found.items))
        new = [i for i in items if id(i) not in before]
        stats["queries"] += planned
        stats["deep_dive_stories"] += len(new)
        for (market, query), (name, n) in zip(planned, found.counts.items()):
            log(f"  [{market}] {query}: {n} stories" + (f" (ERROR {found.errors[name]})" if name in found.errors else ""))
        log(f"Deep dive round {round_no}: {len(new)} new stories added ({len(items)} in total)")
        return new

    def plan_from_headlines(round_no):
        headlines, _ = build_digest(sorted(items, key=_priority, reverse=True)[:60], with_content=False)
        try:
            planned, tokens_in, tokens_out = research.plan_deep_dive(headlines, queries, ask, model_key,
                                                                     previous=stats["queries"])
        except Exception as e:
            log(f"Deep dive round {round_no}: planning failed ({type(e).__name__}: {e}), skipping it")
            return []
        stats["tokens_in"] += tokens_in
        stats["tokens_out"] += tokens_out
        if not planned:
            log(f"Deep dive round {round_no}: no searches could be read from the model's answer")
        return planned

    def read(batch, limit):
        # different stories first, so the reading budget isn't spent on ten versions of one story
        done = research.read_articles(embeddings.spread_out(sorted(batch, key=_priority, reverse=True)), ask, model_key,
                                      max_articles=limit, fields=cfg.article_fields)
        for key in ("read", "with_facts", "gnews_resolved", "gnews_failed", "tokens_in", "tokens_out"):
            stats[key] += done[key]
        log(f"Read {done['read']} articles with {spec.label}: {done['with_facts']} had relevant claims"
            f" (Google News links: {done['gnews_resolved']} resolved, {done['gnews_failed']} not)")

    # 1. Deep dive, round 1: follow-up searches picked from the most relevant headlines
    if queries and rounds and (planned := plan_from_headlines(1)):
        search(planned, 1)

    # 2. Read the articles: the claims ledger, and the identifiers the next rounds search on
    if reading:
        read(items, cfg.max_articles)

    # 3. Deep dive, rounds 2+: exact-phrase searches on identifiers from the articles, which find primary
    #    sources that headline-style searches miss. Without article reading there are no identifiers,
    #    so those rounds plan from the headlines again.
    for round_no in range(2, rounds + 1 if queries else 2):
        if reading:
            planned = research.identifier_queries(sorted(items, key=_priority, reverse=True), queries,
                                                  previous=stats["queries"])
            if not planned:
                log(f"Deep dive round {round_no}: no identifiers left to search")
                break
            log(f"Deep dive round {round_no}: searching identifiers from the articles")
            if new := search(planned, round_no, require_keyword=False):
                read(new, max(cfg.max_articles // 2, 1))
        elif planned := plan_from_headlines(round_no):
            search(planned, round_no)
        else:
            break

    if reading:
        # 4. Original reports vs copies: compare the outlets' texts in each story cluster
        stats["stories"] = research.find_original_reports(items)
        several = [c for c in stats["stories"] if c["outlets"] > 1]
        log(f"Original reports: {len(several)} stories ran in several outlets;"
            f" {sum(c['original_reports'] == 1 for c in several)} of them have a single original report"
            f" (the other outlets copy it); {sum(bool(i.copy_of) for i in items)} items are copies")

        # 5. Contradictions within each story: they go to the brief's Outstanding questions
        conflicts = research.find_contradictions(items)
        stats["outstanding_questions"] = [
            {k: c[k] for k in ("id", "what", "kind", "note")}
            | {"claims": [{"publisher": i.publisher or i.source, "url": i.url,
                           **{k: v for k, v in cl.items() if k != "conflict"}} for i, cl in c["claims"]]}
            for c in conflicts]
        for c in conflicts:
            log(f"  {c['id']} {c['what']}: {c['kind']}" + (f" ({c['note']})" if c["note"] else ""))
        ledger = stats["ledger"] = research.ledger_summary(items)
        log(f"Claims ledger: {ledger['claims']} claims, {ledger['claims_by_rappi']} of them Rappi's own;"
            f" {ledger['stories_on_rappi_word_only']} of {ledger['stories_with_claims']} stories rest on Rappi's word alone;"
            f" {len(conflicts)} outstanding question(s)")
        log(f"Countries: {ledger['country_from_story']} from the article, {ledger['country_from_headline']} from the headline,"
            f" {ledger['country_from_publisher']} from the outlet,"
            f" {ledger['country_unverified']} unverified (search edition only)")

    stats["cost"] = cost_of(spec, stats["tokens_in"], stats["tokens_out"])
    cost = f"${stats['cost']:.4f}" if stats["cost"] is not None else "price unknown"
    log(f"Research step: {stats['tokens_in']:,} + {stats['tokens_out']:,} tokens, {cost} (cached answers are free)")
    return items, stats


def outstanding_table(stats):
    """The research step's outstanding questions, one row per side, for the notebook."""
    return pd.DataFrame([
        {"question": q["id"], "what": q["what"], "kind": q["kind"], "note": q["note"],
         "publisher": c["publisher"], "said_by": c.get("said_by", ""), "figure": c.get("number") or c.get("event_date", "")}
        for q in (stats or {}).get("outstanding_questions", []) for c in q["claims"]
    ])


def stories_table(stats):
    """Stories carried by several outlets: how many original reports they really have."""
    rows = [{"story": s["cluster"], "outlets": s["outlets"], "original_reports": s["original_reports"],
             "unread": s["unread"], "headline": s["titles"][0]} for s in (stats or {}).get("stories", [])]
    df = pd.DataFrame(rows)
    return df.sort_values(["outlets", "original_reports"], ascending=[False, True]) if not df.empty else df


# ---------------------------------------------------------------------------
# 9. Save
# ---------------------------------------------------------------------------


def _file_name(label, stamp):
    return f"rappi_brief_{stamp}_" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def save_results(results, folder=BRIEFS_DIR, inputs=None, research_stats=None, promos=None):
    """
    Write each brief to Markdown (and JSON, in structured mode), the comparison table and the promotions
    in force (rappi_promos_<date>.csv) to CSV.
    inputs, research_stats: also save the digests the models got, every claim with who made it
    (claims_<date>.csv) and what the research step did (research_<date>.json).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{date.today():%Y-%m-%d}"
    for r in results:
        name = _file_name(r.label, stamp)
        if r.brief:
            (folder / f"{name}.md").write_text(r.brief, encoding="utf-8")
        if r.data:
            (folder / f"{name}.json").write_text(json.dumps(r.data, indent=2, ensure_ascii=False), encoding="utf-8")
    results_table(results).to_csv(folder / f"model_comparison_{stamp}.csv", encoding="utf-8-sig")
    if promos is not None:
        export_promos_csv(promos.items, folder / f"rappi_promos_{stamp}.csv")
    for name, (digest, _) in (inputs or {}).items():
        (folder / f"digest_{stamp}_{name}.md").write_text(digest, encoding="utf-8")
    if inputs and "full" in inputs:
        rows = research.claims_ledger(inputs["full"][1])
        if rows:
            pd.DataFrame(rows).to_csv(folder / f"claims_{stamp}.csv", index=False, encoding="utf-8-sig")
    if research_stats:
        (folder / f"research_{stamp}.json").write_text(
            json.dumps(research_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


# ---- Word (.docx): python-docx, with clickable citation links ----------------

# [text](url) or [text](url "hover text") (the second form is the numbered links link_citations() writes)
_INLINE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"([^\"]*)\")?\)|\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`")


def _add_link(paragraph, text, url, bold=False, italic=False, tooltip=None):
    """python-docx has no API for hyperlinks, so the XML element is built here."""
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    if tooltip:
        link.set(qn("w:tooltip"), tooltip)
    run, props = OxmlElement("w:r"), OxmlElement("w:rPr")
    for tag, value in (("w:color", "0563C1"), ("w:u", "single")):
        element = OxmlElement(tag)
        element.set(qn("w:val"), value)
        props.append(element)
    for tag, on in (("w:b", bold), ("w:i", italic)):
        if on:
            props.append(OxmlElement(tag))
    run.append(props)
    text_element = OxmlElement("w:t")
    text_element.text = text
    text_element.set(qn("xml:space"), "preserve")
    run.append(text_element)
    link.append(run)
    paragraph._p.append(link)


def _add_inline(paragraph, text, bold=False, italic=False):
    """Write Markdown inline text into a paragraph: links, **bold**, *italic*, `code`."""
    position = 0
    for match in _INLINE.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position:match.start()])
            run.bold, run.italic = bold or None, italic or None
        link_text, url, tooltip, strong, emphasis, code = match.groups()
        if url:
            _add_link(paragraph, link_text, url, bold, italic, tooltip)
        elif strong:
            _add_inline(paragraph, strong, True, italic)
        elif emphasis:
            _add_inline(paragraph, emphasis, bold, True)
        else:
            run = paragraph.add_run(code)
            run.font.name = "Consolas"
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        run.bold, run.italic = bold or None, italic or None


def _add_table(doc, rows):
    """A Markdown table (list of '| a | b |' lines) as a Word table."""
    cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    cells = [row for row in cells if not all(re.fullmatch(r":?-{3,}:?", c) for c in row)]  # drop |---|
    table = doc.add_table(rows=len(cells), cols=max(len(row) for row in cells))
    table.style = "Table Grid"
    for i, row in enumerate(cells):
        for j, value in enumerate(row):
            _add_inline(table.cell(i, j).paragraphs[0], value, bold=(i == 0))


def markdown_to_docx(text, title, subtitle=""):
    """
    Turn a brief's Markdown into a Word document. Handles what the briefs use:
    headings, bullets (nested), numbered lists, quotes, tables, links, bold, italic.
    """
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    doc.core_properties.title = title
    lines = text.strip().splitlines()
    first = re.match(r"#\s+(.*)", lines[0]) if lines else None
    doc.add_heading(first.group(1) if first else title, level=0)  # the brief's own title, if it has one
    if first:
        lines = lines[1:]
    if subtitle:
        run = doc.add_paragraph().add_run(subtitle)
        run.italic, run.font.size, run.font.color.rgb = True, Pt(9), RGBColor(0x59, 0x59, 0x59)

    levels = [len(m.group(1)) for l in lines if (m := re.match(r"(#{1,6})\s", l))]
    top = min(levels, default=1)  # the brief's biggest heading becomes Heading 1
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indent = (len(line) - len(line.lstrip())) // 2
        if not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            pass  # blank lines and --- rules: headings already separate the sections
        elif heading := re.match(r"(#{1,6})\s+(.*)", stripped):
            _add_inline(doc.add_heading(level=min(len(heading.group(1)) - top + 1, 4)), heading.group(2))
        elif bullet := re.match(r"[-*+]\s+(.*)", stripped):
            style = "List Bullet" if indent == 0 else f"List Bullet {min(indent + 1, 3)}"
            _add_inline(doc.add_paragraph(style=style), bullet.group(1))
        elif number := re.match(r"(\d+)[.)]\s+(.*)", stripped):
            # the number is written as text: Word's own numbering would continue across sections
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Pt(18 * (indent + 1))
            paragraph.paragraph_format.first_line_indent = Pt(-18)
            _add_inline(paragraph, f"{number.group(1)}.\t{number.group(2)}")
        elif stripped.startswith(">"):
            _add_inline(doc.add_paragraph(style="Quote"), stripped.lstrip("> "))
        elif stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            _add_table(doc, rows)
            continue
        else:  # a paragraph: join its wrapped lines
            parts = [stripped]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"\s*(#|[-*+]\s|\d+[.)]\s|>|\|)", lines[i + 1]):
                i += 1
                parts.append(lines[i].strip())
            _add_inline(doc.add_paragraph(), " ".join(parts))
        i += 1
    return doc


def save_docx(results, folder=BRIEFS_DIR):
    """
    Write each brief to briefs/rappi_brief_<date>_<model>.docx, with a line under the title saying
    which model wrote it, when, how long it took and what it cost. Returns the paths.
    Raises ImportError without python-docx, PermissionError when a file is open in Word.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{date.today():%Y-%m-%d}"
    paths = []
    for r in results:
        if not r.brief:
            continue
        cost = f" · ${r.cost:.4f}" if r.cost is not None else ""
        path = folder / f"{_file_name(r.label, stamp)}.docx"
        markdown_to_docx(r.brief, title=f"Rappi brief ({stamp})",
                         subtitle=f"Model: {r.label} · {stamp} · {r.seconds:.0f} s{cost}").save(path)
        paths.append(path)
    return paths


def save_all(run: "Run", log: Log = print):
    """Save a run: briefs, table, digests, claims and research log; and the .docx files if cfg.save_docx."""
    run.folder = save_results(run.results, run.cfg.out_dir, inputs=run.inputs, research_stats=run.research_stats,
                              promos=run.promos)
    log(f"Saved to {run.folder.resolve()}")
    if run.cfg.save_docx:
        try:
            paths = save_docx(run.results, run.cfg.out_dir)
            log(f"Word documents: {len(paths)}")
        except ImportError:
            log("Word documents skipped: python-docx is not installed (pip install python-docx)")
        except PermissionError as e:
            log(f"Could not write {e.filename}: close it in Word and save again")
    return run.folder


# ---------------------------------------------------------------------------
# Rappi's promotions in force
# ---------------------------------------------------------------------------


def add_promos(items, countries=("MX",), only_new=False):
    """
    Every promotion in force, not only the T&C published in the window: collect them and add those not already
    in `items`. Every promotion keeps only its one-line terms (the legal text of each would bloat the digest).
    Returns (items, promos CollectResult, number added).
    """
    promos = collect_promos(countries)
    in_digest = {i.url for i in items}
    extra = [p for p in promos.items if p.url not in in_digest and (p.is_new or not only_new)]
    items = items + extra
    for p in items:
        if isinstance(p, PromoItem):
            p.content = p.summary
    return items, promos, len(extra)


def promo_table(promos):
    """The promotions in force, one row each."""
    return pd.DataFrame([{
        "promotion": p.title.split(": ", 1)[-1],
        "from": p.valid_from, "to": p.valid_to,
        "benefit": ", ".join(p.benefits + p.discounts),
        "coupons": ", ".join(p.coupons),
        "partner": p.partner,
        "for": ", ".join(p.audience),
        "url": p.url,
    } for p in promos.items])


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------


@dataclass
class Run:
    """Everything one run produced, for the notebook, run.py or the web app to show."""
    cfg: Config
    items: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    research_stats: dict = field(default_factory=dict)
    promos: object | None = None   # the promotions in force (a CollectResult), if cfg.include_promos
    results: list[BriefResult] = field(default_factory=list)
    folder: Path | None = None

    @property
    def table(self):
        return results_table(self.results)


class NothingToDo(Exception):
    """No model is ready, or no stories were found: there is nothing to brief on."""


def prepare_run(cfg: Config | None = None, log: Log = print, chosen=None) -> Run:
    """
    Everything before the models write: collect the news, run the research step and build the
    digests. Returns a Run whose inputs are ready for compare(). chosen: the ModelSpecs that will
    write (default: the ready ones from cfg.models).
    """
    cfg = cfg or Config()
    run = Run(cfg)
    if chosen is None:
        selection, chosen = model_table(cfg)
        for label, row in selection[selection.run == "SKIPPED"].iterrows():
            log(f"Skipping {label}: {row.status}")
    if not chosen:
        raise NothingToDo("No model is ready to run: choose one in Config.models, or fix the status shown above.")

    news = collect(max_age_days=cfg.max_age_days, max_per_source=cfg.max_per_source)
    log(f"{len(news.items)} unique stories, {len(news.new_items)} new"
        + (f"  | failed sources: {', '.join(news.errors)}" if news.errors else ""))
    items = news.new_items if cfg.only_new else news.items
    if cfg.include_promos:
        items, run.promos, added = add_promos(items, cfg.promo_countries, cfg.only_new)
        log(f"{len(run.promos.items)} promotions in force or upcoming, {added} more added to the digest")
    if not items:
        raise NothingToDo("No new Rappi stories or promotions since the last run." if cfg.only_new
                          else "No Rappi stories or promotions found.")

    digests = {m.digest for m in chosen}
    embeddings.options["enabled"] = cfg.use_embeddings
    log(embeddings.status())  # loads the model once (a few seconds; ~470 MB download the first time)
    items, run.research_stats = research_step(items, digests, cfg, log)
    if "full" in digests and not (cfg.read_articles and run.research_stats["read"]):
        # without the fast model: page text instead of claims, only for the full digest
        # promotions already carry their terms
        found = add_article_contents([i for i in items if not isinstance(i, PromoItem)],
                                     max_gnews=cfg.max_articles, rank=_priority)
        log(f"Google News links: {found['gnews_resolved']} resolved, {found['gnews_failed']} not")
    run.items = items
    run.inputs = prepare_inputs(items, digests, compact_items=cfg.compact_items,
                                foreign_per_group=cfg.foreign_headlines_per_group,
                                merge_similar=cfg.merge_similar_headlines,
                                foreign_claims=cfg.foreign_claims_per_item)
    if "full" in run.inputs:
        log(f"Full digest: {len(run.inputs['full'][1])} of {len(items)} items "
            "(unread foreign headlines capped, near-identical headlines merged)")
    log(" | ".join(f"{name} digest: ~{len(text) // 4:,} tokens" for name, (text, _) in run.inputs.items()))
    return run


def run_pipeline(cfg: Config | None = None, log: Log = print) -> Run:
    """Collect, research, write the briefs with every chosen model, and save (if cfg.save)."""
    cfg = cfg or Config()
    selection, chosen = model_table(cfg)
    for label, row in selection[selection.run == "SKIPPED"].iterrows():
        log(f"Skipping {label}: {row.status}")
    run = prepare_run(cfg, log, chosen=chosen)
    log("Running: " + ", ".join(m.label for m in chosen) + " | output: " + ("JSON" if cfg.structured else "Markdown"))
    run.results = compare(chosen, run.inputs, max_age_days=cfg.max_age_days, structured=cfg.structured,
                          retries=cfg.retries, on_done=lambda r: log(f"{r.label:24} {r.seconds:6.1f}s  {r.error or 'ok'}"))
    if cfg.save:
        save_all(run, log)
    return run
