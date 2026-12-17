# 🔎 Market brief, research edition (DiDi, Uber and Rappi)

A copy of [`market/`](https://github.com/AndresCS11/mx-delivery-briefs/tree/main/market) with the **research step** of [`uber_research/`](../uber_research), adapted to three companies.
The ideas come from [llm_osint](https://github.com/sshh12/llm_osint), which researches a subject in rounds instead of in one pass.
The original `market/` folder is unchanged, so you can run both and compare the briefs.

## Run it

From this folder, with the project's `.venv` active:

```bash
python run.py                                    # Gemini Flash-Lite writes the brief, saved in briefs/
python run.py --models "Claude Haiku 5.5" "DeepSeek V3 (chat)"
python run.py --analyst "Claude Sonnet 5.5"      # also run the analyst agent
python run.py --days 7 --only-new --no-deep-dive
python run.py --check                            # which models are ready, and the estimated cost (no API calls)
python run.py --list-models
python run.py --help                             # every option
```

Or open `market_deep_research.ipynb` and run all: it calls the same code and shows the briefs as formatted Markdown.

## Files

| File | What it is |
|---|---|
| `brief.py` | **The whole pipeline**: settings (`Config`), the model catalogue and prices (`MODELS`), provider calls, prompts, digests, scoring, the research step, the analyst agent and saving. `run_pipeline(cfg)` runs it all. Edit prompts and models here |
| `run.py` | The command line: turns flags into a `Config` and calls `brief.run_pipeline()` |
| `market_deep_research.ipynb` | A thin notebook over `brief.py`: set a `Config`, run, read the briefs, run the analyst agent, save |
| `market_deep_research_original.ipynb` | The notebook as it was before the code moved to `brief.py`, with all the code in its cells. Kept for reference: it still runs on its own, but changes to `brief.py` don't reach it |
| `research.py` | The research step: articles read into a claims ledger (who said what), deep-dive and identifier searches across the three companies, original reports vs copies, contradictions, a disk cache and retries |
| `market_scraper.py` | The news collector, started as a copy of `market/market_scraper.py` but **no longer identical**: it now works out the country of each story (not the Google News edition), tags food delivery and delivery technology, drops sponsorship headlines ("Ligue 1 Uber Eats"), has extra food-delivery searches, and links at most 3 primary sources per point. Don't copy `market/`'s version over it |
| `analyst_agent.py` | The analyst agent, started as a copy of `market/`'s but **no longer identical**: it takes the long view, with a background briefing (`BACKGROUND_BRIEFING`: industry history, Mexico's macroeconomy, precedents) and a 12-month timeline of older headlines (`analyst_timeline()` in `brief.py`), and writes a section *The longer view*. Edit the briefing as things change |

This folder keeps its own history of stories already seen (`market_intel.db`, used by `ONLY_NEW`) and its own `cache/` and `briefs/`. Git ignores the first two.

## Focus and checks (shared with the Uber research edition)

- **Food delivery first.** DiDi Food, Uber Eats and Rappi (Turbo, grocery), restaurants, couriers, and the technology behind delivery (dispatch, batching, routing, AI, robots, drones) are read first and get their own section at the top of the brief, with Mexico, Other markets, and Technology and optimisation.
- **Claims ledger.** The fast model returns every claim with who makes it, so the brief writes "Rappi says…" instead of turning a company's figure into fact. `claims_<date>.csv` lists them all.
- **Country of the story.** From the article, a place in the headline or the outlet's domain; a story with only the Google News edition is marked *unverified*. `mexico_pct` counts verified Mexican stories only.
- **Original reports vs copies.** Texts already read are compared (5-word sequences, over 60% the same = a copy), so a story reads "4 outlets, 1 original report".
- **Outstanding questions.** Figures and dates that disagree, or one figure credited to different parties, are listed for the brief, which must give both sides. The brief also has **Possible explanations**.
- **Primary sources only.** At most 3 links per point: originals before copies, articles read before headlines, earliest first.

## What is different from the Uber research edition

| | Uber (`uber_research/`) | Market (this folder) |
|---|---|---|
| Deep-dive planning | The top 60 Uber headlines | The most relevant 20 headlines of each group (industry, DiDi, Uber, Rappi), so the busiest company (usually Uber) doesn't fill the list. Promotions are left out |
| Follow-up searches | Must contain "Uber" (added if missing) | Must name DiDi, Uber or Rappi; a query naming none is dropped instead of guessed. The prompt asks to spread them across the three companies and the industry-wide stories. 6 by default |
| Filtering the follow-up stories | Uber keyword | The market scraper's own filters: a story must name one of the chosen companies, and is tagged with the companies it names |
| Article reading | Facts about Uber and its rivals | Facts about all three, each fact saying which company it concerns. Rappi's promotions are not read: they already carry their terms |
| Stats | Read, facts, tokens | The same, plus deep-dive stories and articles with facts **per company** (`deep_dive_by_company`, `facts_by_company`) |
| Analyst agent | n/a | The stories it picks are read by the fast model too, and its calls are retried |

## Settings

The research step's defaults, as fields of `brief.Config` (flags of `run.py` in brackets):

```python
fast_model = "Gemini 3.1 Flash-Lite"  # any label from MODELS      (--fast-model)
deep_dive_queries = 6     # 0 = no follow-up searches             (--queries, --no-deep-dive)
deep_dive_rounds = 2      # round 2+: identifier searches         (--rounds)
deep_dive_per_query = 8   # per company                           (--per-query)
read_articles = True      # False = raw page text, as in market/  (--no-read)
max_articles = 40         # the most relevant over all three companies (--max-articles)
retries = 2               #                                       (--retries)
use_cache = True          #                                       (--no-cache)
```

`GNEWS_ARTICLES` from `market/` is gone: `max_articles` plays its role, also when `read_articles` is off.

## Cost

The follow-up searches are free (Google News). The fast model makes one call per round to plan them, plus one or two calls per article.
A test run with Gemini Flash-Lite, 3 searches and 6 articles, used ~11k input and ~1k output tokens: well under a cent at Flash-Lite prices. 40 articles and 6 searches is roughly 6 times that.
Cached pages and answers cost nothing on a rerun.

**Keeping Claude's bill down** (the 16 Dec run spent $0.37 on the Sonnet brief and $1.06 on the Opus analyst):

- **A smaller full digest.** Unread headlines from outside Mexico are capped per group (`foreign_headlines_per_group = 15`), near-identical unread headlines fold into one line ("+2 similar headlines", `merge_similar_headlines`), articles read from outside Mexico show at most 5 claims (`foreign_claims_per_item`), and a copy shows none (its original has them). Read articles, promotions and Mexican stories are always kept. On the 16 Dec items this cut the digest from 630 to 372 items, 36% fewer characters. Set the three to `None`/`False` for the old digest.
- **Effort.** `ModelSpec.effort` sets Claude's thinking depth: `medium` for Sonnet (its default, `high`, spent ~70% of its output on hidden thinking) and for Opus.
- **Prompt caching in the analyst agent.** Its plan and write calls start with the same material (brief, headlines, background, timeline), which Claude caches after the plan: the write call reads it at a tenth of the input price. The log shows `cache  N read`, and the cost column prices it.
- **A length limit.** The brief asks for about 2,000 words, 5-8 bullets per company.

**Embeddings** (`embeddings.py`, `use_embeddings = True`). A small multilingual model, `paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face, runs on the CPU for free (~470 MB, downloaded on first use; `sentence-transformers` in `requirements.txt` adds PyTorch, ~1.5 GB in all). It:

- **groups reworded or translated headlines of one story** that word overlap misses ("Rocío Nahle llevará regulación…" / "…enviará al Congreso iniciativa para regular…"; Spanish, English and Portuguese versions of the Rappi sale story);
- **lists a repeated claim once**, credited to every article that reports it ("(also reported in [S106])"), so corroboration is kept; claims with different figures, or in an outstanding question, are never merged;
- **reads different stories first**: the articles to read are reordered so a story's tenth version waits behind other stories.

A score alone isn't enough ("Uber Eats crece en Monterrey" vs "…en Guadalajara" scores 0.89), so `embeddings.compatible()` refuses a match when each text names someone or somewhere the other doesn't, when their figures differ, or when only one is negated ("Rappi no está en venta"). Thresholds: `SAME_STORY = 0.85`, `SAME_CLAIM = 0.90`, calibrated on the 16 Dec headlines. Without the package, or with `use_embeddings = False`, everything falls back to word overlap. Loading the model and embedding ~600 headlines and claims takes about 30 seconds on a laptop CPU.

On the 16 Dec items, embeddings took the digest from 372 to 341 items (39% smaller than the original, against 36% with word overlap alone) and listed 11 repeated claims once.

## Limits

- Google News links are resolved by calling the same Google endpoint its page calls from JavaScript. Google can change it without notice: then the links stop resolving and those stories go back to headline-only.
- A resolved page can still be a paywall or block scrapers; it then stays headline-only.
- The fast model can miss or shorten a fact. The briefs still cite the original story, so click through when a point matters.
- The 40 articles are picked by one overall ranking, food delivery first, so a quiet week for one company can leave it with few articles read: `facts_by_company` in `research_<date>.json` shows the split.
- Copies are only caught between articles the fast model read: other outlets carrying the same headline count as outlets, but their texts aren't compared.
- The outlet's country is where it is published, not always where the story happens: a Colombian outlet covering a Mexican story is tagged CO unless the headline names the place or the article is read.
- `briefs/digest_<date>_full.md` saves exactly what the models were given, so you can check a brief against it.
