# 🔎 Market brief, research edition (DiDi, Uber and Rappi)

A copy of [`market/`](https://github.com/AndresCS11/mx-delivery-briefs/tree/main/market) with the **research step** of [`uber_research/`](../uber_research), adapted to three companies.
The ideas come from [llm_osint](https://github.com/sshh12/llm_osint), which researches a subject in rounds instead of in one pass.
The original `market/` folder is unchanged, so you can run both and compare the briefs.

## Files

| File | What it is |
|---|---|
| `market_deep_research.ipynb` | Copy of `market/intelligence_brief.ipynb`: new settings (section 1), a fast-model check (section 5), retries in `run_model` (7d), the research step (new section **7f**), run in section 8. The analyst agent (section 9) reads its stories through the fast model and retries its calls, and saving (section 10) also writes the digests and `research_<date>.json` |
| `research.py` | **New.** Article reading with a fast model, deep-dive searches across the three companies, a disk cache and retries |
| `market_scraper.py`, `analyst_agent.py` | Copies of the files in `market/`, so this folder works on its own. **Keep them identical**: if you change one in `market/`, copy it here |

This folder keeps its own history of stories already seen (`market_intel.db`, used by `ONLY_NEW`) and its own `cache/` and `briefs/`. Git ignores the first two.

## What is different from the Uber research edition

| | Uber (`uber_research/`) | Market (this folder) |
|---|---|---|
| Deep-dive planning | The top 60 Uber headlines | The most relevant 20 headlines of each group (industry, DiDi, Uber, Rappi), so the busiest company (usually Uber) doesn't fill the list. Promotions are left out |
| Follow-up searches | Must contain "Uber" (added if missing) | Must name DiDi, Uber or Rappi; a query naming none is dropped instead of guessed. The prompt asks to spread them across the three companies and the industry-wide stories. 6 by default |
| Filtering the follow-up stories | Uber keyword | The market scraper's own filters: a story must name one of the chosen companies, and is tagged with the companies it names |
| Article reading | Facts about Uber and its rivals | Facts about all three, each fact saying which company it concerns. Rappi's promotions are not read: they already carry their terms |
| Stats | Read, facts, tokens | The same, plus deep-dive stories and articles with facts **per company** (`deep_dive_by_company`, `facts_by_company`) |
| Analyst agent | n/a | The stories it picks are read by the fast model too, and its calls are retried |

## Settings (section 1)

```python
FAST_MODEL = "Gemini 3.1 Flash-Lite"  # any label from section 2
DEEP_DIVE_QUERIES = 6     # 0 = no follow-up searches
DEEP_DIVE_ROUNDS = 1
DEEP_DIVE_PER_QUERY = 8   # per company
READ_ARTICLES = True      # False = raw page text, as in market/
MAX_ARTICLES = 40         # the most relevant over all three companies
RETRIES = 2
USE_CACHE = True
```

`GNEWS_ARTICLES` from `market/` is gone: `MAX_ARTICLES` plays its role, also when `READ_ARTICLES = False`.

## Cost

The follow-up searches are free (Google News). The fast model makes one call per round to plan them, plus one or two calls per article.
A test run with Gemini Flash-Lite, 3 searches and 6 articles, used ~11k input and ~1k output tokens: well under a cent at Flash-Lite prices. 40 articles and 6 searches is roughly 6 times that.
Cached pages and answers cost nothing on a rerun.

## Limits

- Google News links are resolved by calling the same Google endpoint its page calls from JavaScript. Google can change it without notice: then the links stop resolving and those stories go back to headline-only.
- A resolved page can still be a paywall or block scrapers; it then stays headline-only.
- The fast model can miss or shorten a fact. The briefs still cite the original story, so click through when a point matters.
- The 40 articles are picked by one overall ranking, so a quiet week for one company can leave it with few articles read: `facts_by_company` in `research_<date>.json` shows the split.
- `briefs/digest_<date>_full.md` saves exactly what the models were given, so you can check a brief against it.
