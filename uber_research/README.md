# 🔎 Uber brief, research edition

A copy of [`uber/`](https://github.com/AndresCS11/mx-delivery-briefs/tree/main/uber) with a **research step** added between collecting the news and writing the briefs.
The ideas come from [llm_osint](https://github.com/sshh12/llm_osint), which researches a subject in rounds instead of in one pass.
The original `uber/` folder is unchanged, so you can run both and compare the briefs.

## What changed

| File | Change |
|---|---|
| `research.py` | **New.** Article reading with a fast model, deep-dive searches, a disk cache and retries |
| `uber_deep_research.ipynb` (copy of `uber/uber_brief.ipynb`) | New settings (section 1), a fast-model check (section 5), retries in `run_model` (section 7), the research step (new section **7b**), and it saves the digests (section 9) |
| `uber_app.py` | Runs the research step too, with two switches on the page: follow-up searches, and reading articles |
| `uber_scraper.py` | Same file as `uber/uber_scraper.py` (Google News link resolving and story-text extraction included). This folder keeps its own history in `uber_intel.db` |

## The four ideas

1. **A fast model reads the articles** (llm_osint's `read_link`). Before, the brief got the first 2,000 characters of each page, often menus and cookie banners.
   Now the page's story text is picked out first (`uber_scraper.article_text`: the `<article>`/`<main>` element with the most paragraphs, without menus, banners or lists of links).
   Now a cheap model (`FAST_MODEL`, Gemini Flash-Lite by default) reads the **whole** article, in chunks, and keeps only the facts listed in `ARTICLE_FIELDS`: numbers, places, dates, who said what. With more than one chunk, a last call merges the notes (map-reduce).
   Google News links are resolved to the publisher's page first (`resolve_gnews_url`), so the stories that only come through Google News, most Mexican ones, get read too, and the brief cites the publisher's page instead of a Google redirect.
2. **Deep-dive searches** (llm_osint's knowledge agent). After the first collection, the fast model reads the top headlines and picks follow-up Google News searches, for example `[MX] Uber cierre oficinas San Luis Potosí`.
   Their stories join the digest, and duplicates are dropped as before. `DEEP_DIVE_ROUNDS = 2` runs a second round, which is told what was already searched.
3. **Disk cache** (llm_osint's `cache_utils`). Fetched pages and the fast model's answers are kept in `cache/`, which git ignores. A rerun on the same news costs nothing for the research step.
4. **Retries.** A model call that fails, comes back empty, or returns invalid JSON is retried, up to `RETRIES` times.
   A missing key, Ollama not running or a refusal is not retried, because another try can't fix it.

## Settings (section 1)

```python
FAST_MODEL = "Gemini 3.1 Flash-Lite"  # any label from section 2
DEEP_DIVE_QUERIES = 4     # 0 = no follow-up searches
DEEP_DIVE_ROUNDS = 1
DEEP_DIVE_PER_QUERY = 8
READ_ARTICLES = True      # False = raw page text, as in uber/
MAX_ARTICLES = 40
RETRIES = 2
USE_CACHE = True
```

## Cost

The follow-up searches are free (Google News). The fast model makes one call per round to plan them, plus about one call per article.
A test run with Gemini Flash-Lite, 3 searches and 8 articles, used ~17k input and ~2k output tokens: well under a cent at Flash-Lite prices.
40 articles is roughly 5 times that. Now that Google News stories can be read, the 40 are usually all used.
Resolving a Google News link costs two small requests to Google, no model call, and is cached.

## Limits

- Google News links are resolved by calling the same Google endpoint its page calls from JavaScript. Google can change it without notice: then the links stop resolving (the log shows `Google News links: 0 resolved`) and those stories go back to headline-only, with no other harm.
- A resolved page can still be a paywall or block scrapers; it then stays headline-only.
- The fast model can miss or shorten a fact. The briefs still cite the original story, so click through when a point matters.
- `briefs/digest_<date>_full.md` saves exactly what the models were given, so you can check a brief against it.
