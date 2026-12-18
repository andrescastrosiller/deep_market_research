# 🔎 Rappi brief, research edition

The Rappi brief with a **research step** between collecting the news and writing the briefs, like `uber_research/`.
The ideas come from [llm_osint](https://github.com/sshh12/llm_osint), which researches a subject in rounds instead of in one pass.
The first version, without the research step, is `rappi/` in mx-delivery-briefs.

## What is specific to Rappi

Built from `uber_research/` (the same research step, claims ledger, digest trimming and embeddings), with Rappi's own settings from the first version, `mx-delivery-briefs/rappi/`:

- **Rappi's promotions.** Besides the news, the brief reads every promotion in force on promos.rappi.com (Mexico by default, `promo_countries`): its validity, benefit, coupon codes, the brand that funds it, who it is for and its cap, pulled out of the legal text (`PromoItem`). They are Rappi's own terms, so they are primary evidence of its pricing. The fast model doesn't read them, since they already carry their terms, and they are never merged as similar headlines. `include_promos = False` leaves them out. The run also saves them to `briefs/rappi_promos_<date>.csv`. `python rappi_scraper.py --promos` lists them.
- **Topics**: `delivery_restaurants`, `quick_commerce` (Turbo), `couriers` (rappitenderos), `fintech` (RappiCard, RappiPay), `leadership_org`, plus `delivery_tech` as in the Uber brief. The articles read first are those about delivery in Mexico.
- **Sources**: Google News searches for Rappi in Mexico, Rappi vs DiDi, the platform-work reform, RappiCard and Turbo; Mexican and Colombian business press (Rappi is based in Colombia); LatAm startup and global press. Rappi has no newsroom: rappi.com/newsroom redirects to the store.
- **The brief**: Mexico (the focus: regulation, couriers, restaurants and delivery, Turbo and quick commerce, technology, fintech, competition, safety), Promotions and pricing (with each offer's end date), Rappi LatAm and corporate, then implications, possible explanations, outstanding questions and signals to watch.
- **The ledger** counts the stories that rest on Rappi's word alone (`said_by_rappi`, which also matches RappiCard and RappiPay).

## What changed

| File | What it is |
|---|---|
| `rappi_brief.py` | **The whole pipeline as a module**: settings (`Config`), model catalogue, provider calls, prompts, research step, scoring, saving, and `run_pipeline()`. Edit prompts, models and prices here |
| `rappi_deep_research.ipynb` | A slim notebook: set the options in a `Config`, check the models, run, read the briefs, save. It only calls `rappi_brief.py` |
| `run.py` | The same brief from a terminal: `python run.py`, `python run.py --check`, `python run.py --help` |
| `rappi_app.py` | The same pipeline as a Gradio web page: `python rappi_app.py` |
| `research.py` | The research step: articles read into a claims ledger, deep-dive and identifier searches, original reports vs copies, contradictions, disk cache and retries |
| `rappi_scraper.py` | The news collector (Google News link resolving, story-text extraction, story country). This folder keeps its own history in `rappi_intel.db` |

## The four ideas

1. **A fast model reads the articles** (llm_osint's `read_link`). Before, the brief got the first 2,000 characters of each page, often menus and cookie banners.
   Now the page's story text is picked out first (`rappi_scraper.article_text`: the `<article>`/`<main>` element with the most paragraphs, without menus, banners or lists of links).
   Now a cheap model (`FAST_MODEL`, Gemini Flash-Lite by default) reads the **whole** article, in chunks, and returns a **claims ledger** as JSON: every claim with who makes it (`{claim, said_by, said_by_type, entity, metric, number, event_date}`), what the article rests on, the country where the story happens and its identifiers (people, bill, decree and court-case numbers). The chunks' claims are merged in Python.
   Google News links are resolved to the publisher's page first (`resolve_gnews_url`), so the stories that only come through Google News, most Mexican ones, get read too, and the brief cites the publisher's page instead of a Google redirect.
2. **Deep-dive searches** (llm_osint's knowledge agent). After the first collection, the fast model reads the top headlines and picks follow-up Google News searches, for example `[MX] Rappi cierre oficinas San Luis Potosí`.
   Their stories join the digest. Rounds 2+ (`deep_dive_rounds=2`) search the identifiers from the articles as exact phrases instead (`"expediente 23.736"`, `"Ana López" Rappi`), in the edition of the story's country: they find primary sources that headline searches miss.
   Then, with no model call: stories are grouped into clusters and the outlets' texts compared by 5-word shingles (over 60% the same = a copy), so a story reads "4 outlets, 1 original report"; and claims about the same entity and metric that disagree go to the brief's **Outstanding questions**. The brief also has a **Possible explanations** section, and states something as plain fact only when two independent sources report it.
3. **Disk cache** (llm_osint's `cache_utils`). Fetched pages and the fast model's answers are kept in `cache/`, which git ignores. A rerun on the same news costs nothing for the research step.
4. **Retries.** A model call that fails, comes back empty, or returns invalid JSON is retried, up to `retries` times.
   A missing key, Ollama not running or a refusal is not retried, because another try can't fix it.

## Settings

Every option is a field of `rappi_brief.Config`. Set them in the notebook's section 1, or pass flags to `run.py`:

```python
cfg = brief.Config(
    models=["Gemini 3.1 Flash-Lite", "Llama 3.2 3B (local)"],
    fast_model="Gemini 3.1 Flash-Lite",  # research step; any label from MODELS
    deep_dive_queries=4,                 # 0 = no follow-up searches
    deep_dive_rounds=2,                  # round 2+: identifier searches
    deep_dive_per_query=8,
    read_articles=True,                  # False = raw page text
    max_articles=40,
    retries=2,
    use_cache=True,
)
```

## Cost

The follow-up searches are free (Google News). The fast model makes one call to plan round 1, plus about one call per article read, including the new articles from the identifier rounds (up to half of `max_articles`). Comparing texts for copies uses only the pages already read: no extra requests and no model call.
A test run with Gemini Flash-Lite, 3 searches and 8 articles, used ~17k input and ~2k output tokens: well under a cent at Flash-Lite prices.
40 articles is roughly 5 times that. Now that Google News stories can be read, the 40 are usually all used.
Resolving a Google News link costs two small requests to Google, no model call, and is cached.

**Keeping Claude's bill down** (the same fixes as `market_research/`, minus prompt caching: this pipeline makes one call per model, so nothing is repeated to cache):

- **A smaller full digest.** Unread headlines from outside Mexico are capped per topic section (`foreign_headlines_per_group = 15`), near-identical unread headlines fold into one line ("+2 similar headlines", `merge_similar_headlines`), articles read from outside Mexico show at most 5 claims (`foreign_claims_per_item`), and a copy shows none. Read articles and Mexican stories are always kept. Set the three to `None`/`False` for the old digest.
- **Effort.** `ModelSpec.effort` sets Claude's thinking depth: `medium` for Sonnet (its default is `high`) and for Opus.
- **A length limit.** The brief asks for about 1,500 words.

**Embeddings** (`embeddings.py`, `use_embeddings = True`). A small multilingual model, `paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face, runs on the CPU for free (~470 MB, downloaded on first use; `sentence-transformers` in `requirements.txt` adds PyTorch, ~1.5 GB in all). It:

- **groups reworded or translated headlines of one story** that word overlap misses ("Rocío Nahle llevará regulación…" / "…enviará al Congreso iniciativa para regular…"; Spanish, English and Portuguese versions of the Rappi sale story);
- **lists a repeated claim once**, credited to every article that reports it ("(also reported in [S106])"), so corroboration is kept; claims with different figures, or in an outstanding question, are never merged;
- **reads different stories first**: the articles to read are reordered so a story's tenth version waits behind other stories.

A score alone isn't enough ("Uber Eats crece en Monterrey" vs "…en Guadalajara" scores 0.89), so `embeddings.compatible()` refuses a match when each text names someone or somewhere the other doesn't, when their figures differ, or when only one is negated ("Rappi no está en venta"). Thresholds: `SAME_STORY = 0.85`, `SAME_CLAIM = 0.90`, calibrated on the 16 Dec Uber and market headlines. Without the package, or with `use_embeddings = False`, everything falls back to word overlap. Loading the model and embedding ~600 headlines and claims takes about 30 seconds on a laptop CPU.


## Limits

- Google News links are resolved by calling the same Google endpoint its page calls from JavaScript. Google can change it without notice: then the links stop resolving (the log shows `Google News links: 0 resolved`) and those stories go back to headline-only, with no other harm.
- A resolved page can still be a paywall or block scrapers; it then stays headline-only.
- Copies are found by reused text, so an outlet that rewrites a press release in its own words counts as an original report. Contradictions are found by matching the model's `entity` and `metric` labels, so two figures labelled very differently can be missed.
- The fast model can miss or shorten a fact. The briefs still cite the original story, so click through when a point matters.
- `briefs/digest_<date>_full.md` saves exactly what the models were given, so you can check a brief against it.
