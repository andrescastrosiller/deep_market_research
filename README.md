# 🔎 Mexico Delivery & Mobility: Deep Research Briefs

Turn the latest news into an **AI-written, fact-checked competitor brief** for Mexico's delivery and mobility market, with a **research step** that reads the articles, follows up on the leads and flags what doesn't add up.

This is the research edition of [mx-delivery-briefs](https://github.com/andrescastrosiller/mx-delivery-briefs). The research step is based on [llm_osint](https://github.com/sshh12/llm_osint), which researches a subject in rounds instead of in one pass.

| 📁 Folder | 🏢 Covers | 🧠 Code | 📓 Notebook | 🕷️ Scraper |
|---|---|---|---|---|
| [`uber_research/`](uber_research) | **Uber**: rides, Uber Eats | `uber_brief.py` | `uber_deep_research.ipynb` | `uber_scraper.py` |
| [`didi_research/`](didi_research) | **DiDi**: rides, DiDi Food, DiDi Card and the parent, DiDi Global | `didi_brief.py` | `didi_deep_research.ipynb` | `didi_scraper.py` |
| [`rappi_research/`](rappi_research) | **Rappi**: delivery, Turbo, RappiCard, plus its **promotions in force** (its own T&C) | `rappi_brief.py` | `rappi_deep_research.ipynb` | `rappi_scraper.py` |
| [`market_research/`](market_research) | **DiDi, Uber and Rappi in one brief**, plus an **analyst agent** that takes the long view and forecasts | `brief.py` | `market_deep_research.ipynb` | `market_scraper.py` |

In each folder, the main code file (`uber_brief.py`, `didi_brief.py`, `rappi_brief.py` or `brief.py`) holds the whole pipeline: models and prices, prompts, the research step, scoring and saving. **Edit prompts and models there.** The notebook, the command line (`run.py`) and the company web apps all use it.

Each folder has its own README with the details. `requirements.txt`, `.env.example` and your `.env` are in the main folder and shared by all of them.

## 🆕 What's new

- **DiDi and Rappi briefs** (`didi_research/`, `rappi_research/`). They have the same research step as the Uber brief, plus each company's own keywords, sources and sections:
  - **DiDi:** stories about other people called "Didi" are filtered out. It has its own sections for DiDi Food, DiDi Card and loans, and the parent, DiDi Global.
  - **Rappi:** the brief includes every promotion in force from Rappi's own terms and conditions. It also covers Turbo, RappiCard and its other Latin American markets.
- **Smaller Claude bills.**
  - Opus and Sonnet now run at `medium` effort.
  - The full digest is trimmed: fewer foreign headlines, and near-identical headlines are folded into one line.
  - Each brief has a target length.
  - The analyst agent reuses its shared material through prompt caching.
  - On the 16 Dec data, trimming plus the embeddings below cut the market digest by 39%.
- **Embeddings** (`embeddings.py`, optional). A small multilingual model runs for free on your computer. It:
  - spots reworded or translated headlines of one story;
  - lists a repeated claim once, with every article that reports it;
  - spreads the articles the research step reads over different stories.

  A guard stops it merging stories that differ in a place, company, figure or negation ("Monterrey" vs "Guadalajara").
- **Retries that respect rate limits.** When a provider refuses a call for going over its quota (HTTP 429), the retry now waits 20 s and then 40 s, instead of 2 s and 4 s. Before, Gemini's per-minute quota could make articles count as having no claims.

---

## ⚙️ How it works

| Step | What happens |
|---|---|
| **1. Collect** 📰 | The scraper reads Google News (Mexico and global editions), Mexican business media and the companies' own channels, and removes duplicates. |
| **2. Research** 🔍 | A cheap, fast model **reads the full articles** and lists every claim with who makes it. It then plans **follow-up searches**, including exact searches for the names and case numbers it found. |
| **3. Check** 🧪 | With no model call, the pipeline spots **copies vs original reports** ("4 outlets, 1 original report") and **figures that disagree**. Disagreements go to the brief's *Outstanding questions*. |
| **4. Write** ✍️ | Every model you pick writes a brief from the same numbered list of sources (`[S1]`, `[S2]`, …): **OpenAI, Claude, Gemini, DeepSeek**, or **free local models** through Ollama. |
| **5. Compare & save** 💾 | Each brief is scored on citations, made-up sources, sections, cost and time. The briefs and the comparison table go to `briefs/` as Markdown and Word files, with a CSV of every claim. |

> 💡 **Food delivery comes first.** DiDi Food, Uber Eats, Rappi and the technology behind delivery are read first and get their own section at the top of the brief.
>
> 🧠 **Optional embeddings.** A small free model running on your computer groups reworded or translated headlines of the same story and lists a repeated claim only once. Without it, everything still works using word overlap.

---

## 🚀 Getting started

### 1. Install
You need **Python 3.11 or later**.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

> ⚠️ `sentence-transformers` (for the embeddings) brings in PyTorch, about **1.5 GB**. To skip it, delete its line from `requirements.txt` before installing.

### 2. Add your API keys 🔑
In the main folder, copy `.env.example` to `.env` (both folders find it from there):

```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
```

Then add keys **only for the providers you'll use**:

| Provider | Key |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Claude | `ANTHROPIC_API_KEY` |
| Gemini | `GOOGLE_API_KEY` (the default research model is Gemini Flash-Lite, so this one is the most useful) |
| DeepSeek | `DEEPSEEK_API_KEY` |

### 3. (Optional) Use free local models 🖥️
1. Install [Ollama](https://ollama.com) and keep it running.
2. Pull a model:
   ```bash
   ollama pull llama3.2
   ```

### 4. Run it ▶️
**From a terminal**, no Jupyter needed. From a folder, with `.venv` active:

```bash
cd market_research          # or: cd uber_research, didi_research, rappi_research
python run.py --check       # which models are ready, and the estimated cost (no API calls)
python run.py               # collect, research, write and save the briefs in briefs/
python run.py --models "Claude Haiku 5.5" "DeepSeek V3 (chat)" --days 7
python run.py --list-models # every model you can pick
python run.py --help        # every option
```

In `market_research/`, `--analyst` also runs the analyst agent:

```bash
python run.py --analyst "Claude Sonnet 5.5"
```

**Or in a notebook:**
1. Open a folder's notebook (`market_deep_research.ipynb`, `uber_deep_research.ipynb`, `didi_deep_research.ipynb` or `rappi_deep_research.ipynb`) in **Jupyter** or **VS Code**.
2. Select the **`.venv`** kernel.
3. Pick your models in the first section.
4. Click **Run All**.

### 5. Or use the web app 🖱️ (Uber, DiDi, Rappi)
Prefer clicking? Tick the models, choose how many days of news, click **Run the brief**, and read each brief on the page as it finishes:

```bash
python uber_research/uber_app.py     # or didi_research/didi_app.py, rappi_research/rappi_app.py
```

It opens in your browser.

---

## 💰 What it costs

- The follow-up searches are **free** (Google News).
- The research step with Gemini Flash-Lite costs **well under a cent** per run.
- Pages and answers are **cached**, so a rerun on the same news costs nothing for the research step.
- The writer models cost the most, so run `python run.py --check` to see the estimate before you start. Local models through Ollama are free.
- On Gemini's free tier, run one brief at a time: two runs at once can exceed its per-minute quota.

---

## 🔒 What stays on your computer

`.gitignore` keeps these files out of the repository:

| File | What it is |
|---|---|
| `.env` | Your API keys |
| `*.db` | Each scraper's memory of stories it has already seen, so `--only-new` briefs only on new stories. It's created on the first run. |
| `briefs/` | Your generated briefs, comparison tables and CSVs |
| `cache/` | Pages and model answers saved by the research step |

---

## 🤝 Using the scrapers responsibly

- **What they read:** public news only. That means Google News searches, Mexican business media, the companies' own newsrooms and Rappi's public promotion terms.
- **How much:** a small number of requests per run. Please keep it that way.
- **Scheduling or scaling up?** Check each site's terms first.
- **Double-check the briefs.** They're written by AI. Every point cites its source, and `briefs/digest_<date>_full.md` shows exactly what the models were given, but check the links before acting on anything.

---

## 🔗 See also

- **[mx-delivery-briefs](https://github.com/andrescastrosiller/mx-delivery-briefs)**: the original briefs without the research step, one folder per company (Uber, DiDi, Rappi) plus the whole market.
- **[llm_osint](https://github.com/sshh12/llm_osint)**: where the research-in-rounds idea comes from.

## 🛡️ License

This project is licensed under the [MIT License](LICENSE). You are free to use, modify, and share this project with proper attribution.

## 🌟 About Me
Hi there! I'm **Andres Castro Siller**, a Data Scientist and Ecologist on a mission to share knowledge and make working with data enjoyable and engaging!
