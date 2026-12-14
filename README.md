# deep_market_research

Deep research on the Mexican delivery and ride-hailing market, split out of
[mx-delivery-briefs](https://github.com/AndresCS11/mx-delivery-briefs).
Each folder collects the news, adds a research step, and writes the briefs.

| Folder | What it covers |
| --- | --- |
| [`uber_research/`](uber_research) | Uber: news collection, research step, briefs and a Gradio app |
| [`market_research/`](market_research) | The same research step, adapted to three companies |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # then fill in the keys you use
```

Open `uber_research/uber_deep_research.ipynb` or
`market_research/market_deep_research.ipynb` and run the cells.
