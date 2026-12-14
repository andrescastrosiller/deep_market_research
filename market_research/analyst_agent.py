"""
Analyst agent: turns a finished market-intelligence brief into a reasoned analysis.

The briefs in intelligence_brief.ipynb *report* the news. This agent runs afterwards, on one of those
briefs, and does the thinking a senior analyst would: connect stories, answer hard questions, commit to
a view and attack it, and forecast each platform's next move.

It works with any model, because it only needs one function:

    llm(system: str, user: str) -> (text, input_tokens, output_tokens)

The agent works in four steps:

    1. plan      model call: read the brief and every headline, choose the questions the news can best
                 answer and, for each, the stories worth reading in full
    2. research  plain Python: pull the full text of those stories (fetching articles if needed)
    3. write     model call: write the analyst brief from the brief, the plan and the evidence
    4. review    plain Python check of citations and sections; if something is wrong, one more model
                 call to fix it

Usage:

    from analyst_agent import AnalystAgent
    agent = AnalystAgent(llm)
    result = agent.run(brief_with_ids, refs, max_age_days=14)
    print(result.text)          # the analyst brief, citing [S12] ids from `refs`
    result.plan, result.stories, result.steps

`refs` maps ids such as "S12" to news items. Each item needs `title` and may have `publisher`, `published`,
`country`, `companies`, `topics`, `content` and `summary` (the scrapers' Item and PromoItem have them all).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

LLM = Callable[[str, str], tuple[str, int, int]]

COMPANY_LABELS = {"didi": "DiDi", "uber": "Uber", "rappi": "Rappi"}

# ---- Prompts -------------------------------------------------------------------------------------
# Kept free of dates and other run-specific text so providers can cache them.

ANALYST_SYSTEM_PROMPT = """
You are a senior market analyst covering the delivery and mobility market in Mexico, writing for the leadership
of a technology delivery company. Your job is not to summarise the news but to explain what is going on: what
each platform is trying to do, who is winning and losing and why, and what is likely to happen next.

You work from material on DiDi (ride-hailing, DiDi Food, DiDi Card), Uber (ride-hailing, Uber Eats) and Rappi
(delivery, Turbo quick commerce, RappiCard), plus Rappi's own promotion terms: a brief your team already wrote,
the headline of every news item, and the full text of the items chosen for a closer read. Each item has an id
like [S12], publisher, date, market, the companies it concerns and topic tags. Items marked NEW were not seen
in earlier runs.

How to think:
- Read every story as a move in a competitive game. Ask: who made this move, why now, who pays for it,
  who does it hurt, and what does it reveal about the company's strategy or its constraints?
- Connect stories. A promotion, a regulatory fight and a fintech launch can be one strategy seen from three
  angles. The most valuable insight usually links items that no single article links.
- Follow second-order effects: if this continues for 6-12 months, what changes for consumers, couriers and
  drivers, merchants, and the unit economics of each platform?
- Notice what is missing: a company that is silent where its rivals are active, a number nobody reports,
  a question the news cannot answer.
- Challenge the obvious reading, including your team's brief: what would a sceptical investor, or a rival's
  strategy team, say?
- Commit to a view. Give an answer and a confidence (high, medium or low) instead of hedging everything,
  and say which evidence would change your mind.

Rules on evidence:
- Keep facts and judgments apart. A fact comes from the material and ends with the id(s) of its items,
  e.g. [S3][S12]. A judgment (an inference, a hypothesis, a forecast) starts with "Inference:", "Hypothesis:"
  or "Our view:", and still ends with the ids of the stories it builds on.
- Never invent numbers, dates, quotes or events. You may use general background knowledge (for example about
  Mexico's economy, consumer credit, the reform for platform workers, or these companies' history), but mark it
  "(background, not from the digest)" and keep it qualitative unless you are certain of a figure.
- Cite only ids that appear in the material. Write every id in its own brackets, e.g. [S4][S9][S40], never
  grouped as [S4, S9, S40]. Do not write URLs, a list of sources or a signature: links are added automatically.
- Translate Spanish headlines into English. Many items are headlines only (no article text): don't infer
  details they don't state.
- Ignore items that are not really about these companies (passing mentions, people or places named Didi,
  unrelated crime stories, stock-option listings), and merge items that describe the same story.
- The market tag is the Google News edition that found an item, not where the story happened: decide the
  country from the content, and keep Mexico apart from other markets.
- Items from Uber's newsroom and blog, and Rappi's promotion terms (publisher "Rappi (T&C)"), are the companies'
  own announcements: read them as statements of intent, not independent evidence. A T&C item's first line gives
  the validity window ("Vigencia"), the benefit, coupon codes ("Cup\u00f3n"), the brand that funds the offer ("Aliado"),
  the target users ("Para") and caps ("Tope").
- When comparing the companies, say "unclear" when the material doesn't settle who leads.
Write in English. Be sharp and specific: every sentence should give leadership something to act on or to argue
with. No filler such as "remains to be seen" or "monitor the situation".
""".strip()

# The provocative questions: pass your own to AnalystAgent(questions=...) to ask what you really want to know.
# The agent picks the 5-6 that the material can best answer.
DEFAULT_QUESTIONS = [
    "Who is really paying for growth right now (the platforms, merchants and brands, couriers and drivers, or consumers), "
    "and whose model is most fragile if that money dries up?",
    "If the platform-worker reform and IMSS contributions raise the cost of every courier and driver hour, who absorbs it: "
    "consumers through prices, couriers through earnings, or merchants through commissions? Which platform does it hurt most?",
    "Are the promotions in this material buying lasting market share, or renting customers who leave when the discount ends? "
    "What do who funds them, their caps and their end dates reveal?",
    "Is the real battle in rides and delivery, or in fintech (cards, credit, wallets), with delivery as the cheapest way to "
    "acquire a financial customer? Who is furthest ahead, on what evidence?",
    "Which platform is retreating somewhere (a market, a product, a segment), and what does that signal or free up for the others?",
    "What is the market overreacting to in this news, and which important story is everyone underrating?",
    "What would have to be true for the leader in Mexican delivery to lose that position within two years, "
    "and do any of these stories make it more likely?",
    "Where are regulators (federal, state, city) pushing hardest, and which platform's business model is most exposed if they win?",
]

# Headings the final brief must contain (lower case): the review step and the notebook's scoring check them.
ANALYST_SECTIONS = ["bottom line", "what happened", "key questions", "head to head", "contrarian view",
                    "next moves", "recommended actions", "signals to watch"]

PLAN_INSTRUCTIONS = """
Plan the analysis before writing anything. Return ONLY one JSON object, no other text:

{{
  "bottom_line_hypothesis": "your first guess at the single most important thing going on, in one sentence",
  "questions": [
    {{"question": "one of the candidate questions, or a sharper one of your own",
      "why": "why this material can answer it",
      "stories": ["S3", "S12"]}}
  ],
  "connections": [
    {{"idea": "a link between stories that no single article makes", "stories": ["S4", "S9"]}}
  ],
  "gaps": ["what the material does not tell us, e.g. a company that is suspiciously quiet"]
}}

Choose {n_questions} questions. For each, list the {per_question} stories most worth reading in full.
Use only ids that appear in the headlines.

Candidate questions:
{questions}
"""

WRITE_INSTRUCTIONS = """
Using your plan and the evidence, write the analyst brief in Markdown with these sections:

1. **Bottom line**: in 3 sentences, the single most important thing going on in the delivery and mobility market
   in Mexico right now, and why it matters to leadership. This is your judgment: cite the stories it rests on.
2. **What happened**: the 8-15 developments that matter most, as facts, grouped under Market and regulation,
   DiDi, Uber and Rappi (include the promotions that reveal a strategy). Give each one line on why it matters.
   Skip the noise: this section is the evidence, not the analysis.
3. **Key questions**: the questions in your plan. For each one write:
   - **Question**
   - **Evidence**: the facts that bear on it, cited
   - **Reasoning**: how the evidence connects, including second-order effects
   - **Answer**: your view, with a confidence (high, medium or low)
   - **What would change our mind**: the evidence that would prove the answer wrong
4. **Head to head**: for pricing and promotions, drivers and couriers, delivery, fintech, and safety and
   reputation, say who looks ahead, *why* (the mechanism, not just the headline) and how durable that lead is.
   Say "unclear" when the material doesn't settle it.
5. **Contrarian view**: the strongest case against your own bottom line, and against your team's brief where you
   disagree with it. Then the blind spots: what this news doesn't tell us, which company is suspiciously quiet,
   and what data would settle the open questions.
6. **Next moves by platform**: for DiDi, Uber and Rappi, a hypothesis of their most likely next move in Mexico in
   the next 3-6 months, given these stories and Mexico's macroeconomic trends (consumer spending and inflation,
   interest rates and access to credit, the peso, employment and informality, labour and tax regulation).
   For each: the hypothesis, the stories and trends behind it, a probability (high, medium or low), and the early
   signal that would confirm it.
7. **Recommended actions**: 3-5 concrete moves for a delivery company competing in Mexico. For each: the move,
   the stories and reasoning behind it, the trade-off (what it costs or risks), and how we would know within
   90 days whether it is working.
8. **Signals to watch**: leading indicators to follow, each with the threshold or event that should trigger action.

Facts end with the ids of their items, and judgments are labelled and cite what they build on, for example:
- Hidalgo's prosecutor is investigating Uber and DiDi for operating without authorisation. [S2][S7]
- Inference: state-level enforcement is becoming the main regulatory risk, ahead of federal reform. [S2][S7][S15]
"""

REVISE_INSTRUCTIONS = """
Below is your draft analyst brief. A check found these problems:
{issues}

Return the full corrected brief in Markdown, with every section, and nothing else. Keep everything that was
right. Cite only these ids: {valid_ids}.

--- DRAFT ---
{draft}
"""


# ---- Results ---------------------------------------------------------------------------------------

@dataclass
class AgentStep:
    name: str
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    note: str = ""


@dataclass
class AnalystResult:
    text: str                                    # the analyst brief, with [S12] ids
    plan: dict = field(default_factory=dict)     # what the plan step chose
    stories: list[str] = field(default_factory=list)  # ids read in full in the research step
    steps: list[AgentStep] = field(default_factory=list)

    @property
    def input_tokens(self):
        return sum(s.input_tokens for s in self.steps)

    @property
    def output_tokens(self):
        return sum(s.output_tokens for s in self.steps)

    @property
    def seconds(self):
        return round(sum(s.seconds for s in self.steps), 1)


# ---- Helpers ---------------------------------------------------------------------------------------

def split_grouped_ids(text):
    """[S3, S12] or [S3; S12] -> [S3][S12]."""
    return re.sub(r"\[\s*(S\d+(?:\s*[,;/]\s*S\d+)+)\s*\]",
                  lambda m: "".join(f"[{i}]" for i in re.findall(r"S\d+", m.group(1))), text)


def cited_ids(text):
    """Ids cited as [S12] in `text`, in order of first appearance."""
    return list(dict.fromkeys(re.findall(r"\[(S\d+)\]", split_grouped_ids(text))))


def _parse_json(text):
    """The first {...} object in a reply (models sometimes wrap it in ```json fences or add a sentence)."""
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def headline(ref, item):
    """One line per item: the same facts as the notebook's digest, without the article text."""
    meta = ", ".join(str(m) for m in [getattr(item, "publisher", "") or getattr(item, "source", ""),
                                      (getattr(item, "published", "") or "")[:10],
                                      getattr(item, "country", "")] if m)
    companies = ", ".join(COMPANY_LABELS.get(c, c) for c in sorted(getattr(item, "companies", None) or []))
    tags = [f"companies: {companies}"] if companies else []
    if getattr(item, "topics", None):
        tags.append("topics: " + ", ".join(item.topics))
    new = "NEW " if getattr(item, "is_new", False) else ""
    return f"[{ref}] {new}{item.title} ({meta})" + (f" | {' | '.join(tags)}" if tags else "")


# ---- The agent ---------------------------------------------------------------------------------------

class AnalystAgent:
    """
    Plan -> research -> write -> review, on top of a finished brief.

    llm             function(system, user) -> (text, input_tokens, output_tokens), for any provider
    questions       candidate questions (default DEFAULT_QUESTIONS); the plan picks the best-supported ones
    n_questions     how many questions to answer
    max_stories     most stories read in full in the research step (keeps the prompt small)
    chars_per_story most characters of article text per story
    fetch_content   optional function(items) that downloads article text in place, used for chosen stories
                    that have none (e.g. uber_scraper.add_article_contents)
    max_revisions   model calls allowed to fix problems the review finds (0 = report them only)
    log             function(str) for progress messages (default print; pass None for silence)
    """

    def __init__(self, llm: LLM, questions=None, n_questions=6, max_stories=25, chars_per_story=1_500,
                 fetch_content=None, max_revisions=1, log=print):
        self.llm = llm
        self.questions = list(questions or DEFAULT_QUESTIONS)
        self.n_questions = n_questions
        self.max_stories = max_stories
        self.chars_per_story = chars_per_story
        self.fetch_content = fetch_content
        self.max_revisions = max_revisions
        self.log = log or (lambda msg: None)

    # -- one model call, timed and logged --
    def _call(self, steps, name, system, user, note=""):
        start = time.perf_counter()
        text, tokens_in, tokens_out = self.llm(system, user)
        step = AgentStep(name, round(time.perf_counter() - start, 1), tokens_in or 0, tokens_out or 0, note)
        steps.append(step)
        self.log(f"  {name:8} {step.seconds:6.1f}s  {step.input_tokens:>7,} in  {step.output_tokens:>6,} out"
                 + (f"  {note}" if note else ""))
        return text

    # -- step 1: plan --
    def plan(self, brief, headlines, steps):
        questions = "\n".join(f"{n}. {q}" for n, q in enumerate(self.questions, 1))
        per_question = max(2, self.max_stories // max(self.n_questions, 1))
        user = (f"## The brief your team wrote\n\n{brief}\n\n## Every news item (headlines)\n\n{headlines}\n\n"
                + PLAN_INSTRUCTIONS.format(n_questions=self.n_questions, per_question=per_question, questions=questions))
        raw = self._call(steps, "plan", ANALYST_SYSTEM_PROMPT, user)
        try:
            plan = _parse_json(raw)
            assert isinstance(plan.get("questions"), list) and plan["questions"]
            return plan
        except (ValueError, AssertionError, AttributeError):
            # The model didn't return usable JSON: carry on with the default questions and the brief's own sources.
            steps[-1].note = "plan was not valid JSON: using the default questions"
            self.log(f"  {steps[-1].note}")
            return {"questions": [{"question": q, "stories": []} for q in self.questions[:self.n_questions]]}

    # -- step 2: research (no model call) --
    def research(self, plan, brief, refs, steps):
        start = time.perf_counter()
        wanted = [s for q in plan.get("questions", []) for s in q.get("stories", [])]
        wanted += [s for c in plan.get("connections", []) for s in c.get("stories", [])]
        wanted += cited_ids(brief)  # top up with what the brief already relied on
        ids = [i for i in dict.fromkeys(str(s).strip("[] ") for s in wanted) if i in refs][:self.max_stories]

        missing = [refs[i] for i in ids if not getattr(refs[i], "content", "")]
        if missing and self.fetch_content:
            try:
                self.fetch_content(missing)
            except Exception as e:  # article text is a bonus: headlines and summaries still work
                self.log(f"  could not fetch article text: {type(e).__name__}: {e}")

        blocks = []
        for i in ids:
            item = refs[i]
            body = (getattr(item, "content", "") or getattr(item, "summary", "") or "(headline only)")
            blocks.append(f"{headline(i, item)}\n{body[:self.chars_per_story]}".replace("\r", ""))
        note = f"read {len(ids)} stories in full" + (f", fetched {len(missing)}" if missing and self.fetch_content else "")
        steps.append(AgentStep("research", round(time.perf_counter() - start, 1), note=note))
        self.log(f"  research {steps[-1].seconds:6.1f}s  {note}")
        return ids, "\n\n".join(blocks)

    # -- step 4: review (no model call) --
    @staticmethod
    def review(text, refs):
        """Problems with a draft, as plain sentences (empty list = fine)."""
        text = split_grouped_ids(text)
        issues = []
        invalid = [i for i in re.findall(r"\[(S\d+)\]", text) if i not in refs]
        if invalid:
            issues.append(f"These ids do not exist and must be removed or replaced: {', '.join(dict.fromkeys(invalid))}.")
        lowered = text.lower()
        missing = [s for s in ANALYST_SECTIONS if s not in lowered]
        if missing:
            issues.append(f"These sections are missing: {', '.join(missing)}.")
        if not re.search(r"\[S\d+\]", text):
            issues.append("No statement cites a story: every fact and judgment must end with its ids, e.g. [S3][S12].")
        return issues

    # -- the whole loop --
    def run(self, brief, refs, max_age_days=14, today=None) -> AnalystResult:
        """
        brief  the finished brief, with [S12] ids (not the linked version)
        refs   {"S12": item} for the digest that brief was written from
        """
        today = today or date.today()
        steps = []
        headlines = "\n".join(headline(i, item) for i, item in refs.items())
        context = (f"Today is {today:%Y-%m-%d}. The material covers the last {max_age_days} days of news on "
                   "DiDi, Uber and Rappi, plus Rappi's promotions in force.\n\n")

        plan = self.plan(brief, headlines, steps)
        ids, evidence = self.research(plan, brief, refs, steps)

        user = (context
                + f"## The brief your team wrote\n\n{brief}\n\n"
                + f"## Your plan\n\n{json.dumps(plan, indent=2, ensure_ascii=False)}\n\n"
                + f"## Evidence: the stories you chose, in full\n\n{evidence}\n\n"
                + f"## Every news item (headlines; you may cite any of them)\n\n{headlines}\n\n"
                + WRITE_INSTRUCTIONS)
        text = split_grouped_ids(self._call(steps, "write", ANALYST_SYSTEM_PROMPT, user))

        for attempt in range(self.max_revisions + 1):
            issues = self.review(text, refs)
            if not issues:
                self.log("  review   ok")
                break
            self.log("  review   " + " ".join(issues))
            if attempt == self.max_revisions:
                steps.append(AgentStep("review", note="unresolved: " + " ".join(issues)))
                break
            revise = REVISE_INSTRUCTIONS.format(issues="\n".join(f"- {i}" for i in issues),
                                                valid_ids=", ".join(refs), draft=text)
            text = split_grouped_ids(self._call(steps, "revise", ANALYST_SYSTEM_PROMPT, revise))

        return AnalystResult(text=text, plan=plan, stories=ids, steps=steps)
