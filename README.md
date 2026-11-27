# Model FOMO

**Choose the right model for each prompt, on DigitalOcean.**

DigitalOcean customers can call 70+ models through one API, and many worry they picked the wrong one for a given prompt ("Model FOMO"). This project answers that worry with a **decision, not just more answers**: it runs one prompt on several DigitalOcean-hosted models in parallel, including DigitalOcean's own Inference Router, measures what each answer costs and how long it takes, scores its quality, and recommends **the cheapest or fastest model that is good enough for this prompt**.

It is built as a platform service: a FastAPI comparison service with an evaluation layer and a decision engine, used by a Gradio UI (or any HTTP client) through a streaming API.

**Contents:** [1. The brief](#1-the-brief-and-how-this-answers-it) · [2. Results at a glance](#2-results-at-a-glance) · [3. The experience](#3-the-experience) · [4. Architecture](#4-architecture) · [5. Design choices and trade-offs](#5-design-choices-and-trade-offs) · [6. Evidence from real runs](#6-evidence-from-real-runs-on-digitalocean) · [7. What the results do and do not show](#7-what-the-results-do-and-do-not-show) · [8. Roadmap](#8-roadmap-from-comparing-models-to-the-platform-choosing-for-you) · [9. How to run](#9-how-to-run) · [10. Project layout](#10-project-layout)

---

## 1. The brief and how this answers it

| The brief asks | How this project answers it | Where |
| --- | --- | --- |
| **Task:** build an experience that invokes **multiple models for a given input** | One prompt goes to up to six models at once; answers stream in as each model finishes, and a slow or failing model never blocks the others | [§3](#3-the-experience), [§4](#4-architecture) |
| **Task:** show a **combined view** | Answers side by side, plus one decision view: a recommendation, quality scores, cost and latency per model, total cost, where the answers agree and differ, and a merged best answer | [§3](#3-the-experience) |
| **Task:** using **DigitalOcean's AI products** | Serverless Inference (every model through one API), the Inference Router (the platform's own pick, as a candidate), embeddings; App Platform for hosting | [§4.6](#46-digitalocean-products) |
| **Task:** if it gets traction, **what else addresses the problem?** Build a **roadmap** | Four ways to address the worry (prevent, measure, remove the choice, keep it right), in four phases with success metrics, ending in a self-serve, personalized Inference Router | [§8](#8-roadmap-from-comparing-models-to-the-platform-choosing-for-you) |
| **Goal:** a PoC that is the best attempt in limited time | Working end to end on DigitalOcean, 34 automated tests, real runs on more than a dozen prompts, deployable to App Platform | [§6](#6-evidence-from-real-runs-on-digitalocean), [§9](#9-how-to-run) |
| **Explain design choices and trade-offs**, end to end | Every major decision with its reason and its cost | [§5](#5-design-choices-and-trade-offs), [§7](#7-what-the-results-do-and-do-not-show) |
| **Longer-term roadmap** | Now / Next / Later / Future, with the DigitalOcean products each phase builds on | [§8](#8-roadmap-from-comparing-models-to-the-platform-choosing-for-you) |

**Where it would live in DigitalOcean:** a **Compare** mode in the model playground, the same capability as an API endpoint next to `/chat/completions` (so customers can run comparisons in scripts or CI), and the front door to the **Inference Router**, where the choice is eventually automated (roadmap Phase 3).

---

## 2. Results at a glance

From real runs on DigitalOcean (details in [§6](#6-evidence-from-real-runs-on-digitalocean)):

- **A cheaper model was good enough for every test prompt.** Where the best-scoring answer came from an expensive model, a model within 0.5 points cost **2–90× less**.
- **But not always the same cheap model.** The single cheapest model was good enough in only 2 of 6 benchmark prompts, so the right choice really is per prompt. That is the case for this product.
- **DigitalOcean's Inference Router stayed within 0.5 points of the best answer in 6 of 6 prompts**, always using a cheap model.
- **Cost and speed point to different models.** On one long prompt, the cheapest good-enough answer was 90× cheaper than the best, while the fastest good-enough answer came back in 11 s, against 87 s for the slowest model.
- **List prices do not predict cost.** A model with a lower list price cost more than a pricier one on the same prompt, because of 4,000 hidden reasoning tokens.
- **Six comparisons cost $0.118 in total.**

---

## 3. The experience

1. **Write a prompt and pick models.** Only models that can answer a prompt are offered, grouped as Recommended (five families, cheapest to most expensive, pre-selected), Task routers and Other, each with its price. Models the account cannot use are detected at startup and left out.
2. **All models run in parallel.** Each answer appears the moment its model finishes, with its time, tokens and cost. A model that fails shows the reason on its own card.
3. **Vote blind.** Answers are shown as Response A, B, C in shuffled order; names, costs and scores stay hidden until the user votes or clicks *Reveal*, so the vote is not influenced by brand or by the scores.
4. **See the decision.** A recommendation such as *"Inference Router (general) (routed to DeepSeek V4 Flash) is enough for this prompt: it scores 4.75/5, within 0.5 of the best (Kimi K3.1 Pro, 5.0/5) and costs 89.7× less. For speed instead: GLM 5.3 (11.2 s, 1.6× faster, $0.010)."*, plus tiles for the cheapest good-enough model, the fastest good-enough model, the top score and the total cost of the comparison, and where the answers agree and differ.
5. **Change the priority** between *lowest cost*, *speed* and *balanced*: the recommendation updates instantly, recomputed from the saved run with no new model calls.
6. **Read the combined answer**, a merge of the strongest parts of every answer, which arrives after the decision so it never delays it.

---

## 4. Architecture

### 4.1 Design principle

**The backend is the product; user interfaces are clients of it.** All logic (calling models, measuring, scoring, deciding, storing) lives in one FastAPI service with a small HTTP API. The Gradio UI, a script or a CI job all use the same API. In a DigitalOcean deployment this service would sit behind the console's Compare mode and a public endpoint.

Inside the service, **measuring, evaluating and deciding are separate layers**. Model calls produce measured facts (cost, latency, tokens); the evaluation layer adds independent signals; the decision engine combines them with the customer's priority. Each part can be replaced without touching the others.

### 4.2 Components

```mermaid
flowchart TB
  subgraph Clients["Clients (HTTP + Server-Sent Events)"]
    G["Gradio UI · ui.py"]
    X["Scripts / CI"]
  end

  subgraph Service["Comparison service · FastAPI"]
    O["Orchestrator<br/>parallel fan-out · streaming · cancellation"]
    A["Inference adapter<br/>2 APIs · retries · reasoning budgets · cost metering"]
    subgraph Eval["Evaluation layer: independent signals"]
      M["Measured<br/>cost · latency · tokens"]
      Q["Quality scorer<br/>rubric scores"]
      S["Agreement<br/>embeddings"]
      V["Human preference<br/>blind votes"]
    end
    D["Decision engine<br/>quality gate → cost / speed / balanced"]
    ST[("Store<br/>runs · votes · preference pairs")]
  end

  subgraph DO["DigitalOcean AI platform"]
    SI["Serverless Inference<br/>one OpenAI-compatible API"]
    IR["Inference Router<br/>general · coding · writing · KB"]
  end

  G --> O
  X --> O
  O --> A
  A --> SI
  A --> IR
  IR --> SI
  O --> Eval
  Eval --> D
  Q --> A
  S --> A
  D --> ST
  V --> ST
```

### 4.3 Request lifecycle

```mermaid
sequenceDiagram
  participant UI as UI / client
  participant API as Comparison service
  participant DO as DigitalOcean inference
  UI->>API: POST /api/compare/stream (prompt, models, priority)
  par one call per model, in parallel
    API->>DO: chat/completions (or /responses)
    DO-->>API: answer, token usage, model used
    API-->>UI: event: result (answer, time, tokens, cost)
  end
  par evaluation, in parallel
    API->>DO: quality scores (anonymised, shuffled answers)
    API->>DO: embeddings (agreement)
    API->>DO: combined answer
  end
  API-->>UI: event: analysis (scores, decision, cost)
  API-->>UI: event: synthesis (combined answer, final cost)
  UI->>API: POST /api/vote (blind)
  UI->>API: GET /api/runs/{id}/summary?optimise=speed
```

Closing the page cancels any model call still running, so nobody pays for answers no one will see.

### 4.4 The evaluation layer: several independent signals

No single signal decides. Cost and latency are **measured, never estimated by a model**; quality is scored; human preference and the platform's own pick are collected beside them.

| Signal | How it is obtained | Kind | Used for |
| --- | --- | --- | --- |
| **Cost** | Tokens reported by the API × catalog price, including hidden reasoning tokens and any retry (both are billed) | Measured | Decision (cost priority), total cost of the comparison |
| **Latency** | Wall-clock time per call, plus seconds per 1,000 tokens (fairer across answer lengths) | Measured | Decision (speed priority) |
| **Quality score** | Four criteria (correctness, completeness, instruction following, clarity), 1–5, from a scoring model that sees anonymised, shuffled answers. Today an LLM from a family not among the candidates (Qwen3.8 Max) | Scored | Quality gate |
| **Agreement** | Mean pairwise similarity of the answers' embeddings | Measured | How much model choice matters for this prompt; fallback when no scores |
| **Human preference** | Blind votes, one per run | Collected | Leaderboard; preference pairs `(prompt, chosen, rejected)` for router personalization |
| **Platform pick** | The Inference Router as a candidate, showing which model it chose | Observed | Is the platform's default already good enough? |

The decision engine only needs a quality score per answer, so the scorer is replaceable: the scoring model is a setting (`JUDGE_MODEL`), and code-based checks, human-calibrated scores or a reward model can replace or join it without changing anything else (roadmap Phase 2).

### 4.5 The decision engine

1. **Quality gate:** an answer is *good enough* if its score is within `QUALITY_MARGIN` (0.5 of 5) of the best answer.
2. **Customer priority** among the good-enough answers: **lowest cost**, **speed**, or **balanced** (each answer's cost and time relative to the best of each, lowest sum wins).
3. **Always name the alternative:** *"… 89.7× cheaper. For speed instead: GLM 5.3 (11.2 s, 1.6× faster)."*

Speed or cost can never override the quality gate: a fast or cheap answer that is not good enough is never recommended. Changing the priority is recomputed from the saved run (`GET /api/runs/{id}/summary`), with no new model calls.

### 4.6 DigitalOcean products

| Product | How it is used |
| --- | --- |
| **Serverless Inference** | Every candidate through one OpenAI-compatible endpoint (`https://inference.do-ai.run/v1`): adding a model is a line in `models.yaml`, not new code. Both `/chat/completions` and `/responses` are supported |
| **Inference Router** | `router:general` is added to every comparison as the platform's own pick, with the model it routed to. The task routers (`router:software-engineering`, `router:writing`, `router:knowledge-base-document`) can be compared too ([§6.4](#64-what-the-inference-routers-do)) |
| **Embeddings** (GTE Large EN v1.5 on Serverless Inference) | Agreement between answers |
| **App Platform** | Hosting from GitHub with the Python buildpack, or as a container; the key as an encrypted secret |
| **Managed PostgreSQL** | The production store (the PoC uses SQLite; the schema is plain SQL) |

The roadmap builds on **Batch Inference**, **Agents and Knowledge Bases**, agent evaluations and a personalized **Inference Router** ([§8](#8-roadmap-from-comparing-models-to-the-platform-choosing-for-you)).

### 4.7 Reliability built in

Found and fixed against the real platform, each covered by a test:

| Situation on the real platform | What the service does |
| --- | --- |
| A model is temporarily overloaded (HTTP 429/5xx, e.g. 529 "Platform overloaded") | One retry after a short wait; otherwise the failure shows on that model's card only |
| A model accepts prompts only through `/responses` | Detected once from the rejection, then remembered |
| A model rejects a custom temperature | Retried without it, then remembered |
| A reasoning model spends its whole budget thinking and writes nothing | Reasoning models get a larger budget (8,192 tokens); if one still writes nothing, it is retried once with low reasoning effort, shown on the card, with both attempts' tokens and cost counted |
| A slow model | Per-model timeout (180 s) with a clear message; the others are unaffected |
| An answer stops at the length limit | Detected from the API's stop reason and labelled; the scorer is told why it stops |
| The account or key cannot use a model | Found at startup with one tiny request per model (refused requests are free) and left out of the picker |
| The user closes the page | Pending model calls are cancelled |

### 4.8 Modules

| Module | Responsibility |
| --- | --- |
| `app/main.py` | HTTP API, orchestration (parallel fan-out, streaming, cancellation), decision engine, cost breakdown |
| `app/adapter.py` | Inference adapter over DigitalOcean Serverless Inference: both APIs, retries, reasoning budgets and effort, cost and latency metering, access checks. Never raises: failures come back as data |
| `app/judge.py` | Quality scorer (anonymised, shuffled, escaped, length-bounded answers; fixed rubric) and the combined answer, as two separate calls |
| `app/agreement.py` | Agreement between answers (embeddings, with a word-overlap fallback) |
| `app/store.py` | Runs, blind votes (one per run), leaderboard, preference-pair export, saved-run lookup |
| `app/config.py` | Settings from environment variables and the model catalog (`models.yaml`) |
| `ui.py` | Gradio UI. A client of the API only (`API_URL`), so it runs and deploys separately |

**API:** `GET /api/models` · `POST /api/compare/stream` · `POST /api/compare` · `GET /api/runs/{id}/summary` · `POST /api/vote` · `GET /api/leaderboard` · `GET /api/preferences/export` · `GET /healthz`. Interactive docs at `/docs`.

---

## 5. Design choices and trade-offs

| Choice | Why | Trade-off |
| --- | --- | --- |
| **Service + thin clients** | One place for all logic; any UI, script or the DigitalOcean console can use it | Two processes to run locally (one command: `./run.sh`) |
| **Parallel fan-out, streamed per model** | The fastest answers appear at once; a slow model never blocks the rest | Cost and quota scale with the number of models, so it is capped (`MAX_MODELS`, 6). No time-to-first-token yet: token streaming is a follow-up |
| **Measure cost and latency, score only quality** | Measured facts are exact; asking a model to weigh them would add noise | The decision depends on the quality scorer's accuracy ([§7](#7-what-the-results-do-and-do-not-show)) |
| **Quality gate, then the customer's priority** | Customers trade off differently: a chatbot needs speed, a batch job low cost. A quality gate first means neither can buy a bad answer | The 0.5-point margin is a product choice, not yet calibrated |
| **Scorer from a different model family than the candidates; anonymised, shuffled, escaped answers** | Limits self-preference, position and name bias, and prompt injection through an answer. The page warns if the scorer is also a candidate or a router chose it | Position bias is randomised per request, not removed |
| **Combined answer as a separate call** | A long merged answer inside the scores' JSON often ran out of tokens and lost the scores too | One more call per comparison, shown in the total cost |
| **Blind voting, one vote per run** | Votes cast after seeing names and scores mostly repeat them; blind votes are clean preference data for the roadmap | One extra click to reveal; the export uses blind votes only |
| **Router as a candidate** | Shows whether the platform's default pick is already good enough | Billed at the routed model's price |
| **Generous length limits** (4,096 tokens; 8,192 for reasoning models) | Billing is per token written, so a high ceiling prevents cut-off answers without raising normal costs | Long prompts take as long as the slowest model (up to the 180 s timeout) |
| **Default reasoning effort, low effort only on a retry** | Compares models as customers call them; the retry rescues models that over-think an ambiguous prompt | A retried model ran under different conditions; the card says so |
| **Only chat models offered; unusable models found at startup** | The brief is about answering a prompt; embedding, image, speech and video models cannot | Non-chat models are matched by name patterns; a new model type may need one |
| **Curated price table** | Cost is the main counterweight to FOMO | Prices are configured in `models.yaml`, not fetched; an unpriced model shows "n/a" rather than a guess |
| **Gradio UI** | Python only, quick to read and change; six fixed answer slots suit the six-model limit; model names never reach the browser during a blind vote | A large dependency and a standard look |
| **SQLite** | Zero setup for a PoC | App Platform's disk is temporary, so production uses Managed PostgreSQL |
| **No authentication or rate limits** | Out of scope for a PoC | Needed before exposure: every comparison multiplies spend |

---

## 6. Evidence from real runs on DigitalOcean

**Setup.** Candidates: DeepSeek V4 Flash ($0.14 / $0.28 per 1M input / output tokens), Ministral 3 14B, GPT-oss-120b, GLM 5.3 and Kimi K3.1 Pro ($2 / $10): five model families, cheapest to most expensive, plus `router:general`. Quality scores and the combined answer: Qwen3.8 Max, a family not among the candidates. The account's plan allowed 20 chat models (no Anthropic or proprietary OpenAI models), so the lineup is drawn from those.

### 6.1 Six prompt types

Run on 2026-11-26 (with the earlier length limits of 1,500 / 4,096 tokens).

| Prompt | Recommended (score / 5) | Best-scoring answer | Recommended is cheaper by | Router chose | Total cost |
| --- | --- | --- | --- | --- | --- |
| Concepts + code (mutex vs semaphore) | Router → GLM 5.3 Flash (5.0) | GLM 5.3 (5.0) | 11.6× | GLM 5.3 Flash (5.0) | $0.0548 |
| Factual (capital of Australia) | Ministral 3 14B (5.0) | same | – | DeepSeek V4 Flash (4.75) | $0.0063 |
| Reasoning (count the r's) | Router → DeepSeek V4 Flash (5.0) | GPT-oss-120b (5.0) | 2.1× | DeepSeek V4 Flash (5.0) | $0.0084 |
| Coding (merge intervals) | Ministral 3 14B (4.75) | GLM 5.3 (5.0) | 78.4× | DeepSeek V4 Flash (5.0) | $0.0145 |
| Writing (5 bullets) | DeepSeek V4 Flash (5.0) | GLM 5.3 (5.0) | 65.1× | GLM 5.3 Flash (5.0) | $0.0233 |
| Instruction (exactly 3 words) | DeepSeek V4 Flash (4.75) | same | – | DeepSeek V4 Flash (4.25) | $0.0108 |

All six cost **$0.118**. The scoring and the combined answer were 43% of that.

### 6.2 Cost vs speed on a long answer

Prompt: *"Explain diff between DPO and PPO in RL?"* (2026-11-27, current limits). All six models answered in full.

| Priority | Recommended | Why |
| --- | --- | --- |
| Lowest cost | Router → DeepSeek V4 Flash (4.75, $0.0004, 18.4 s) | 89.7× cheaper than the best-scoring answer (Kimi K3.1 Pro, 5.0) |
| Speed | GLM 5.3 (5.0, 11.2 s) | Fastest good-enough answer; GPT-oss-120b needed 86.7 s and 5,629 tokens |
| Balanced | Router → DeepSeek V4 Flash | Best combined cost and time of the four good-enough answers |

### 6.3 Findings

1. **A cheaper model was enough every time**, but **which one varied**: the cheapest model was good enough in only 2 of the 6 prompts in §6.1 (Ministral miscounted the letters per word, and answered in two words when asked for three).
2. **The Inference Router stayed within 0.5 points of the best in 6 of 6 prompts**, choosing DeepSeek V4 Flash four times and GLM 5.3 Flash twice.
3. **List price does not predict cost.** GLM 5.3 lists cheaper than Kimi K3.1 Pro but cost more on the first prompt (4,068 output tokens, mostly hidden reasoning, and 23.6 s).
4. **The analysis is a large share of spend** (43%), which is why the total cost is shown and why a cheaper scorer and suggestions before running are on the roadmap.
5. **Reasoning models can over-think ambiguous prompts.** On *"explain decision-1 model?"* (not an established term), two reasoning models spent their entire budget thinking and wrote nothing. With low reasoning effort, GLM 5.3 answered in 2.8 s and 490 tokens. This is what the low-effort retry handles.
6. **The real platform needs defensive engineering**: overload errors, a model that rejects a custom temperature, `/responses`-only models and empty reasoning answers all occurred and are handled ([§4.7](#47-reliability-built-in)).

### 6.4 What the Inference Routers do

The same four prompts sent to each router, showing the model it chose (one call each, $0.0098 in total):

| Prompt | `general` | `software-engineering` | `writing` | `knowledge-base-document` |
| --- | --- | --- | --- | --- |
| Coding | DeepSeek V4 Flash | **GLM 5.3** ($0.0081, 9.7 s) | DeepSeek V4 Flash | DeepSeek V4 Flash |
| Writing | DeepSeek V4 Flash | DeepSeek V4 Flash | **GLM 5.3 Flash** | DeepSeek V4 Flash |
| Question about a document | DeepSeek V4.1 Flash | DeepSeek V4 Flash | DeepSeek V4 Flash | **GLM 5.3 Flash** |
| General | DeepSeek V4 Flash | DeepSeek V4 Flash | **Qwen3.8 Max** | DeepSeek V4 Flash |

Each task router spends more only on its own kind of task. On a coding prompt the software-engineering router paid about 70× more than the general router; in §6.1 the stronger coding model scored 5.0 against 4.75. **This product measures whether choosing by task pays off for a given prompt**, which is the same Model FOMO question applied to routers.

---

## 7. What the results do and do not show

**What this is:** a per-prompt decision aid. Each model answers once, a scoring model rates the answers, and cost and latency are measured. The bias controls, the blind human votes and the measured costs make the decision honest and transparent.

**What it is not yet:** a statistical evaluation. To be clear about the limits:

| Limit | Evidence from the real runs | How the roadmap closes it |
| --- | --- | --- |
| **One answer per model.** Model outputs vary between runs, so one answer cannot separate a model's quality from chance | The same prompt gave GLM 5.3 no answer once and a good answer in 5.4 s the next time | Batch evaluation with several samples per model and score ranges (Phase 2) |
| **The quality scorer is not yet calibrated against human ratings** | It miscounted words on the three-word prompt, slightly preferred longer answers, and scored a confident answer about an unknown term (4.75) above honest "this term is ambiguous" answers (3.25–3.5) | Human-rated calibration set, code-based checks first, a second scorer, an "acknowledges uncertainty" criterion (Phase 2) |
| **The 0.5-point margin is a product choice** | Scores move in 0.25 steps | Set the margin from the scorer's measured noise |
| **Latency from one run is noisy** | Overload errors and retries changed times between runs | Repeated measurement in batch evaluation; time to first token with token streaming |
| **A dozen-odd prompts are a demonstration, not a benchmark** | One account plan, two days | Evaluation on each customer's own workload (Phase 2) |

The design keeps these limits visible: every number on the page comes from a stated source, retries and length limits are labelled on each answer, and the decision always shows both the cost and the speed alternative.

---

## 8. Roadmap: from comparing models to the platform choosing for you

Comparing answers is the first answer to Model FOMO, not the only one. The worry can be addressed at four points in a customer's journey:

| Approach | The customer's question | What we build |
| --- | --- | --- |
| **Prevent** | "Which models should I even try?" | Suggestions before running; model cards with quality, cost and latency per task |
| **Measure** | "Which model is best for *my* workload?" | Evaluation on the customer's own prompts, with quality vs cost vs latency curves |
| **Remove the choice** | "Can the platform choose for me?" | A per-customer, personalized Inference Router, and cascade routing |
| **Keep it right** | "Is my choice still right as new models ship?" | Automatic re-evaluation, alerts, canary rollouts |

Each phase produces the data the next one needs.

### Phase 1: Compare (this PoC) · Now
Compare mode in the console and as an API: parallel calls, quality gate, cost / speed decision, router column, blind votes and preference export.
**Success metrics:** share of comparisons where the user moves to a cheaper or faster model; repeat use of Compare per account.

### Phase 2: Guide and evaluate (Prevent + Measure) · Next
- **Suggest models before running:** classify the prompt's task and pre-select 2–3 models. A first version can simply suggest the matching task router, which DigitalOcean already offers.
- **Model cards by task** in the model catalog: quality, cost and latency per task type, from anonymised, opt-in comparison data. At launch they start from public benchmarks and DigitalOcean's own evaluation sets.
- **Evaluate on your own workload** with **Batch Inference**: several samples per model, score ranges, and curves such as *"for your summarisation prompts, model X matches the frontier model at a fraction of the cost"*.
- **Compare models for my agent**, with its **knowledge base** context; reuse the same rubric in agent evaluations.
- **A stronger quality scorer:** code-based checks first (word counts, formats, valid JSON, unit tests for code), calibration against human ratings, a second scorer, and an "acknowledges uncertainty" criterion.

**Success metrics:** customers who switch to a cheaper or better model after evaluating; suggestion acceptance rate.

### Phase 3: Learn (Remove the choice) · Later
- Blind votes, scores and implicit production signals (regenerations, edits, retries) become **preference data**; `/api/preferences/export` already emits `(prompt, chosen, rejected)` pairs. Most signal will be implicit, because most customers never vote.
- **Self-serve router personalization per customer** (today set up manually by a DigitalOcean team), switched on once there is enough data to beat the default router on a held-out set.
- **Cascade routing:** try a cheap model first and escalate only when a quick check fails, the production-time answer to FOMO at a fraction of the cost of comparing.
- **Promotion gate:** a new routing policy ships only if it beats the current one per task, at equal or lower cost.

**Success metrics:** cost saved at equal or better quality; share of traffic through the router.

### Phase 4: Optimize continuously (Keep it right) · Future
- **New-model alerts:** re-run the customer's evaluation set when a model lands: *"model Y beats your current pick on most of your prompts at lower cost; switch?"*
- **Shadow traffic and canary routing** with automatic rollback; drift monitoring.
- **Distillation** for high-volume tasks, as a separate investment with its own business case.

**Success metrics:** time from a model's release to adoption where it wins; regressions caught before full rollout.

### Throughout
Safety floors on every routed model; every routed answer says which model answered and why; per-project budgets and fan-out caps; a free monthly allowance of comparisons; comparison data used only with opt-in, aggregated and anonymised.

| Phase | Customer outcome | Platform capability | Key metric |
| --- | --- | --- | --- |
| 1 Compare | "I can see the trade-offs" | Parallel calls, quality gate, cost / speed decision | Users moving to a cheaper or faster model |
| 2 Guide and evaluate | "I know the best model for my workload" | Suggestions, model cards, batch evaluation, calibrated scoring | Customers switching after evaluation |
| 3 Learn | "The platform picks it for me" | Personalized router, cascade routing | Cost saved at equal quality |
| 4 Optimize | "It stays right as models change" | Re-evaluation, canaries, distillation | Time to adopt a better model |

---

## 9. How to run

Requires Python 3.10+ (3.12 recommended).

**1. Set up (once)**

```bash
cd model-fomo
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your key after MODEL_ACCESS_KEY=
```

To get a key: DigitalOcean control panel → **Inference Engine → Model Access Keys → Create model access key**. Allow all models and all routers, and choose "No VPC network". Keep the key in `.env` only.

**2. Run**

```bash
./run.sh                    # starts the comparison service (:8080), then the Gradio UI (:7860)
```

Open **http://localhost:7860**. The recommended five models are pre-selected and the general router is added automatically: enter a prompt and click **Compare 6 models**. Ctrl+C stops both. After changing backend code, restart `run.sh`.

The two parts can also run separately (e.g. on different machines):

```bash
set -a; source .env; set +a
uvicorn app.main:app --port 8080                  # service; API docs at http://localhost:8080/docs
API_URL=http://localhost:8080 python ui.py        # UI; talks to the service only over HTTP
```

The service itself has no page: http://localhost:8080 opens its interactive API docs.

**3. Automated tests** (no credits used; the inference API is mocked)

```bash
pytest -q                   # 34 tests
```

**4. Try it end to end in the UI** (real DigitalOcean calls, about $0.01–0.10 per comparison)

With `./run.sh` running, open http://localhost:7860 and check each step:

| # | Do | Expect |
| --- | --- | --- |
| 1 | Look at the model list | Five recommended models pre-selected, each with its price; task routers; "Other models"; a note on how many models your plan does not allow (hidden); the button reads **Compare 6 models** |
| 2 | Enter a prompt with a clear answer, e.g. *Is 1001 a prime number? Show the factorisation if not.*, and click **Compare 6 models** | Cards titled *Response A–F* fill in as each model finishes, without names or costs; the status line counts *"4 of 6 answered… waiting for 2 models"* |
| 3 | Wait for the analysis | *"Analysis ready. Which answer is best?"*, a **Reveal without voting** button, and **This one is best** on each card |
| 4 | Click **This one is best** on one card | *"Vote recorded … (blind)"*; names, scores, cost and time appear; cards re-sort best first; the recommended card is highlighted; the summary shows the recommendation, five tiles, the agreement bar and where the answers agree and differ |
| 5 | Switch **Then optimise for** to *Fastest*, then *Balanced* | The recommendation changes at once, with no new model calls, and names the other option (*"For cost instead: …"*) |
| 6 | Open **Combined best answer** | One merged answer |
| 7 | Open **Leaderboard from user votes** and click **Refresh** | Your vote is counted |
| 8 | Also tick a task router | The button reads **Compare 7 models**, is disabled, and says *"7 selected: the limit is 6."* |

For a longer test, try *Explain the difference between DPO and PPO in reinforcement learning.*: reasoning models take up to about 90 seconds, every answer arrives complete, and the cheapest and fastest good-enough models differ.

**Without the UI**, one request exercises the whole backend:

```bash
curl -sN localhost:8080/api/compare/stream -H "Content-Type: application/json" \
  -d '{"prompt": "What is 12 x 12? Answer with the number only.", "models": ["deepseek-v4-flash-0731", "mistral-3-14B"]}' \
  | grep '^event:'
```

Expected events: `start`, three `result` (two models plus the router), `analysis`, `synthesis`, `done`.

**5. Deploy to App Platform (optional)**

- **From GitHub, no Docker:** put `model-fomo` in a GitHub repo, set the repo name in `.do/app.yaml`, run `doctl apps create --spec .do/app.yaml`, then add `MODEL_ACCESS_KEY` as an encrypted secret. The Python buildpack installs `requirements.txt` and starts `run.sh`.
- **As a container:** `docker build -t model-fomo .` and `docker run --env-file .env -p 7860:7860 model-fomo`, or push the image to DigitalOcean Container Registry and deploy it on App Platform.

**Configuration** (`.env`; defaults in `.env.example`)

| Variable | Purpose |
| --- | --- |
| `MODEL_ACCESS_KEY` | DigitalOcean model access key (secret) |
| `JUDGE_MODEL` | Quality-scoring model; choose a strong model from a family not among the candidates (default `qwen3.8-max`) |
| `EMBEDDING_MODEL` | Embedding model for agreement (default `gte-large-en-v1.5`; without one, word overlap is used) |
| `ROUTER_MODEL` | Router added to every comparison (default `router:general`) |
| `QUALITY_MARGIN` | Points within the best score that count as good enough (default 0.5 of 5) |
| `MAX_MODELS` | Models per comparison, including the router (default 6) |
| `REQUEST_TIMEOUT_S` | Seconds each model call may take (default 180) |
| `REASONING_MIN_TOKENS` | Length limit for reasoning models (default 8,192; other models 4,096). A ceiling, not a target: billing is per token written |
| `CHECK_ACCESS` | Find models this account cannot use at startup (default `true`) |

**How the candidates were chosen.** Only chat models can be candidates. The recommended lineup covers five families from the cheapest to the most expensive, which is what makes "a cheaper model is enough" visible. The router is the platform's own candidate. The scoring model is from a family not among the candidates, to limit self-preference, and the embedding model is a measuring tool, never a candidate.

---

## 10. Project layout

```
model-fomo/
├── app/                FastAPI comparison service
│   ├── main.py         API, orchestration, decision engine
│   ├── adapter.py      inference adapter (DigitalOcean Serverless Inference)
│   ├── judge.py        quality scorer and combined answer
│   ├── agreement.py    agreement between answers
│   ├── store.py        runs, votes, preference pairs
│   └── config.py       settings and model catalog
├── ui.py               Gradio UI (client of the API)
├── models.yaml         model catalog: labels, families, prices, reasoning models
├── tests/              34 tests against a mocked inference API
├── run.sh              starts the service and the UI
├── Dockerfile          optional container
├── .do/app.yaml        App Platform spec
├── requirements.txt
└── .env.example        configuration template
```

**Known operational limits:** no authentication, rate limits or per-user quotas yet; SQLite is temporary on App Platform (use Managed PostgreSQL); answers stream per model, not per token; blind voting hides names in the UI, but the API returns them, so it is a usability control, not a security boundary.
