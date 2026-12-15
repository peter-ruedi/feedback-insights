# Feedback Insights

[![tests](https://github.com/peter-ruedi/feedback-insights/actions/workflows/ci.yml/badge.svg)](https://github.com/peter-ruedi/feedback-insights/actions/workflows/ci.yml)

Ask plain-English questions about thousands of open-ended comments ("What do people say about pricing?") and get the comments that answer them, found by meaning rather than keywords. Through its MCP server, Claude can search the same comments and write up themes, each backed by the comment IDs and quotes it came from.

**[Live demo](https://feedback-insights.onrender.com)**: 2,995 public Yelp reviews. The API runs on a free plan that sleeps when idle, so the first question can take up to a minute; later ones are quick.

![The web page: a question, ranked comments with star ratings and similarity](docs/web-ui.png)

![Claude Code answering a question through the Feedback Insights MCP server](docs/mcp-claude-code.png)

## How it works

```mermaid
flowchart LR
    B[Browser<br/>React page] -->|POST /ask| API[FastAPI]
    C[Claude Code /<br/>Claude Desktop] -->|MCP tools| MCP[MCP server]
    API --> S[Shared search code]
    MCP --> S
    S -->|embed question,<br/>cosine search| DB[(PostgreSQL<br/>+ pgvector)]
```

1. **Embedding:** every comment is turned into a 384-number vector with `all-MiniLM-L6-v2`, run locally through fastembed (ONNX, no PyTorch). Similar meanings get similar vectors.
2. **Retrieval:** a question is embedded the same way, and one pgvector query (`ORDER BY embedding <=> question LIMIT k`, backed by an HNSW index) returns the closest comments.
3. **Two ways in, one core:** the web page calls the FastAPI `/ask` endpoint; Claude calls the MCP server's tools. Both use the same search code. The browser doesn't go through MCP: MCP is a protocol between an AI app and its tools, so a web page simply uses HTTP. For the page to use the MCP server, the backend would need its own AI client calling it, which means paying for Claude on every visitor's question.
4. **Generation:** Claude reads the retrieved comments and groups them into themes with cited comment IDs and quotes.

## Evaluation

Retrieval is measured against **25 hand-labeled questions** ([`eval/questions.yaml`](eval/questions.yaml)): common topics, narrow ones, non-restaurant businesses, unanswerable ones, and paraphrase pairs. For each question I judged the top 30 search results as relevant or not, shuffled and without their rank or score, so the system's ranking couldn't sway the labels ([`eval/label.py`](eval/label.py)).

| Metric | Score | Meaning |
| --- | --- | --- |
| MRR | 0.96 | The first result is relevant on 23 of 25 questions |
| Precision@10 | 0.79 | About 8 of the top 10 results are relevant |
| Recall@20 | 0.84 | Share of relevant comments found, out of what fits in the top 20 |
| R-precision | 0.76 | Relevant comments mostly outrank irrelevant ones |
| Hit@10 | 1.00 | Every answerable question gets a relevant result in the top 10 |

```bash
make eval        # scores search against the labels; details in eval/run_retrieval.py
```

What it showed:

- **Broad topics are near-perfect; compound or abstract ones are weaker.** Staff and salons score 0.97 R-precision and prices 0.93; "Was the car repair shop honest?" scores 0.44, and "How did the business handle complaints?" 0.57. A single embedding blends two conditions into one direction.
- **A similarity cut-off can't detect unanswerable questions.** The best match for "drone deliveries" (nothing relevant) scores 0.44, higher than the best match for "Is it too noisy?" (12 relevant comments, 0.42).
- **Wording changes which comments you get, not their quality.** Two phrasings of "how do staff treat customers?" share only 1 of their top 10 results, yet both score 0.97 R-precision: each surfaces a different subset of about 30 relevant comments.

### Citations

Search finding the right comments is half of it; the other half is Claude staying faithful to them. [`eval/collect_answers.py`](eval/collect_answers.py) asks Claude Code every eval question headless (`claude -p`), with only the two feedback tools available, and saves its themes, cited comment IDs and quotes, plus the IDs its searches actually returned. [`eval/check_citations.py`](eval/check_citations.py) then checks each citation against the database.

| Check | Result |
| --- | --- |
| Cited comment IDs that exist | 627 / 627 |
| Cited IDs that Claude's own searches returned | 627 / 627 |
| Quotes found in the cited comment (complete words, same punctuation) | 210 / 211 |

```bash
python eval/collect_answers.py --name baseline   # asks Claude; about 10 minutes for 27 questions
python eval/check_citations.py --name baseline
```

No invented or unretrieved IDs. The one missing quote is a paraphrase: the review says "10 mins", Claude quoted "10 minutes". The first run flagged three more, and those turned out to be a data bug, not Claude: the dataset stores quotation marks as `\"` and accents as `\u00e9`, so the page showed `the \"elegant\" dining`. I fixed the decoding at ingest, updated and re-embedded the affected comments, and reran the retrieval eval: every metric stayed within 0.02.

The check proves the citations are real, not that the themes are good summaries; that would need a human read or a second model as a grader.

## Tech stack

| Layer | Tools |
| --- | --- |
| Backend | Python, FastAPI, psycopg 3 |
| Search | PostgreSQL + pgvector (HNSW, cosine distance) |
| Embeddings | fastembed (ONNX) running the `all-MiniLM-L6-v2` model (384 dims) |
| AI integration | MCP Python SDK v2 (tools + a prompt) |
| Frontend | React, TypeScript, Vite |
| Quality | pytest, GitHub Actions (incl. a real pgvector database and an MCP protocol test over stdio); a hand-labeled retrieval eval |
| Hosting | Render (API and page), Neon (database) |

## Use it with Claude

The MCP server gives Claude two tools and one prompt:

| Name | Kind | What it does |
| --- | --- | --- |
| `search_feedback(question, k)` | tool | The `k` comments closest in meaning to the question, with IDs, ratings and similarity |
| `feedback_stats()` | tool | Total comments, embedded comments, and comments per star rating |
| `analyze_feedback` | prompt | Ready-made instructions: search, group into 2–5 themes, cite IDs, quote, don't invent |

The repo includes `.mcp.json`, so Claude Code picks up the server when started in the project folder (after the local setup below):

```bash
claude
/mcp                                                   # feedback-insights should show as connected
/mcp__feedback-insights__analyze_feedback What do people say about service?
```

Or just ask: *"Using the feedback-insights tools, what do people say about prices?"*

## Run it locally

Needs Python 3.11+, Node 20+, and either Docker or PostgreSQL 16+.

```bash
cp .env.example .env
```

**Option A: Docker** (Postgres + pgvector in a container on port 5433)

```bash
docker compose up -d
```

**Option B: an existing PostgreSQL** (tested with PostgreSQL 18 on Ubuntu/WSL)

```bash
sudo apt install postgresql-18-pgvector        # match your Postgres version
sudo -u postgres psql -c "CREATE USER feedback WITH PASSWORD 'feedback';"
sudo -u postgres psql -c "CREATE DATABASE feedback OWNER feedback;"
sudo -u postgres psql -d feedback -c "CREATE EXTENSION vector;"
psql postgresql://feedback:feedback@localhost:5432/feedback -f db/init.sql
sed -i 's/localhost:5433/localhost:5432/' .env  # point at your Postgres
```

**Then, either way:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[fetch,dev]"

python -m setup.fetch_dataset --n 3000     # public Yelp reviews -> data/yelp_sample.csv
python -m setup.ingest data/yelp_sample.csv --source yelp_review_full
python -m setup.embed                      # local all-MiniLM-L6-v2, no API key needed

pytest
```

Check it worked:

```bash
psql "$(grep DATABASE_URL .env | cut -d= -f2)" -c \
  "SELECT count(*) AS total, count(embedding) AS embedded FROM comments;"
```

**Start the API and the page** (one command; Ctrl+C stops both):

```bash
cd web && npm install && cd ..             # first time only
make dev                                   # API on http://localhost:8001, page on http://localhost:5173
```

Or run them in two terminals: `make api` and `cd web && npm run dev`.

Optional: set `ANTHROPIC_API_KEY` in `.env` and `/ask` also returns Claude-written themes.

## Deploying

`render.yaml` defines both services on Render's free plan: the API (Python) and the page (static site). The database is a free Neon project with pgvector, loaded from a local machine with `DATABASE_URL` pointing at Neon. Three settings are entered in the Render dashboard: `DATABASE_URL`, `ALLOWED_ORIGINS` (the page's address, for CORS) and `VITE_API_URL` (the API's address, baked into the page at build time).

## Design decisions

- **The web page does retrieval only; Claude writes themes through MCP.** That keeps the public site free and fast, and Claude runs on my own Claude plan. With an API key, `/ask` adds summaries via a forced tool call with a JSON schema, and any comment ID Claude cites that wasn't retrieved is dropped.
- **fastembed instead of sentence-transformers.** Same model and vectors (checked: cosine similarity 1.00000 on 200 comments), but without PyTorch, so the API fits in a 512 MB server.
- **Consistent numbers:** `feedback_stats` reads all its counts in one SQL statement, so they come from one database snapshot even while data is loading.
- **Safe to re-run:** loading skips comments already stored (`ON CONFLICT DO NOTHING`, counted with `rowcount`); embedding only picks up comments without a vector, and stops with an error rather than looping if the model returns the wrong number of vectors.
- **Tested at the protocol level:** CI starts the MCP server over stdio and calls it like Claude does, with a deadline so a hung server fails fast.
- **Least-privilege database access.** The public API connects to Neon as `feedback_reader`, a role that can only `SELECT` from `comments`, with read-only transactions and a 10-second statement timeout. Ingestion and embedding run locally with the owner role. Even a bug in the API can't change or delete data.

## What I learned

- Retrieval shapes the answer: searching "service" mostly returns complaints, because people describe bad service in more detail. "Most comments are negative" describes the retrieved comments, not the dataset.
- With MCP, the tool descriptions are the interface: Claude chooses tools by reading their docstrings.
- Free hosting is a design constraint: memory limits drove the switch to ONNX, and cold starts needed a "waking up" message in the page.
- Evals find more than model problems: the citation check's misses led to a decoding bug in the data, not to Claude.
- My first recall@10 averaged only 0.44, but that was the metric, not the search: for questions with more relevant comments than fit in a top 10, even a perfect result scored low (10 of 28 = 0.36). Dividing by what could fit raised the average to 0.82.

## What's next

- Hybrid search (vectors plus Postgres keyword search) for compound questions, judged by the eval
- A grader for theme quality: does each quote actually support its theme?
- Filters by date or rating before the vector search
- Loading new comments through a background worker

## Built with Claude Code

I built this with Claude Code, reviewed by me and CodeRabbit :)
