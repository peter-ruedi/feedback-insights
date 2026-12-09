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

## Tech stack

| Layer | Tools |
| --- | --- |
| Backend | Python, FastAPI, psycopg 3 |
| Search | PostgreSQL + pgvector (HNSW, cosine distance) |
| Embeddings | fastembed (ONNX) running the `all-MiniLM-L6-v2` model (384 dims) |
| AI integration | MCP Python SDK v2 (tools + a prompt) |
| Frontend | React, TypeScript, Vite |
| Quality | pytest, GitHub Actions (incl. a real pgvector database and an MCP protocol test over stdio) |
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

## What I learned

- Retrieval shapes the answer: searching "service" mostly returns complaints, because people describe bad service in more detail. "Most comments are negative" describes the retrieved comments, not the dataset.
- With MCP, the tool descriptions are the interface: Claude chooses tools by reading their docstrings.
- Free hosting is a design constraint: memory limits drove the switch to ONNX, and cold starts needed a "waking up" message in the page.

## What's next

- An evaluation set: 10 questions with expected answers and a script that scores them
- Filters by date or rating before the vector search
- Loading new comments through a background worker

## Built with Claude Code

I built this with Claude Code, reviewing each change as I would a teammate's pull request.
