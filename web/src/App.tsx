import { useEffect, useRef, useState, type SubmitEvent } from 'react';
import { ask } from './api';
import { CommentCard } from './components/CommentCard';
import { ThemeCard } from './components/ThemeCard';
import type { AskResponse } from './types';

const EXAMPLES = [
  'What do people say about prices?',
  'Is the staff friendly?',
  'Complaints about waiting times',
  'What do people love about the food?',
];

export default function App() {
  const [question, setQuestion] = useState('');
  const [k, setK] = useState(10);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [waited, setWaited] = useState(0); // seconds the current request has taken
  const [requestId, setRequestId] = useState(0); // restarts the counter for each new question
  const inFlight = useRef<AbortController | null>(null);

  // While a request is running, count the seconds. Date.now() stays inside the
  // effect (not render), as the React Compiler lint rules require.
  useEffect(() => {
    if (!loading) return;
    const start = Date.now();
    const tick = setInterval(
      () => setWaited(Math.round((Date.now() - start) / 1000)),
      1000,
    );
    return () => clearInterval(tick);
  }, [loading, requestId]);

  // After 4 s the free API host is probably waking up: show the banner.
  const slow = loading && waited >= 4;

  async function run(q: string) {
    const text = q.trim();
    if (text.length < 3) {
      setError('Type a question of at least 3 characters.');
      return;
    }
    inFlight.current?.abort(); // a newer question replaces an older one
    const controller = new AbortController();
    inFlight.current = controller;

    setLoading(true);
    setWaited(0);
    setRequestId((n) => n + 1);
    setError(null);
    try {
      setResult(await ask(text, k, controller.signal));
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setError(err instanceof Error ? err.message : 'Something went wrong.');
      setResult(null);
    } finally {
      if (inFlight.current === controller) setLoading(false);
    }
  }

  function onSubmit(e: SubmitEvent) {
    e.preventDefault();
    run(question);
  }

  function pickExample(q: string) {
    setQuestion(q);
    run(q);
  }

  return (
    <div className="page">
      <header className="masthead">
        <h1>Feedback Insights</h1>
        <p>
          Ask a question about 3,000 public Yelp reviews. Results are found by
          meaning, not keywords.
        </p>
      </header>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <input
          id="question"
          value={question}
          onChange={(e) => {
            setQuestion(e.target.value);
            if (error) setError(null);
          }}
          placeholder="What do people say about…"
          autoComplete="off"
          maxLength={500}
        />
        <label className="k">
          Show
          <select value={k} onChange={(e) => setK(Number(e.target.value))}>
            {[5, 10, 20].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" disabled={loading}>
          {loading ? 'Searching…' : 'Ask'}
        </button>
      </form>

      <div className="examples" aria-label="Example questions">
        {EXAMPLES.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => pickExample(q)}
            disabled={loading}
          >
            {q}
          </button>
        ))}
      </div>

      {slow && (
        <div className="waking" role="status">
          <span className="spinner" aria-hidden="true" />
          <div>
            <strong>
              Waking up the server… <span aria-hidden="true">{waited}s</span>
            </strong>
            <p>
              The free host sleeps when nobody has used it for a while, so the
              first question can take up to a minute. Later ones are quick.
            </p>
          </div>
        </div>
      )}

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {result && !error && (
        <main className="results" aria-busy={loading}>
          {result.themes.length > 0 && (
            <section>
              <h2>Themes</h2>
              <div className="themes">
                {result.themes.map((t) => (
                  <ThemeCard key={t.title} theme={t} />
                ))}
              </div>
            </section>
          )}

          <section>
            <h2>
              Most relevant comments
              <span className="count">
                {result.comments.length} found in {result.usage.total_ms} ms
              </span>
            </h2>
            {!result.summarized && result.comments.length > 0 && (
              <p className="hint">
                Theme summaries are written by Claude through this project's MCP
                server. This page shows the comments it would read.
              </p>
            )}
            {result.note && <p className="hint">{result.note}</p>}
            {result.comments.length === 0 ? (
              <p className="hint">
                No comments found. Try rephrasing the question.
              </p>
            ) : (
              <div className="comments">
                {result.comments.map((c, i) => (
                  <CommentCard key={c.id} comment={c} rank={i + 1} />
                ))}
              </div>
            )}
          </section>
        </main>
      )}

      <footer>
        <a href="https://github.com/peter-ruedi/feedback-insights">
          Source on GitHub
        </a>
        <span>Python · FastAPI · PostgreSQL + pgvector · MCP · React</span>
      </footer>
    </div>
  );
}
