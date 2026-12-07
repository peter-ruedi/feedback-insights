import { useRef, useState, type FormEvent } from 'react';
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
  const [slow, setSlow] = useState(false); // request taking long: the free API host is waking up
  const inFlight = useRef<AbortController | null>(null);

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
    setSlow(false);
    setError(null);
    const slowTimer = setTimeout(() => setSlow(true), 4000);
    try {
      setResult(await ask(text, k, controller.signal));
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setError(err instanceof Error ? err.message : 'Something went wrong.');
      setResult(null);
    } finally {
      clearTimeout(slowTimer);
      if (inFlight.current === controller) {
        setLoading(false);
        setSlow(false);
      }
    }
  }

  function onSubmit(e: FormEvent) {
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

      {loading && slow && (
        <p className="hint" role="status">
          Waking up the server. The free host sleeps when nobody has used it for
          a while, so the first question can take up to a minute. Later ones are
          quick.
        </p>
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
