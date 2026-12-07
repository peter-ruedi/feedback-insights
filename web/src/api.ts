import type { AskResponse } from './types';

// Dev: "/api" goes through the Vite proxy to localhost:8001.
// Production: set VITE_API_URL (e.g. https://feedback-insights-api.onrender.com).
const API_URL = (import.meta.env.VITE_API_URL ?? '/api').replace(/\/$/, '');

export async function ask(
  question: string,
  k: number,
  signal?: AbortSignal,
): Promise<AskResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, k }),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new Error(
      "Can't reach the API. Check your connection and try again; locally, make sure `make api` is running.",
      { cause: err },
    );
  }

  if (!res.ok) {
    // FastAPI sends {"detail": "..."} or, for validation errors, {"detail": [...]}
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    const message =
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail) && detail[0]?.msg
          ? detail[0].msg
          : `Request failed (${res.status})`;
    throw new Error(message);
  }
  return res.json();
}
