import type { Comment } from '../types';

const LONG = 280; // characters shown before "Show more"

function Stars({ rating }: { rating: number | null }) {
  if (rating === null) return null;
  return (
    <span className="stars" role="img" aria-label={`${rating} out of 5 stars`}>
      {'★'.repeat(rating)}
      <span className="stars-off">{'★'.repeat(5 - rating)}</span>
    </span>
  );
}

// Cut at the last space before the limit, so the preview doesn't end mid-word.
function preview(text: string): string {
  const cut = text.slice(0, LONG);
  const space = cut.lastIndexOf(' ');
  return (space > LONG * 0.6 ? cut.slice(0, space) : cut).trimEnd();
}

export function CommentCard({
  comment,
  rank,
}: {
  comment: Comment;
  rank?: number;
}) {
  const pct = Math.max(0, Math.round(comment.similarity * 100));
  const long = comment.body.length > LONG;

  return (
    <article className="comment">
      <header className="comment-meta">
        {rank !== undefined && <span className="rank">#{rank}</span>}
        <Stars rating={comment.rating} />
        <span
          className="match"
          title="How close in meaning this comment is to your question"
        >
          <span className="match-bar">
            <span style={{ width: `${pct}%` }} />
          </span>
          {pct}% match
        </span>
        <span className="comment-id">id {comment.id}</span>
      </header>

      {long ? (
        <details className="long">
          <summary>
            <span className="comment-body preview">
              {preview(comment.body)}…
            </span>
            <span className="more" />
          </summary>
          <p className="comment-body">{comment.body}</p>
        </details>
      ) : (
        <p className="comment-body">{comment.body}</p>
      )}
    </article>
  );
}
