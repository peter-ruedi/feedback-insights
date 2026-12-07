import type { Theme } from '../types';
import { CommentCard } from './CommentCard';

export function ThemeCard({ theme }: { theme: Theme }) {
  const n = theme.comments.length;
  return (
    <section className="theme">
      <h3>{theme.title}</h3>
      <p>{theme.summary}</p>
      <details>
        <summary>
          {n} supporting comment{n === 1 ? '' : 's'}
        </summary>
        <div className="theme-comments">
          {theme.comments.map((c) => (
            <CommentCard key={c.id} comment={c} />
          ))}
        </div>
      </details>
    </section>
  );
}
