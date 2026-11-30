// Mirrors the FastAPI response models (AskResponse and friends).

export interface Comment {
  id: number;
  body: string;
  rating: number | null;
  similarity: number; // 1 = same meaning as the question, 0 = unrelated
}

export interface Theme {
  title: string;
  summary: string;
  comments: Comment[];
}

export interface AskResponse {
  question: string;
  comments: Comment[];
  themes: Theme[];
  summarized: boolean;
  note: string | null;
  usage: Record<string, number | string>;
}
