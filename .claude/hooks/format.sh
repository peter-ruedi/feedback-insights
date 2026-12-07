#!/usr/bin/env bash
# PostToolUse hook: format the file Claude just wrote or edited.
# Python -> ruff format; web/ frontend files -> prettier.
root="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
f=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))')
[ -f "$f" ] || exit 0

case "$f" in
  *.py)
    "$root/.venv/bin/ruff" format --quiet "$f"
    ;;
  "$root"/web/dist/* | "$root"/web/node_modules/*)
    ;;
  "$root"/web/*)
    case "$f" in
      *.ts | *.tsx | *.js | *.jsx | *.css | *.json | *.html | *.md)
        cd "$root/web" && ./node_modules/.bin/prettier --write --log-level warn "$f"
        ;;
    esac
    ;;
esac
exit 0
