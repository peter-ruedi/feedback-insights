# Project notes for Claude

## Coding rules

- **Imports inside a function go at the start of its body**, after the docstring
  (and after any `sys.path` change they depend on), so the function's
  dependencies are visible before its logic. Prefer module-level imports when
  there is no reason to defer.
  - Exception: an import that belongs to one branch stays in that branch, e.g.
    platform-specific modules, optional dependencies only needed when a feature
    is enabled, heavy imports skipped once loaded, or imports with side effects
    that should only happen on that path.
  - Ruff can't enforce this (`PLC0415` flags all function-level imports), so
    check it by hand when writing or reviewing code.
- **Tests run without the embedding model, an API key or network access.**
  Code that calls the model, Claude or the database takes those as injectable
  dependencies (or goes through small functions tests can replace), and tests
  use fakes. Heavy or optional packages are imported only where they're used,
  so CI can skip installing them. A real database is fine where the test is
  about the SQL itself.
- **SQL lives in module-level constants with placeholders** (`%s`,
  `%(name)s`). Never build SQL with f-strings, `.format()` or concatenation.
- **Database functions come in two layers.** Query functions take an open
  connection and never commit; the caller owns the transaction. Job-level
  functions open their own connection, do the whole job and commit.
- **Environment variables are read in one config module only.** Everything
  else imports the setting from there, so defaults and names live in one place.
  Tests may read test-only variables (like a test database URL) directly.
- **Comments explain why, not what**: the reason for a non-obvious decision,
  a trap the code avoids, or a constraint from outside. Don't restate the code.
- **Test names are sentences describing the behavior** being checked, e.g.
  `test_k_limits_the_comments`, not `test_search_2`.
