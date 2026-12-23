# vault-recommender

Semantic recommendation engine for Obsidian vaults. Embeddings + wiki-link graph boosting with MCP server for Claude Code integration.

## Quick Start

```bash
uv sync              # install deps
uv run pytest -q     # run tests (~3s)
```

## Key Commands

```bash
uv run vault-recommender --vault /path index                    # build index
uv run vault-recommender --vault /path recommend --topic "..."  # query (or --note path.md)
uv run vault-recommender --vault /path serve                    # HTTP server on :7532
```

## Dos

- Use `uv` for all package management
- Follow TDD — write tests first
- Keep scoring logic in `recommender.py`

## Don'ts

- Don't mock the embedding model — prefer hand-crafted vectors or the
  `HashEncoder` stub in `tests/conftest.py` (injected via the `encoder=` kwarg
  on `build_index` / `VaultRecommender`).
- Don't add JavaScript dependencies — this is pure Python
- Don't change the MCP tool signatures without updating README

## Coverage Rule (REQUIRED)

**100% test coverage is required.** `pyproject.toml` configures pytest to fail
under 100% via `--cov-fail-under=100`. Before committing or marking any task
complete, run `uv run pytest` and confirm coverage is 100%.

When a line is genuinely untestable (e.g., the `if __name__ == "__main__":`
guard, or a branch that requires a live network/transport), mark it with
`# pragma: no cover` and explain why in the commit message. Do not weaken
`--cov-fail-under` to bypass the rule.

## Agent skills

### Docs

Code is the source of truth; docs hold only what it can't say, in the core docs. Put a new fact in
a name, type, test, or comment before a core doc, and never in a new file. See `docs/agents/docs.md`.
