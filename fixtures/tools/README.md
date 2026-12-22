# Tool conformance fixtures

Place `bitwig-mcp-core/v0` and `bitwig-drum-mcp-profile/v0` per-tool conformance fixtures here as `<tool>.json` or `<tool>.<case>.json`.

Format and rules: [`daw-mcp-specification/fixtures/README.md`](https://github.com/Vanuan/daw-mcp-specification/blob/main/fixtures/README.md). Optional fixture fields used by the local runner (`scripts/replay_fixtures.py`): `ignore_paths` (dotted JSON paths ignored during comparison), `ignore_text_patterns` (regexes normalized before comparing formatted text), `write` (skip unless `--include-writes`), `cleanup` (list of `{tool, input}` calls run after replay), `expect_error` / `expected_error_contains` (negative fixtures), and `note` for limitations.

Replay from the `drum-mcp` repository root:

```sh
.venv/bin/python scripts/replay_fixtures.py --include-writes
```

`import_clip` resolves `fixtures/data/spike_replace.mid` relative to the repository root.

Captured live baseline state (not tool fixtures) lives in [`../golden/baseline.json`](../golden/baseline.json).

Do not commit secrets, personal paths, or unsanitized user project names. Write fixtures must declare preconditions/postconditions and be safe to replay in a disposable session or via snapshot/undo.
