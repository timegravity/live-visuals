# Contributing

Thanks for your interest in live-visuals!

## Running locally

Follow the Quickstart in the README. The whole app is four Python files —
`web_app.py` (server + pipeline threads), `prompt_builder.py` (router LLM),
`renderers.py` (chart/diagram/text/image/video renderers), `ltx_loader.py`
(video model loading) — plus one HTML page in `static/`.

## Pull requests

- Open an issue first for anything larger than a bugfix, so we can agree
  on the approach.
- Keep PRs focused: one change per PR.
- Test with a live mic session before submitting — this is a realtime app,
  and latency regressions matter as much as correctness.
- Describe what you spoke and what rendered in the PR description; a
  screenshot of the result helps review enormously.
