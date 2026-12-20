# Notes for AI coding agents

An LLM inference stack built to teach how one works: a Rust engine (`engine/`), a Go gateway and chat page
(`server/`), a Python agent (`agent/`), and a book that explains the code (`book/`).
People: start with [CONTRIBUTING.md](CONTRIBUTING.md).

## The person you're helping probably came to learn

- If they didn't say whether they want the change done or want to learn to do it, ask once, at the start.
- If they want to learn: name the book chapter for the topic, give a hint before a solution, and leave them the
  central part to write.
- Either way, explain why the change works. They must be able to explain every line in review.
- Issues list "Done when" points. Check each one, and say which you couldn't check.

## Checks

Run the ones for the part you changed. Each line starts from the repository's root.

```
cd engine && cargo test --release
cd engine && cargo test --release --features vulkan -- --include-ignored   # GPU code; needs a Vulkan GPU
cd server && go vet ./... && go test ./...
node --test server/webtest/markdown.test.mjs
python -m unittest discover -s agent/tests -t .
python book/check_links.py && mdbook build book
```

## Easy to get wrong

- **A passing engine test may have skipped.** Tests that need a model print `skipping` and pass without one. CI has
  no models and no GPU. Add `-- --nocapture` and look for `skipping` before you say something is tested.
- **Don't run `cargo fmt`.** The layout is hand-made and the book shows it. CI reports formatting but never fails.
- **The book includes code from the source files** between `ANCHOR: name` and `ANCHOR_END: name` comments. Keep
  them. If you change code inside one, read the chapter that includes it and correct the text around it.
- **Kernels come in versions** (scalar, AVX2, AVX-VNNI, GPU) that must agree. A change to one needs the test that
  compares it with the others.
- **The chat page is compiled into the gateway.** Restart `go run .` to see a change in `server/web/`.
- **Model output is untrusted.** `server/web/markdown.js` escapes everything before adding tags. Keep that order.
- **`shortcut:` comments** mark known limits that were chosen on purpose. They aren't bugs.

## Claims need measurements

- Never write a number in code, the README or the book that you didn't measure. Say which machine and model.
- For speed, alternate old and new, at least three runs each, with nothing else running. Laptops slow down when hot.
- "It was slower" is a good result. Report it.

## Keep it small

One change per pull request, no new dependency without a reason, no unrelated cleanup. Ask before downloading
models: they are 0.1 to 2 GB each, and `models/` is never committed.
