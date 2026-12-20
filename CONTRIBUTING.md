# Contributing

This project exists to teach how LLM inference works, so contributing here is meant to be a way to learn it.
You don't need to be an expert. You do need to be curious about why things work.

## Pick something

- **New here?** Look for [good first issues](https://github.com/hackingsage/inference-engine/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
- **Want a challenge?** Look for [deep dives](https://github.com/hackingsage/inference-engine/issues?q=is%3Aissue+is%3Aopen+label%3A%22deep+dive%22).
- **Reading the book?** Telling us where you got stuck is a real contribution. Open a "Stuck in the book" issue.

Every issue names the [book](https://hackingsage.github.io/inference-engine/) chapter that teaches the
background, where to start in the code, and how to tell you're done. Comment on the issue before you start, so
two people don't do the same work. For an idea that has no issue yet, open one first.

## Set up

You need Rust (stable), Go 1.22 or newer (it downloads the exact version the project uses) and Python 3.11 or
newer, but only for the part you're changing.
[Setting Up Your Machine](https://hackingsage.github.io/inference-engine/start/setup.html) has the details, and
the README's quick start downloads a small model (386 MB).

## Check your change

Run the checks for the part you touched. Each line starts from the repository's root:

```powershell
cd engine; cargo test --release                       # Rust engine
cd server; go vet ./...; go test ./...                # Go gateway
node --test server/webtest/markdown.test.mjs          # chat page
python -m unittest discover -s agent/tests -t .       # Python agent
python book/check_links.py; mdbook build book         # book
```

When you open a pull request, GitHub runs these checks for you on Linux, and the Rust ones on Windows too. It takes
about two and a half minutes. On your first pull request they wait until the maintainer approves the run.

GitHub's machines have no models and no GPU. Engine tests that need a model print `skipping` there and still pass,
so a green check doesn't cover them. If you change the engine, run the tests yourself with the 360M model
downloaded, and say in the pull request that you did. The same goes for GPU code.

## What makes a good pull request

- **One thing at a time.** Small pull requests are easier to review and to learn from.
- **A test that fails without your change**, if you changed how something behaves.
- **Numbers, if you claim it's faster.** Measure before and after, alternating, at least three times each, and
  say which machine and model. [Measure First](https://hackingsage.github.io/inference-engine/perf/measure.html)
  explains why. "I tried it and it was slower" is a welcome result: the book has a
  [chapter about one](https://hackingsage.github.io/inference-engine/advanced/speculative.html).
- **The book stays true.** Chapters include code straight from the source files, between `ANCHOR` comments. If
  you change code a chapter explains, update the chapter too.
- **No new dependency without a reason.** Writing things by hand is the point here.

AI assistants are fine, and this project was built with one. But you should understand your change well enough to
explain every line of it in review. That's where the learning is. [AGENTS.md](AGENTS.md) tells them how this
repository works. Most tools read it by themselves; if yours doesn't, point it there.

Contributions are released under the project's [MIT license](LICENSE).
