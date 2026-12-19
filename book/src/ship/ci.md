# CI and Publishing

> **Source:** `.github/workflows/ci.yml`, `.github/workflows/pages.yml`, `book/check_links.py` ·
> **You'll learn:** what continuous integration is for, how a GitHub Actions workflow is put
> together (jobs, steps, matrices, caching), why `target-cpu=native` and caching don't mix, why the
> model tests skip in CI, and how to publish this book on GitHub Pages.

The last chapter catalogued the tests. They're only worth something if they *run*, and people
forget. You will forget. You'll fix a typo in the Go gateway at midnight, not think about the Rust
engine at all, and push. **Continuous integration** (CI) is a machine that never forgets: on every
push it checks out a fresh copy of the repo, builds everything from scratch, and runs every test.

"From scratch" is the important part. Your laptop has a `models/` folder, a warm build cache, the
right Go version and pip packages you installed six chapters ago and forgot about. A CI runner has
none of that. CI is the cheapest way to find out whether the repo works for *someone else*.

## The shape of a workflow

GitHub Actions reads YAML files from `.github/workflows/`. Here's ours, in full:

```yaml
{{#include ../../../.github/workflows/ci.yml}}
```

Read it from the outside in:

- **`on:`** says *when*: every push, every pull request, and a "Run workflow" button
  (`workflow_dispatch`).
- **`jobs:`** are independent machines. `rust`, `go`, `python` and `book` start at the same time on
  separate runners, so the whole run takes as long as the slowest job, not the sum.
- **`steps:`** run in order inside one job. `uses:` runs a published action (check out the code,
  install a toolchain); `run:` runs a shell command. A failing step stops its job.
- **`strategy.matrix`** multiplies a job. The Rust job runs twice, on `ubuntu-latest` and
  `windows-latest`; the Python job runs on 3.11 and 3.13. `fail-fast: false` means one failing cell
  doesn't cancel the others: you want to know if it's broken on Windows *only*.
- **`concurrency`** cancels an in-progress run when you push again to the same branch. Without it,
  five quick pushes queue five full runs, and four of them test code that no longer exists.
- **`permissions: contents: read`** gives the job's token the least power it needs. CI only reads
  the repo.

> [!IMPORTANT]
> **Pause and predict**
>
> Why run the Rust job on Windows *and* Linux, but Go and Python on Linux only?

Because that's where the platform-specific code is. The engine memory-maps files (`memmap2` does
different system calls on each OS), detects CPU features, and is developed on Windows, so both
matter. The gateway and the agent are standard-library Go and Python and the tests exercise them
over loopback TCP and HTTP, which behave the same on both. Adding a cell costs runner minutes and
waiting time; add one when you have a reason. (Python gets two *versions* instead, because the
README promises "Python ≥ 3.11", and a promise nobody tests is a guess.)

## What each job runs

These are the same commands as the README's Tests section, on purpose: if CI ran something
different from what you run locally, a green CI would tell you nothing about your machine.

| Job | Commands | Notes |
|---|---|---|
| Rust | `cargo build --release`, `cargo test --release`, `cargo test --release --features vulkan`, `cargo fmt --check` (non-blocking) | Ubuntu + Windows |
| Go | `go vet ./...`, `go test -race ./...`, `node --test` for the chat page's renderer | `-race` needs cgo and a C compiler; Ubuntu runners have gcc |
| Python | `python -m unittest discover -s agent/tests -t . -v` | 3.11 and 3.13 |
| Book | `python book/check_links.py`, `mdbook build book` | mdbook 0.5.4 + mdbook-mermaid 0.17.1 |

A few of those deserve a closer look.

### `target-cpu=native` on a runner

`engine/.cargo/config.toml` compiles for "the CPU I'm running on". On your laptop that means AVX2,
FMA and AVX-VNNI everywhere. On a CI runner it means whatever CPU that runner has, which is fine:
the **same** machine compiles the tests and then runs them, so every instruction the compiler chose
exists.

> [!WARNING]
> **Common mistake: caching native code across machines**
>
> GitHub's runner fleet is not one CPU model. Suppose run #1 lands on a runner with AVX-512, compiles
> the dependencies with `target-cpu=native`, and caches `target/`. Run #2 lands on a runner without
> AVX-512, restores that cache, and the test binary dies with "illegal instruction", in code you
> didn't change. That's why our cache step says `cache-targets: "false"`: it caches the downloaded
> crates (`~/.cargo/registry`), never compiled code. The engine has only a handful of dependencies, so rebuilding
> them every run is cheap. A project with hundreds would instead drop `native` in CI (set
> `RUSTFLAGS="-C target-cpu=x86-64-v3"`) or put the CPU model into the cache key.

Note that the SIMD kernels don't depend on `native` to *exist*: they're compiled with
`#[target_feature]` and picked at runtime (see [SIMD and Integer Dot Products](../perf/simd.md)).
`native` only decides what the *rest* of the code may use.

### The Vulkan feature without a GPU

CI runners have no GPU. We still build with `--features vulkan`, because the most common way to
break a feature-gated module is to never compile it. Building it also compiles the GLSL shaders to
SPIR-V (`naga` in `build.rs`), so a shader syntax error fails CI. And `cargo test --features vulkan`
runs the GPU module's CPU-side tests: the repacking and shader-indexing checks, the grid math, the
queue-family and memory-type pickers. The one test that needs a real device, `vector_add_on_gpu`, is
`#[ignore]`d. `ash` loads the Vulkan library at *runtime*, so nothing needs a Vulkan SDK to link.

### Why the model tests skip

There is no `models/` directory on a runner. It's in `.gitignore`, and nothing downloads it. So the
three real-model tests (`prefill_matches_token_by_token`, `mixed_batch_matches_separate_runs`,
`concurrent_greedy_matches_sequential`) print `skipping: ... not found` and return, and the
differential scripts in `engine/tests/` aren't run at all.

> [!IMPORTANT]
> **Pause and predict**
>
> The 360M model is 386 MB. Why not just download it in CI?

You could, and caching it (`actions/cache`, keyed on the file name) would make it a one-time
download. But every runner would then run three tests that each load the model and do real forward
passes, on a shared runner, on every push. And the download depends on Hugging Face being up:
a CI that goes red because a third-party server hiccupped trains you to ignore red. The usual
compromise is a separate, scheduled workflow (`on: schedule`, nightly) for the slow, model-dependent
tests, so a failure there is news but never blocks a push. That's an exercise below.

> [!CAUTION]
> Because skipped Rust tests count as passed, a green CI says nothing about batching equivalence.
> Before you merge a change to `model.rs`, `batch.rs`, `scheduler.rs` or the kernels, run
> `cargo test --release -- --nocapture` locally with the model present and look for the
> `max |logit diff|` lines instead of `skipping`.

### `cargo fmt --check` is not a gate

Most Rust projects fail CI on unformatted code. This one can't: the source is laid out by hand so
that the excerpts the book includes read well at book width (long one-line closures, aligned
comments), and `rustfmt` would reflow them; today `cargo fmt --check` reports 37 diffs. So the step
runs with `continue-on-error: true`: you can see the diff in the log, and it never blocks. If you
start a project from scratch, enable `rustfmt` from day one and avoid the question entirely.

## Checking the book

`mdbook build` is forgiving in exactly the wrong way. A missing included *file* logs an `ERROR`
line, yet the build still exits with status 0, so CI stays green. A missing *anchor* is worse: no
message at all, just an empty code block. And links between pages aren't checked. Rename an anchor
in `ops.rs` and the build succeeds; the reader gets a chapter with a hole in it. So the book job first runs a
small checker:

```python
{{#include ../../check_links.py:check_page}}
```

It strips code blocks, then checks every relative link resolves to a file and every
`\{{#include path:anchor}}` names a file containing both `ANCHOR: anchor` and `ANCHOR_END: anchor`.
It uses only the standard library, so CI needs no `pip install`.

> [!TIP]
> **Try it**
>
> ```powershell
> python book/check_links.py
> ```
>
> Then rename `// ANCHOR: dot_row` in `engine/src/ops.rs` to `dot_row2` and run it again. (Undo with
> `git checkout -- engine/src/ops.rs`.)

The mdBook tools are installed with `cargo binstall`, which downloads the projects' prebuilt release
binaries instead of compiling them, seconds instead of minutes. They're **pinned** to the versions
the book was written with: a new mdBook release is allowed to change the output, and you want that
to happen when you choose, not on a random Tuesday.

## Publishing the book on GitHub Pages

The second workflow builds the book and publishes it as a website on every push to `main`:

```yaml
{{#include ../../../.github/workflows/pages.yml}}
```

Two jobs: `build` makes the HTML and uploads it as a **Pages artifact** (a tarball GitHub keeps for
the deployment); `deploy` publishes that artifact. The deploy job needs `pages: write` and
`id-token: write`: the second lets the job prove to GitHub Pages, with a short-lived OIDC token, that
this deployment really comes from this repository's workflow. No long-lived secret is stored
anywhere. `environment: github-pages` makes each deployment show up in the repo's sidebar with its
URL. Its `concurrency` group never cancels a deployment halfway, unlike CI's.

### From local repo to published book

This repo has no remote yet. When you're ready:

1. On GitHub, create an **empty** repository (no README, no license, so the histories don't clash),
   for example `inference-engine`.
2. Push:
   ```powershell
   git remote add origin https://github.com/<you>/inference-engine.git
   git push -u origin main
   ```
3. In the repo: **Settings → Pages → Build and deployment → Source: GitHub Actions**. (The default,
   "Deploy from a branch", would ignore our workflow.)
4. Watch the **Actions** tab. `CI` runs on the push; `Pages` runs too, but if you pushed before
   step 3 it fails, because Pages isn't enabled yet. Re-run it from the Actions tab (`workflow_dispatch` gives you the
   button).
5. The book appears at `https://<you>.github.io/inference-engine/`.
6. Optional: **Settings → Branches → Add rule** for `main`, require the CI jobs to pass before
   merging. Now red CI blocks a merge instead of just looking sad.

`book/book.toml` already points `git-repository-url` and `edit-url-template` at
`github.com/hackingsage/inference-engine`, so every page gets a GitHub icon and an "edit this page"
link. If your repository lives somewhere else, change those two lines.

> [!NOTE]
> **What could be different**
>
> - **Branch deploys** (`peaceiris/actions-gh-pages` pushing HTML to a `gh-pages` branch): the older
>   style. It works, but it commits generated HTML into your repository's history forever.
> - **Other hosts**: Netlify, Cloudflare Pages and Read the Docs all build static sites from a repo.
>   Pages is the zero-account option when the code is already on GitHub.
> - **One workflow instead of two**: `pages.yml` could be a job in `ci.yml` with
>   `if: github.ref == 'refs/heads/main'`. Separate files keep the permissions apart: CI never holds a
>   token that can publish.
> - **Self-hosted runner with a GPU**: the only way to run the `#[ignore]`d Vulkan test in CI. Never
>   attach one to a public repository: anyone's pull request could run code on your machine.

## Exercises

1. Push the repo to a GitHub account (a private repository is fine; Pages on private repos needs a
   paid plan, so make it public when you want the book online) and get both workflows green.
2. Break something on purpose on a branch: change one assertion in `server/server_test.go`, push,
   and read the failure in the Actions log. Then open a pull request and see the check on it.
3. Write `.github/workflows/models.yml`: nightly (`on: schedule`), download the 360M model with
   `curl`, cache it with `actions/cache`, and run `cargo test --release -- --nocapture`. Make the job
   fail if the output contains `skipping`.
4. Add Go and Python to the Windows matrix. Is anything different? (Look at path handling in the
   agent's sandbox tests.)

<details>
<summary><b>Solution hints</b></summary>

1. If `Pages` fails at `configure-pages` or `deploy-pages` with a "not found" error, Pages isn't
   enabled with the "GitHub Actions" source yet (step 3 above).
2. The log for a failed step is expanded automatically. `go test` prints the file and line of the
   failed `t.Fatalf`, so the fix starts from that line.
3. Cache key: `models-smollm2-360m-q8_0` (the file never changes, so the key doesn't need a hash).
   Use `actions/cache@v4` with `path: models`, and only download when
   `steps.<id>.outputs.cache-hit != 'true'`. For the check:
   `cargo test --release -- --nocapture 2>&1 | tee out.txt; ! grep -q skipping out.txt`.
4. `test_workspace_cannot_escape` tries both `C:/Windows/win.ini` and `/etc/passwd`, so it was
   already written with both platforms in mind. Running it on Windows is how you'd find out whether
   that intent survived.

</details>

**Next:** [Where to Go Next](next.md).
