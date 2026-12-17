# Deploying Like Production

> **Source:** `deploy/docker/`, `deploy/compose/`, `deploy/k8s/`, `server/cmd/router/`,
> `server/auth.go`, `server/main.go` ·
> **You'll learn:** small, non-root container images with multi-stage builds; why models are mounted,
> never baked in; Kubernetes probes, resource requests, autoscaling and disruption budgets for a
> slow-starting, memory-hungry service; a load balancer that knows about the KV cache; and the
> minimum hardening before you let strangers in: API keys and rate limits.

So far "deploying" has meant three terminals on a laptop. That's a fine way to build, and a terrible
way to serve anyone else. In production, machines die, deploys roll out while requests are in
flight, traffic doubles at lunchtime, and somebody will find your endpoint and send it a million
requests.

This chapter takes the same three programs, changes almost nothing in them, and wraps them in the
machinery that handles those problems. Most of the work is configuration, and most of the
configuration is decisions. We'll go through the decisions.

## Images: multi-stage, small, non-root

A container image should hold what the program needs to *run*, and nothing it needed to *build*.
The trick is a **multi-stage build**: compile in a big image with the toolchain, then copy only the
binary into a tiny one.

```dockerfile
{{#include ../../../deploy/docker/gateway.Dockerfile}}
```

The Go gateway uses only the standard library, so with `CGO_ENABLED=0` it's a static binary: it
needs no C library at all, and the runtime image is `distroless/static`, which contains CA
certificates, time zone data, a `/etc/passwd` with a `nonroot` user, and nothing else. No shell, no
package manager. An attacker who gets code execution inside it finds very few tools lying around.
The same Dockerfile builds the router with `--build-arg CMD=./cmd/router`.

The engine is Rust and links glibc dynamically, so it gets `distroless/cc` instead (glibc and
libgcc, still no shell):

```dockerfile
{{#include ../../../deploy/docker/engine.Dockerfile}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> `engine/.cargo/config.toml` compiles with `target-cpu=native`. The image is built on a CI runner
> and runs on some server in a data center. What happens?

`native` means "every instruction the *build* machine has". If the CI runner has AVX-512 and the
server doesn't, the engine dies with "illegal instruction" the first time it touches a matmul.
The Dockerfile overrides it with `RUSTFLAGS="-C target-cpu=x86-64-v3"` (AVX2 and FMA, any x86 server
from the last decade). We don't lose the fast kernels: Part II's SIMD code picks AVX-VNNI at
*runtime* with `is_x86_feature_detected!`, and that check doesn't care what we compiled for.

> [!WARNING]
> **Common mistake: baking the model into the image**
>
> `COPY models/ /models/` works, and then every image is 400 MB to 4 GB bigger, every push and pull
> moves it again, every node caches a copy per version, and changing a model means a rebuild. Our
> images contain no model, and the `.dockerignore` files (`engine.Dockerfile.dockerignore` sits next
> to its Dockerfile) start with `**` and re-include only the source, so a model can't even
> accidentally reach the builder. Models are mounted read-only at `/models` at run time: a volume
> in compose, a PersistentVolumeClaim in Kubernetes.

> [!WARNING]
> **Docker was not installed on the machine this chapter was written on.** The Dockerfiles have not
> been built here. CI builds all three images on every push (the "Images and manifests" job). Treat
> image sizes as something to measure yourself with `docker images`, not something this book
> measured.

## The compose stack

`deploy/compose/docker-compose.yml` is the previous chapter's observability stack: engine, gateway,
Prometheus, Grafana and Jaeger, wired so `docker compose up --build` gives you a working gateway on
port 8080, a dashboard on 3000 and traces on 16686. Pick the model with `MODEL_FILE`; it's read from
the repository's `models/` folder.

Two details worth copying into your own compose files. The engine listens on `0.0.0.0` inside its
container but publishes no port: only the gateway can reach it. And OTLP settings are a YAML anchor
(`x-otel: &otel`) shared by every service, so the endpoint is written once.

## Graceful shutdown, for real this time

Kubernetes and Docker stop a container by sending **SIGTERM**, waiting a grace period, then sending
SIGKILL. The gateway used to listen only for Ctrl-C (`os.Interrupt`). Under Kubernetes it would
never have noticed SIGTERM and been killed mid-stream after the grace period. There was a second,
subtler bug:

> [!IMPORTANT]
> **Pause and predict**
>
> `main` called `srv.ListenAndServe()` and the shutdown goroutine called `srv.Shutdown(ctx)`, which
> waits for in-flight requests. The Go docs say: "When Shutdown is called, Serve, ListenAndServe, and
> ListenAndServeTLS immediately return ErrServerClosed." What happened to the in-flight requests?

`ListenAndServe` returned at once, `main` returned, and the process exited without waiting for
`Shutdown` to finish. The fix is two lines: listen for `syscall.SIGTERM` too, and make `main` wait
on a channel the shutdown goroutine closes. The router does the same.

The engine has no shutdown logic at all, so the pod spec buys it time instead: its `preStop` hook
sleeps 40 seconds before the engine gets SIGTERM, while the gateway (5-second `preStop`, then a
30-second drain) finishes the requests it has. `terminationGracePeriodSeconds: 60` covers both.

## Kubernetes: one replica = engine + gateway

> [!NOTE]
> **What could be different**
>
> The textbook layout is a gateway Deployment and an engine Deployment, each behind its own Service.
> We don't do that. The gateway's admission gate (`-slots`, `-max-queue`) is sized for exactly one
> engine, and a Service between them would spread connections across engines at random, so the
> gate's arithmetic and every engine's prefix cache would stop meaning anything. Instead, the engine
> and its gateway are two containers in **one pod**, talking over `127.0.0.1`, and they scale
> together. The spreading happens one level up, in a router that knows about conversations.

`deploy/k8s/inference.yaml` is a StatefulSet (stable names `inference-0`, `inference-1`, ..., handy
for lining up logs, metrics and traces) plus a **headless** Service: no virtual IP, DNS simply
returns the addresses of the ready pods. Here's the engine's health configuration:

```yaml
{{#include ../../../deploy/k8s/inference.yaml:probes}}
```

Three probes, three questions:

- **startupProbe**: "has it finished starting?" Loading a model takes seconds on a laptop and can
  take minutes from network storage. Until this passes, the other probes don't run, so a slow load
  isn't mistaken for a hang. It allows up to 5 minutes.
- **livenessProbe**: "is it stuck? Restart it." The engine's `/healthz` answers 200 only while the
  scheduler thread is alive (previous chapter).
- **readinessProbe** (on the gateway): "send it traffic?" The gateway's `/healthz` dials the engine,
  so "ready" means the *pair* can serve.

> [!CAUTION]
> Don't point a liveness probe at something that depends on another component. If the gateway's
> liveness probe used `/healthz` (which dials the engine), a slow engine would get the healthy
> gateway restarted, dropping every stream it was serving. The gateway's liveness probe uses
> `/metrics`, which only proves the gateway itself responds.

**Resources.** The engine requests 4 CPUs and 3 GiB, with a 4 GiB memory limit and *no CPU limit*.
A CPU limit is enforced by CFS throttling: once a container uses its quota in a 100 ms period, it
is paused until the next period. For a program whose whole job is a steady stream of evenly-spaced
tokens, that shows up as stalls in the middle of generation. Requests still guarantee the cores
for scheduling; the memory limit stays, because a memory leak should kill the pod, not the node.

**Security context.** Every container runs as non-root (uid 65532, distroless's `nonroot`), with a
read-only root filesystem, no privilege escalation, all Linux capabilities dropped and the runtime's
default seccomp profile. None of our programs write to disk, so none of this costs anything.

**Autoscaling** (`hpa.yaml`) scales the StatefulSet between 2 and 6 replicas on CPU. Scale-down is
deliberately slow (10-minute window, one pod per 5 minutes): a new replica has to load the model and
starts with a cold prefix cache, so flapping is expensive. Queue depth
(`engine_waiting_sequences`) would be a better signal than CPU; using it needs a custom-metrics
adapter such as prometheus-adapter, which is more cluster than this book wants to assume.

**Disruption budget** (`pdb.yaml`): node drains and cluster upgrades may take down at most one
inference replica at a time, and always leave one router running.

> [!WARNING]
> **Validated, not deployed.** No Kubernetes cluster was available while writing this. The
> manifests parse as YAML here; CI renders them with `kubectl kustomize` and validates every object
> against the Kubernetes schemas with `kubeconform -strict`. That catches typos and wrong fields,
> not wrong behavior. Before trusting them, deploy to a local cluster (kind, k3d, minikube) and watch
> a rollout with a request streaming.

## The router: send conversations home

Here is the problem the router solves. An agent's second LLM call re-sends everything from the
first call plus a few new messages. The engine's prefix cache (Part III) skips recomputing the
shared beginning, *if the request lands on the engine that served the first call*. With round-robin
load balancing across two replicas, it usually doesn't.

The router (`server/cmd/router`, standard library only) reads the request body, computes a key for
the conversation, and picks a replica from it.

```go
{{#include ../../../server/cmd/router/router.go:key}}
```

The key is the user plus the first two messages (`-prefix-messages`), typically the system prompt
and the opening question. They never change as the conversation grows, and they're exactly the
beginning of every later prompt.

> [!IMPORTANT]
> **Pause and predict**
>
> The simplest mapping is `replicas[hash(key) % len(replicas)]`. The autoscaler adds a third replica
> to two. What fraction of conversations now land on a different replica, with a cold cache?

With modulo, about two thirds: `hash % 2` and `hash % 3` agree only a third of the time. Every
membership change reshuffles nearly everybody. **Consistent hashing** fixes that: when a replica
joins or leaves, only the conversations that belong to it move. We use the simplest consistent
hash there is, **rendezvous hashing**: score every replica by `hash(key, replica)` and take the
highest. Remove a replica, and the keys whose winner it was go to their second-highest; nobody
else's winner changed.

```go
{{#include ../../../server/cmd/router/router.go:pick}}
```

Affinity has a limit. If a conversation's home replica already has `-spill-at` requests in flight
(default 8, the gateway's `-slots`), a warm cache won't save the new request from queueing, so it
goes to the least-loaded replica instead. Requests the router can't parse have no key and go
least-loaded too.

The rest is plumbing: health checks every 5 seconds against each gateway's `/healthz`; a replica
whose proxy connection fails is marked down immediately rather than at the next check; in
Kubernetes, `-discover inference-headless...:8080` re-resolves the headless Service on every check,
so autoscaled replicas join on their own. Metrics: `router_affinity_total` and
`router_spilled_total` per replica, `router_backend_healthy`, `router_backend_inflight`. The
reverse proxy uses `FlushInterval: -1`, so streamed tokens pass through immediately.

The tests (`server/cmd/router/router_test.go`) use fake replicas and check the properties that
matter: a growing conversation stays on one replica, 30 conversations use all three replicas,
taking one replica down moves *only* its conversations, a busy replica spills, and a dead replica
gets a 502 and then is skipped.

### Measured: round-robin vs. the router

Two real replicas (engine + gateway each, SmolLM2-360M Q8_0, both on the author's laptop), six
conversations of four turns each, sent once alternating between the replicas and once through the
router. Each turn re-sends the conversation so far; greedy decoding, 8 output tokens. Both engines
had served earlier requests, so the shared system prompt was already cached on both.

| | Requests | Prompt tokens | Served from prefix cache |
|---|---|---|---|
| Round-robin | 24 | 1,944 | 752 (39%) |
| Router | 24 | 1,944 | 1,248 (64%) |

Same work, 496 fewer tokens to prefill. Round-robin still gets some hits, because turn 3 lands where
turn 1 was, but each turn's previous answer is always on the *other* replica. The gap grows with
longer conversations and more replicas: with N replicas, round-robin sends a turn home only 1/N of
the time.

> [!TIP]
> **Try it**
>
> ```powershell
> # two engines (ports 7071, 7072) and two gateways (8081 -> 7071, 8082 -> 7072), then:
> cd server
> go run ./cmd/router -addr 127.0.0.1:8000 -backends http://127.0.0.1:8081,http://127.0.0.1:8082
> ```
>
> Point the agent at `--url http://127.0.0.1:8000/v1`. The `X-Route-Reason` response header says why
> each request went where it did, and each engine's `/metrics` shows its own
> `engine_cached_prompt_tokens_total` climbing.

## Hardening the front door

The gateway's `-addr` comment has said "keep 127.0.0.1 unless you add auth" since Part III. Now we
add it. Both features live in `server/auth.go` as one middleware, off by default.

**API keys.** Start the gateway with `-api-keys` (or the `IE_API_KEYS` environment variable, which
keeps keys out of `ps` output; in Kubernetes it comes from an optional Secret). Requests then need
`Authorization: Bearer <key>`.

```go
{{#include ../../../server/auth.go:auth}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why not `if token == key`? And why hash both sides before comparing?

`==` on strings stops at the first differing byte, so a wrong guess that shares a longer prefix
with the real key takes measurably longer to reject. With enough requests an attacker can recover a
key byte by byte from timing. `subtle.ConstantTimeCompare` always looks at every byte, but returns
early if the *lengths* differ, which would leak the key's length; comparing SHA-256 digests (always
32 bytes) removes that too. The loop checks every key without breaking early, so timing doesn't
reveal which key matched either. And the key never reaches a log or a metric: the rate limiter and
logs see `key-0`, `key-1`.

**Rate limiting.** `-rate-limit 2 -rate-burst 10` gives each key (or each client IP when there are no
keys) a **token bucket**: up to 10 requests at once, refilled at 2 per second.

```go
{{#include ../../../server/auth.go:bucket}}
```

There's no timer dripping tokens in: each request refills the bucket by "seconds since last time ×
rate", capped at the burst size. A refused request gets **429** with `Retry-After` set to the
seconds until a token will exist, so well-behaved clients know exactly how long to wait.

This 429 is different from the queue-full 429 in the load-testing chapter. That one protects the
*engine* from too much total work; this one protects *other users* from one greedy client. You
want both.

> [!CAUTION]
> Without API keys, the limiter keys on the TCP peer address and deliberately ignores
> `X-Forwarded-For`: any client can set that header, and trusting it would let a client pick a fresh
> bucket per request. Behind a proxy (like our router), every request comes from the proxy's
> address, so IP limiting turns into one shared bucket. Use API keys there.

**Request ids.** Every response carries `X-Request-Id` (the caller's, if it sent a sane one, else a
random one), and the gateway logs one line per request with that id, the trace id, the status and
the time. Measured on a gateway with `-rate-limit 0.5 -rate-burst 3`:

```text
no key: 401
HTTP/1.1 200 OK            X-Request-Id: d0790ac6ad26e814
HTTP/1.1 200 OK            X-Request-Id: e251c24952c94d2b
HTTP/1.1 200 OK            X-Request-Id: e9ff7ea53a4ed2df
HTTP/1.1 429 Too Many Requests   Retry-After: 2   X-Request-Id: 7ecb910b81c3f9c7
```

Three requests used the burst; the fourth was refused, and at 0.5 tokens per second the next token
was 2 seconds away. `/metrics` agreed: `ie_http_responses_total{code="401"} 1`,
`{code="429"} 1`, `ie_auth_failures_total 1`, `ie_rate_limited_total 1`.

## Exercises

1. **Bounded load.** Rendezvous hashing with a spill threshold can still pile many hot
   conversations onto one replica just below the threshold. Read about "consistent hashing with
   bounded loads" and implement it: a replica may take a key only if its load is below
   `(1 + ε) × average`.
2. **Scale on queue depth.** Write the HPA for `engine_waiting_sequences` as a `Pods` metric, and
   the prometheus-adapter rule that exposes it. What target value would you pick, and why not 0?
3. **Per-key quotas in tokens.** Requests aren't equal: one may ask for 2,000 tokens. Change the
   bucket to charge `max_tokens` instead of 1 per request. Where in the gateway do you know
   `max_tokens`, and what should happen to the unused tokens when a generation stops early?
4. **Zero-downtime model upgrade.** Describe the steps to move every replica from the 360M model to
   the 1.7B one: what changes in the ConfigMap, how the StatefulSet rolls, and what the PDB, the
   startup probe and the router each do during the rollout.
5. **Break a probe on purpose.** In a local cluster, set the engine's `startupProbe` to
   `failureThreshold: 1` and load the larger model. Describe what you see in
   `kubectl describe pod`, and why.

<details>
<summary><b>Solution hints</b></summary>

1. Walk replicas in descending rendezvous score and take the first whose in-flight count is below
   `ceil((1+ε) × (total+1) / healthy)`. With ε = 0.25, no replica carries more than 25% above
   average, and keys still mostly stay home. Test it with skewed keys: 80% of requests from one user.
2. `metrics: [{type: Pods, pods: {metric: {name: engine_waiting_sequences}, target: {type: AverageValue, averageValue: "2"}}}]`.
   Zero would mean "scale up whenever anyone waits at all", and a new replica takes a model load to
   help, so a small standing queue is cheaper than constant scaling.
3. The gateway knows `max_tokens` after decoding the body in `handleChat`, which is *after* the
   middleware ran. Either peek at the body in the middleware (as the router does), or move the
   charge into `handleChat`. Refund `max_tokens - completion_tokens` when the request finishes.
4. Copy the new file to the models volume, change `MODEL_FILE`, and apply. The StatefulSet replaces
   pods one at a time (highest ordinal first); the PDB keeps others serving; each new pod is out of
   the router's DNS until its gateway is ready; the startup probe covers the slower load. Prefix
   caches start cold on each replaced pod, and the router's keys stay put.
5. The kubelet kills the engine container before the model finishes loading, it restarts, loads
   again, gets killed again: `CrashLoopBackOff` with "Startup probe failed" events. The probe isn't
   wrong about health; it's wrong about how long starting takes.

</details>

**Next:** you have a system you could put in front of real users, and the instruments to see it
misbehave. To go deeper: Thaler and Ravishankar's paper on rendezvous hashing ("Using Name-Based
Mappings to Increase Hit Rates", 1998), Mirrokni, Thorup and Zadimoghaddam's "Consistent Hashing
with Bounded Loads" (2018), and the W3C Trace Context and OpenTelemetry OTLP specifications.
