# colibri — Repository Audit & Production Feasibility Report

**Repo:** `el-matadorian/colibri` (mirror of `JustVugg/colibri`) · **Branch:** `main` · **Version audited:** v2.4.0 (`3f367b9`)
**Audit date:** 2026-12-12 · **Auditor scope:** full tree (13 engines, gateway, CLI, tests, CI, docs), external free-tier verification, and a concrete plan to run it as (a) the backend on an Oracle 2-OCPU / 12-GB server and (b) a production-grade AI service for educational software.
**Auditor's note up front:** this is an unusually well-engineered, well-tested, well-documented project. The realistic question is not "is colibri production grade?" — it demonstrably is for its intended use — but "which models fit *your* hardware, and how do you wrap it into a *service* that educational software can call?" This report answers both, with measured numbers from the project's own benchmark tables and verified free-tier facts, plus original architecture ideas.

---

## Table of Contents

1. [What colibri is — the one-paragraph summary](#1-what-colibri-is--the-one-paragraph-summary)
2. [Repository audit](#2-repository-audit)
   - 2.1 [Scale, structure, and health](#21-scale-structure-and-health)
   - 2.2 [Architecture: "a JIT for weights"](#22-architecture-a-jit-for-weights)
   - 2.3 [The API surface (what your agent can call)](#23-the-api-surface-what-your-agent-can-call)
   - 2.4 [The scheduler and multi-tenancy primitives](#24-the-scheduler-and-multi-tenancy-primitives)
   - 2.5 [Code quality and testing](#25-code-quality-and-testing)
   - 2.6 [Security posture](#26-security-posture)
   - 2.7 [License and obligations](#27-license-and-obligations)
   - 2.8 [Audit findings summary (strengths / risks)](#28-audit-findings-summary-strengths--risks)
3. [Feasibility on your Oracle 2-OCPU / 12-GB server](#3-feasibility-on-your-oracle-2-ocpu--12-gb-server)
   - 3.1 [What that machine actually is](#31-what-that-machine-actually-is)
   - 3.2 [Model selection for 12 GB RAM, 2 OCPU](#32-model-selection-for-12-gb-ram-2-ocpu)
   - 3.3 [Realistic performance expectations](#33-realistic-performance-expectations)
   - 3.4 [The disk space problem](#34-the-disk-space-problem)
   - 3.5 [Recommended server configuration](#35-recommended-server-configuration)
4. [Running it as the backend of your own AI agent](#4-running-it-as-the-backend-of-your-own-ai-agent)
   - 4.1 [The one-evening setup](#41-the-one-evening-setup)
   - 4.2 [How your agent code talks to it](#42-how-your-agent-code-talks-to-it)
   - 4.3 [Agent patterns that colibri enables natively](#43-agent-patterns-that-colibri-enables-natively)
5. [The serverless composite — production grade, free](#5-the-serverless-composite--production-grade-free)
   - 5.1 [Why a hybrid, not pure-serverless](#51-why-a-hybrid-not-pure-serverless)
   - 5.2 [Verified free-tier inventory](#52-verified-free-tier-inventory)
   - 5.3 [The reference architecture: "Classroom Brain"](#53-the-reference-architecture-classroom-brain)
   - 5.4 [Traffic math: what free tiers actually cover](#54-traffic-math-what-free-tiers-actually-cover)
   - 5.5 [Routing policy design](#55-routing-policy-design)
6. [Original ideas — beyond the obvious deployment](#6-original-ideas--beyond-the-obvious-deployment)
7. [Risks and honest limitations](#7-risks-and-honest-limitations)
8. [Verdict and recommended path](#8-verdict-and-recommended-path)
9. [Appendix A — Command cheat-sheet for your server](#appendix-a--command-cheat-sheet-for-your-server)
10. [Appendix B — Sources](#appendix-b--sources)

---

## 1. What colibri is — the one-paragraph summary

colibri ("colibrì", the hummingbird) is a **local LLM inference engine written in pure C** — one `.c` file per model family, no BLAS, no Python at runtime — whose purpose is to run **very large mixture-of-experts (MoE) models on the hardware you already own**. Its key insight: a MoE model with hundreds of billions of parameters only *uses* a few percent of its weights per token, so the dense parts (attention, shared experts, embeddings) can live in RAM while the routed experts stream from disk on demand, through a cache that learns which experts your workload actually touches ("a JIT for weights"). It runs GLM-5.2 (744B), Kimi K3 (2.8T), DeepSeek V4 Flash, Qwen3.6/3.8, Inkling, MiMo, OLMoE, Mistral-Large-4, plus an image model (Qwen-Image-2.1) and three "decision" models (Laya, GLiNER2.5-Decide, Clef). It exposes **OpenAI-compatible**, **Anthropic-compatible** (Claude Code works against it unmodified), **System One decision**, and **image-generation** HTTP APIs, plus an MCP server for AI assistants — with streaming, tool calling, KV-slot multi-conversation batching, and Prometheus metrics. CPU-only is a first-class backend; CUDA/Vulkan/Metal are optional accelerators.

---

## 2. Repository audit

### 2.1 Scale, structure, and health

| Metric | Value |
|---|---|
| Commits on `main` | **6,924** (single branch; `dev` merges in via PRs — e.g. #3286, #3283, #3282) |
| Repo size (source) | 65 MB (the rest of your disk is for *models*, which are 1–1,560 GB) |
| C source | ~444 `.c` files, 211 `.h`, 48 `.cu` in `c/` |
| Python (setup/gateway only) | 655 `.py` files; the **gateway (`openai_server.py`) is stdlib-only** — no pip dependencies at runtime |
| Tests | **891 files under `c/tests/`** (~320 C binaries in the suite), plus Python stdlib tests, engine parity harnesses, and per-family fixture checks |
| CI | 4 workflows: `ci.yml` (engine builds on every release platform, CUDA host-side without AVX2, env-registry sync check), `check.yml` (`make check` on Linux/macOS/Windows, ~45 min), `release.yml`, `site.yml` |
| Docs | 60+ reference docs in `docs/` (API, GGUF, per-model pages, tuning, speculative decoding, cluster mode, benchmarks) + READMEs in **11 languages** |
| UI | `ui/` — a one-page chat (no build step) with monitor, expert map, System One page, 7 languages; `desktop/` — a Tauri shell; `coli tui` — a full terminal UI in one C file |
| License | **Apache 2.0** (NOTICE: © 2026 Vincenzo Fornaro; third-party adaptations from antirez's `ds4` project under MIT, attribution maintained in `THIRD_PARTY_NOTICES.md`) |

This is a **mature, actively-maintained project** — commit history shows disciplined iteration (hundreds of merged PRs, each citing issue numbers and measurements), and the CHANGELOG is 225 KB of honest, measurement-backed entries.

### 2.2 Architecture: "a JIT for weights"

Every token's layer walks five steps: **route, union, place, overlap, learn**.

- **Route** — the model's own router picks its experts (colibri never overrides router semantics or silently changes precision; placement only ever decides *speed*).
- **Union** — a batch of positions reads each expert once.
- **Place** — three tiers: hot experts in VRAM (optional GPU), warm experts in RAM (per-layer LRU), cold experts on disk. A `coli plan` tool computes the placement plan for your machine; `coli doctor` verifies readiness read-only.
- **Overlap** — a pool of loaders reads missing experts on other threads while resident ones compute; a router-lookahead thread prefetches the next layer (GLM-5.2 routing is 71.6% predictable one layer ahead); one `pread` per expert's three matrices; `DIRECT=1` (O_DIRECT) helps on fast NVMe. Multiple SSDs supported via mirroring (`COLI_MODEL_MIRROR`) — two independent NVMe measured +37.5% decode.
- **Learn** — routing heat is recorded per turn (`.coli_usage`); a pinned hot set is learned from *your* conversations, so colibri gets faster the more you use it for the same kind of work.

This is why a 744B model "runs" on a 25-GB laptop at 0.05–0.1 tok/s and on a 128-GB box at 1.83 tok/s: the same engine, only the placement differs. The engineering consequence that matters for you: **RAM size gates which models *start*; disk speed and CPU bandwidth set how fast they answer.**

Additional engineering worth calling out:

- **Speculative decoding that earns its keep**: MTP heads (GLM-5.2 int8 MTP drafts 2.2–2.8 tokens/forward; Qwen3.6's head takes decode 99.7→120 tok/s on CUDA), prompt-lookup speculation (+6–7% on code edits), and a gate that skips drafting when it can't pay (measured 32% *loss* at 85% expert residency — the docs publish that honestly).
- **Faithfulness guarantees**: every engine is CI-checked against its model's reference implementation on tiny fixtures; greedy CPU output is byte-identical across backends; GLM's MLA KV state is 57× smaller than naive KV and persists crash-safe across restarts (`.coli_kv`), so a conversation reopens without re-reading the prompt.
- **GGUF-native**: any published GGUF (unsloth, ISTA-DASLab, Prism ML, LiquidAI) reads as-is, IQ1_S through BF16/MXFP4, no re-quantization. `coli import` writes the model dir; checkouts with a supported architecture (e.g. KAT-Coder v2.5 on the Qwen3.6 engine) run unchanged.

### 2.3 The API surface (what your agent can call)

`coli serve` — one process, one model, several protocols on one port (default `127.0.0.1:8000`):

| API | Endpoint(s) | Notes |
|---|---|---|
| OpenAI | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` | streaming (SSE), JSON mode, `max_tokens` clamping to context, up to 4 stop sequences, logprobs, token-ID prompts (GLM), usage counts |
| Anthropic | `POST /v1/messages`, `count_tokens` | Claude Code and the Anthropic SDKs work unmodified; full streaming event sequence; thinking translated per-engine; explicit refusals for unsupported features (`top_k`, non-text blocks) rather than silent ignoring |
| Decisions | `POST /v1/systemone` | **System One**: typed questions (`choice`/`noul`/`score`) answered with per-option probabilities + confidence — no generation, so answers can't fall outside your label set. Jev-compatible (TypeSafe SDKs tested unmodified). Answered natively by decision models or by scoring with any chat model (4 questions on one document measured 5.7× faster than generating) |
| Images | `POST /v1/images/generations`, `/edits` | Qwen-Image-2.1 (non-commercial license) |
| Tools | in chat | per-engine tool calling (every chat engine except Inkling and OLMoE), native formats per family |
| Docs-in | `--file PATH`, attachments | text + PDF parsed in a **sandboxed subprocess** with time/memory limits (`pdftotext`/`pypdf`), 64 MiB / 2 M-char cap, only files named by the caller — never paths from message text |
| Ops | `GET /health`, `GET /metrics` | scheduler snapshot in health; Prometheus histograms for queue wait, slot duration, first-output, engine-call time |
| MCP | `coli mcp` (stdio) | hardware detect, model recommend, install, start/stop/status as tool calls — for AI assistants to self-host colibri |

Two more operational details your service will rely on: **KV slots** (`--kv-slots N`, up to 16 concurrent conversations, each with independent KV/DeltaNet state, batched decode across slots, prefix reuse on repeated prompts, crash-safe persistence) and the **watchdog** (`COLI_ENGINE_DECODE_STALL_TIMEOUT` etc.) which kills a wedged engine and reloads, so one frozen generation doesn't take the service down.

### 2.4 The scheduler and multi-tenancy primitives

The gateway's `GenerationScheduler` (`c/openai_server.py:188`) is a bounded FIFO with:

- configurable `max_queue` (default 8) and `queue_timeout` (default 300 s) — overflow requests are *rejected* (they fail fast rather than piling up);
- KV-slot admission with prefix-aware slot selection (`cache_key`/`prefer` rank free slots for prefix reuse; a client may pin with `cache_slot`);
- pause/resume during engine restarts (requests wait for the new engine instead of failing — combined with `keep_engine`, an engine that died between requests gets relaunched and the queued request runs on it);
- per-request Prometheus timings, plus `x-colibri-queue-wait-ms` / `x-colibri-elapsed-ms` / `x-colibri-engine-ms` response headers.

For a single-box service this is 80% of what a commercial inference provider's admission control does. What it does **not** have: per-API-key quotas, billing, horizontal scaling, or TLS (you terminate TLS at a reverse proxy). That's the gap your service layer fills.

### 2.5 Code quality and testing

- **C engines**: dependency-free, compiled with `-O` + OpenMP; each engine is a single translation unit with shared headers ("an engine owns its architecture and nothing else"). There's an env-registry tripwire (mismatched variables warn at startup with "did you mean" suggestions), and CI checks that the documented env registry is in sync with the sources (`make check-env`).
- **Gateway**: stdlib-only `ThreadingHTTPServer` (~11.7k lines, one file) — no pip installs, no supply-chain surface at runtime, trivially auditable.
- **Tests**: ~320 C test binaries + Python suites run on all three OSes in CI; engine-vs-reference parity fixtures per family; `serve_mux_check.py` verifies multi-slot batching produces the same bytes as single-slot; a benchmark protocol doc that defines cold/warm/rotating-prompt measurement discipline.
- **Docs honesty**: rare and valuable. The README publishes *negative* results (e.g., MTP's 32% loss case; `--no-`... I mean, watchdog values "off unless set" because "no value is safe for every machine"), the CHANGELOG cites issue numbers for every claim, and the "Research" section lists open hypotheses with the evidence *still needed*. This is a research-grade engineering culture.

### 2.6 Security posture

For a local-first tool, security is taken seriously:

- **Constant-time** API-key comparison (`hmac.compare_digest`, `openai_server.py:9332`).
- **Refuses to bind non-localhost without an API key** (`openai_server.py:11530-11537`) — footgun-proofing.
- CORS allowlist model (no `*` by default), Host-header checks on the UI server (DNS-rebinding protection), page-only admin routes additionally verify the caller is loopback.
- PDF/document parsing sandboxed (separate process, time + memory limits).
- CI jobs pin the GitHub token to read-only (`permissions: contents: read`) so a compromised action can't push.
- No telemetry, no phone-home. `.coli_usage` (the learned expert heat) stays on your disk.

Gaps to be aware of when you expose it as a service (all addressed in §5): no TLS, no per-key quotas/rate limits, no request-size caps beyond the document caps, plain HTTP. None of these matter on loopback; all of them matter behind a public URL.

### 2.7 License and obligations

- **Apache 2.0** — you may run, modify, embed in a commercial service, and redistribute (including sell) software built on colibri, with: (a) keep the LICENSE/NOTICE, (b) state changes, (c) the usual patent grant. **You can build a paid service on it.**
- `THIRD_PARTY_NOTICES.md`: parts adapted from antirez's `ds4` (MIT) — attribution already maintained in-tree; keep it in your distribution.
- **The models are the real licensing surface**: GLM-5.2/5.3, Qwen, etc. come under their *own* licenses (Mixtail/MIT-style for most Qwen3-family releases, Apache 2.0 for Flint/Inkling-2/OLMoE, **non-commercial for Qwen-Image-2.1**, "under Meta's licence agreement" for Muse Spark Open). For an educational *commercial* service: pick models whose weights license permits commercial use (Qwen3 family Apache-2.0 components, Flint, Inkling-2-Mini Apache 2.0, OLMoE) and have a per-model license manifest. Qwen-Image must stay out of the paid path.

### 2.8 Audit findings summary (strengths / risks)

**Strengths**

1. Extraordinary engineering-effort-to-dependency ratio: frontier-class inference in dependency-free C; stdlib-only gateway — nothing to install, nothing to patch.
2. Real service primitives already inside: bounded queue, KV-slot batching, prefix caching, watchdog recovery, Prometheus metrics, health endpoint.
3. Multi-protocol: OpenAI + Anthropic + System One + images + MCP. Your agent code doesn't need a new SDK — it needs a base URL.
4. Research-grade measurement culture; numbers in the docs are reproducible and honest about failures.
5. Apache 2.0 with clean third-party attribution.

**Risks / limitations (all manageable, none disqualifying)**

| # | Finding | Severity | Mitigation |
|---|---|---|---|
| R1 | Single-model per `coli serve` process; multi-model = multiple processes/ports | Medium | Run 1–2 engines max on 12 GB (§3.5); your router layer (§5.3) presents them as one API |
| R2 | No TLS/per-key auth/rate limits — designed for loopback or LAN | Medium (public) | Caddy/nginx in front; your API layer issues keys (§5.3) |
| R3 | Oracle Always Free = **2 OCPU / 12 GB is the full current entitlement** (halved from 4/24 in mid-2026, enforced Aug 18, 2026) — no headroom to grow on the free box | **High** (constraint, not defect) | Model choices in §3.2 are sized for *today's* shape; growth path = cheap paid ARM shape or hybrid routing (§5) |
| R4 | Disk on free OCI shape (~200 GB boot volume max) limits model catalog | Medium | Keep ≤2 small models resident (§3.4); stream big models from a disk you don't have — don't |
| R5 | Engine rebuild needed after OS/python changes; one-person bus factor upstream (single maintainer, Vincenzo Fornaro) | Low | Pin a release; keep the build reproducible (Makefile + no deps makes this easy); upstream moves fast, re-pin deliberately |
| R6 | Model weight licenses vary; Qwen-Image non-commercial | Medium | Per-model license manifest (§2.7) |
| R7 | Watchdog values "off unless set" — a wedged engine on a server needs explicit timeouts | Low | Set all three `COLI_ENGINE_*_TIMEOUT`s (values in §3.5) |

---

## 3. Feasibility on your Oracle 2-OCPU / 12-GB server

### 3.1 What that machine actually is

Your "oracle 2ocpu, 12 GB ram server" is almost certainly an **OCI Ampere A1** Always Free instance (Arm64/NEON, no GPU). Verified current state of the free tier (see Appendix B):

- The old 4-OCPU/24-GB Always Free allocation was **halved in mid-2026**; from **Aug 18, 2026** Oracle enforces **2 OCPU / 12 GB** per tenancy (usable as 1 or 2 VMs), with 3,000 OCPU-hours + 18,000 GB-hours monthly metering. Your box is the *full* current free entitlement — not a partial one.
- Practical consequences for inference: **Arm64 CPU-only** (colibri builds plain armv8-a and runs; a `dotprod`-capable core is faster — Ampere A1 has ARMv8.2 with LSE; build on the box so `setup.sh` targets it), **no AVX2/FMA** (the x86 SIMD kernels don't apply; NEON paths and OpenMP threads do), **no GPU tier** (CPU backend only), RAM is shared and capped (12 GB minus OS ~0.5 GB), and the boot volume can be up to ~200 GB on free tier.

Two hardware facts dominate everything below: **RAM is the model gate** and **2 cores set the compute ceiling**. colibri's own planner models decode speed as *bytes-read-per-token ÷ bandwidth* + per-layer compute cost; with 2 cores you are compute-bound on dense layers and bandwidth-bound on experts, at roughly 1/4 of the 8-core machine-A numbers in the README (machine A = Ryzen 7 PRO 8700GE, 61–64 GB DDR5, NVMe — the closest published reference for CPU decode).

### 3.2 Model selection for 12 GB RAM, 2 OCPU

Applying colibri's RAM floors (must-start / runs-as-measured) and its CPU-decode measurements, scaled conservatively from 8-core machine A to your 2 cores (compute scales with cores; expect the lower bounds, and subtract for NEON-vs-AVX2 and DDR4-era single-channel Oracle instances):

| Model | `--model` id | Disk | RAM floor / measured | 8-core CPU tok/s (A) | **Your 2-core estimate** | Verdict |
|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2-4B** | `bonsai-4b` | 1.2 GB | 3 / 4 GB | 34.8–39.2 | **~12–20 tok/s** | **Best starter.** Instant loads, whole model in RAM, room for OS + KV |
| **Ternary-Bonsai-2-9B** | `bonsai-9b` | 2.6 GB | 4 / 6 GB | 21.6–23.3 | **~6–12 tok/s** | Good general chat at usable speed |
| **Inkling-2-Mini IQ2_XXS** | `inkling2-mini-iq2` | 9 GB | 4 / 12 GB | 8.0–8.4 | **~2–4 tok/s** | Quality tier: vision-capable 26B-class at the top of your RAM |
| **LFM3-VL-2B Q4** (GGUF) | via import | 2–3 GB | ~3 / 4 GB | 34.5 | **~12–17 tok/s** | Multimodal (text+images), fast, ideal for young-learner apps |
| **OLMoE-1B-7B** (GGUF) | via import | ~7–8 GB (14 GB→7 GB int8) | 8 GB | 47.4 | **~12–24 tok/s** | Only if you free RAM elsewhere; needs conversion step |
| **Qwen3-Coder Q3** | `qwen3-coder-q3` | 13.8 GB | 7 / 15 GB | 28.9–30.4 | **~7–15 tok/s** (likely lower) | Above comfortable RAM headroom — skip on 12 GB |
| Qwen3.6-35B / Flint / Qwen4-35B | — | 18–25 GB | 8–10 / 20–28 GB | 6–19 | **<1–5 tok/s, RAM-tight** | **No.** The "measured" RAM figures exceed what you can spare with an OS + gateway |
| GLM-5.2 / Kimi K3 / any giant | — | 85–1,560 GB | 16–32 GB floor | 0.05–9.4 | **impossible** | Definitely no |

**The sweet spot for your box: `bonsai-4b` (speed tier) + `inkling2-mini-iq2` or `lfm3-vl-2b` (quality/vision tier).** Realistic service profile with `bonsai-4b`: ~12–20 tok/s decode, a 1,000-token prompt prefill in a few seconds, one to a handful of concurrent conversations via KV slots (see §3.5). That is genuinely enough for a single-classroom pilot: a 150-token answer streams in ~8–12 s, and for educational use cases the *decision* API (System One) is nearly free — see §6, idea 3.

A crucial honest caveat: **these tok/s estimates are extrapolated**, from the README's machine-A measurements ÷ core count with NEON penalties assumed. colibri's own `./start-here.sh` / `coli tune` will *measure your actual box* (RAM bandwidth, disk, per-model decode estimates) and `--list` prints every model with its estimate — run that first, then trust numbers over my extrapolation. Budget an hour of benchmarking.

### 3.3 Realistic performance expectations

Using the scheduler and protocol as documented (§2.3–2.4) on your shape:

- **Time-to-first-token**: dominated by prompt prefill; on 2 cores expect 0.3–3 s for short prompts with a 4B model (machine A did a 450-token prompt on a 35B at 122 tok/s CPU; a 4B on 2 cores will prefill a few hundred tokens/second — measure).
- **KV slots**: each slot at 4k context costs hundreds of MB on the big engines but *little* on a 4B model — `coli plan --model ...` prints exact slot costs. Budget 2–4 slots on 12 GB with a small model.
- **Concurrency**: decode throughput is shared across slots (batched), so 3 concurrent users on `bonsai-4b` each see ~1/3 of solo speed *at worst*; the scheduler queues the rest with 300 s patience and rejects overflow — backpressure you can expose to clients via `x-colibri-queue-wait-ms`.
- **Uptime**: the watchdog + `keep_engine` means an engine crash costs one in-flight request, not the service. Set the three `COLI_ENGINE_*_TIMEOUT` values (I'd start: decode-stall 300, cancel 30, stall 600 for your slow box) so a wedged engine restarts unattended.
- **Oracle tenancy quirks to plan for**: free-tier instances can be **reclaimed after ~7 days of idle (CPU < ~20% average)** under the current policy — a cron heartbeat (§3.5) solves it; also expect occasional live-migrations (hence crash-safe `.coli_kv` persistence is your friend) and keep the boot volume ≤ 200 GB.

### 3.4 The disk space problem

The free boot volume (up to ~200 GB) cannot hold a catalog. Plan:

1. **Resident tier on disk**: `bonsai-4b` (1.2 GB) + `lfm3-vl-2b` Q4 (~2 GB) + optionally `bonsai-9b` (2.6 GB) — ~6 GB of models, negligible.
2. **No giant models.** Streaming tier (DeepSeek 167 GB, GLM 429 GB) is pointless on 2 cores even if the disk existed: the disk would stream experts the CPU can't chew. colibri's own rule applies — the disk sets the speed, and 2 cores set the ceiling.
3. Leave ≥ 30% boot volume free (OCI bills/limits volume size, and Linux likes free blocks) and keep `~/colibri-models` on the boot volume only.

### 3.5 Recommended server configuration

```bash
# --- Oracle Ampere A1, Ubuntu 24.04 Arm64 ---
sudo apt install -y git python3 build-essential
git clone https://github.com/JustVugg/colibri && cd colibri
./start-here.sh --model bonsai-4b --yes          # builds Arm64 engine, downloads 1.2 GB, starts serve
./start-here.sh --list                            # then: honest per-model estimates for THIS box

# production serve line (behind Caddy):
COLI_API_KEY="$(openssl rand -hex 24)" \
COLI_KV_SLOTS=3 \
COLI_ENGINE_DECODE_STALL_TIMEOUT=300 \
COLI_ENGINE_CANCEL_TIMEOUT=30 \
COLI_ENGINE_STALL_TIMEOUT=600 \
COLI_QUEUE_TIMEOUT=120 \
./coli serve --host 127.0.0.1 --port 8000 --model ~/colibri-models/bonsai-4b \
             --model-id bonsai-4b --kv-slots 3 --max-tokens 512
```

Systemd unit + Caddy (TLS) + the anti-idle heartbeat (cron: `curl -s localhost:8000/health` every 4 hours plus a light nightly 60-second inference job to keep CPU average above the reclamation threshold) — full runbook in Appendix A. Also: **pin a release tag**, don't ride `main` (6,924 commits move fast); keep the repo on the boot volume; enable unattended-upgrades but hold the kernel back if you value avoiding live-migration reboots mid-lesson (you can't — accept them; the KV persistence covers you).

---

## 4. Running it as the backend of your own AI agent

### 4.1 The one-evening setup

Two commands on your Oracle box (§3.5), then from any machine:

```bash
export OPENAI_API_BASE="https://your-domain/v1"    # or OPENAI_BASE_URL depending on client
export OPENAI_API_KEY="$COLI_API_KEY"
```

… and **every OpenAI-SDK piece of software you own now runs against your server**. Not "with a shim": the gateway implements the protocol (`/v1/chat/completions` with streaming, `tools`, `response_format`, usage), so Python `openai`, `litellm`, LangChain, LlamaIndex, aider, Continue, Roo/Cline, and Claude Code (via `ANTHROPIC_BASE_URL`) all connect natively. This is the single most important deployment fact from the audit: **colibri is API-compatible with the ecosystem you already build against.**

### 4.2 How your agent code talks to it

Minimal agent loop, no framework needed (gateway is OpenAI-shaped, so this is standard code — shown here so the shape is explicit):

```python
from openai import OpenAI
client = OpenAI(base_url="https://your-domain/v1", api_key=KEY)

def ask(prompt, history=None, slot=None):
    body = dict(model="bonsai-4b", messages=(history or []) + [{"role":"user","content":prompt}],
                stream=True, max_tokens=512)
    if slot is not None:
        body["cache_slot"] = slot        # colibri extension: pin a conversation's KV slot
    out = client.chat.completions.create(**body)
    reply = "".join(c.delta.content or "" for c in out)
    return reply
```

Notes your agent *should* use:

- **`cache_slot`** (colibri extension): pin each student/thread to a slot → the engine reuses their KV prefix instead of re-reading the whole history. On a 2-core box this is the difference between a 0.3 s follow-up and a 3 s one. Slot count is bounded by `--kv-slots`; treat it as your "concurrent active conversations" dial.
- **`x-colibri-queue-wait-ms`**: expose "queued behind N" in your UX when > 0; the scheduler gives you honest backpressure — use it.
- **Tool calling**: declared with standard OpenAI `tools` syntax; the gateway validates per-engine support and *refuses explicitly* on engines without it rather than hallucinating a format — so your agent's tool loop fails loudly, not weirdly. On your 12-GB box, `bonsai-*` (Qwen3.8-27B ternary) and Inkling-2-Mini are your tool-capable residents.
- **MCP**: `coli mcp` exposes colibri administration itself as MCP tools — meaning your *agent* can install colibri on fresh machines, recommend models, and start/stop servers as part of its own toolset. Unusual and useful for fleet management.

### 4.3 Agent patterns that colibri enables natively

1. **Reasoning-first agents**: engines with thinking modes (Qwen3.6-family `preserve_thinking`, GLM `enable_thinking`) separate reasoning from answer content — your agent can log/strip reasoning, show it in a "how I thought" pane, or use reasoning length as a difficulty signal.
2. **Prefill/continuation control**: a trailing assistant message *continues* the turn (real Anthropic contract semantics). This gives you deterministic mid-answer hand-off: stream the model's own prefix, then cut and route the continuation to a different engine (quality escalation, §5.5) or splice a rule-based suffix.
3. **Documents**: `--file` sandboxing means your agent can ingest PDFs/text up to 64 MiB/2 M chars with a hard subprocess wall — safe on a multi-tenant server *by construction*, not policy.
4. **System One as an agent tool** (details in §6.3): constrained classification with calibrated probabilities, no generation — for grading, routing, moderation, and "does this question need a human?" decisions at negligible cost.

---

## 5. The serverless composite — production grade, free

### 5.1 Why a hybrid, not pure-serverless

You asked: *"making any other serverless resources free source online to make it a production grade AI service tool."* The honest engineering answer: **colibri itself cannot run serverless** — it is a resident C process with 1–10 GB of model state, minutes-long cold loads, and an engine that assumes a persistent disk. No FaaS runtime (Cloudflare Workers, Lambda, Fly machines-on-demand) can host the engine meaningfully; the smallest useful colibri deployment *is* your Oracle box.

But the **complement** is real: build the **service plane** (auth, routing, quotas, logging, rate limits, CDN) on serverless free tiers, and treat colibri-on-Oracle as one *backend* among several — the one that serves private/sensitive/always-available traffic near cost-zero, with cloud inference absorbing bursts and specialized modalities. That composite is genuinely production-grade: it has redundancy, overflow, observability, and costs $0 at pilot scale.

### 5.2 Verified free-tier inventory

Checked December 2026 (sources in Appendix B):

| Provider | Free allowance (current, verified) | Fit in this stack |
|---|---|---|
| **Oracle Always Free (yours)** | Ampere A1 **2 OCPU / 12 GB** (halved from 4/24; enforced Aug 18, 2026), 3,000 OCPU-h + 18,000 GB-h/mo metering, ~200 GB boot volume | **The colibri node.** The only "free" place a resident LLM lives |
| **Cloudflare (free plan)** | Workers 100k req/day, Workers AI **10,000 Neurons/day** (llama-3.3-70b-fp8-fast ≈ 26,668 neurons/M input tokens → free tier ≈ **~375k input tokens/day of a 70B**), Pages, D1 (SQLite), KV, Queues (free tier), R2 (10 GB) | **The service plane**: gateway, auth, quota, routing, logs; Workers AI as overflow LLM |
| **Google Gemini API** | ~1,500 req/day free for 2.5-Flash class (with periodic policy churn; 5k/mo search-grounding for Gemini 3 class) | **Overflow "big brain"** for hard questions, long-context, and vision |
| **Groq** | ~30 RPM / ~1k RPD / 8k TPM-class free limits (model-dependent, tightened through 2025–2026) | **Fast overflow** for short answers, embeddings-adjacent jobs, JSON mode tasks |
| **Hugging Face Inference** | **Effectively gone free** (the $0.10/mo credit era ended autumn 2026; now pay-as-you-go, credits for PRO/Team) | **Not** a free backend anymore — do not architect around it |
| GitHub / Supabase / Neon | Standard free tiers (CI, Postgres, auth) | Control plane storage if you outgrow D1 |

### 5.3 The reference architecture: "Classroom Brain"

```
                       Educational apps (web / mobile / LMS plugins)
                                        │  https
                                        ▼
                ┌──────────────────────────────────────────────────┐
                │  Cloudflare Worker "brain-router"  (free tier)   │
                │  • API keys per school/teacher (KV)               │
                │  • per-key quotas (D1 counters)                   │
                │  • content moderation call (Workers AI or local) │
                │  • model routing policy (§5.5)                    │
                │  • response cache (KV, prompt-hash keyed)          │
                │  • structured logs → D1/R2                         │
                └───────┬───────────────────────┬──────────────────┘
                        │ private traffic        │ overflow traffic
                        ▼                        ▼
        ┌────────────────────────┐    ┌────────────────────────────┐
        │  Oracle A1 (yours)      │    │  Cloudflare Workers AI      │
        │  Caddy (TLS)            │    │  llama-3.1-8b / 3.3-70b fp8  │
        │  colibri serve          │    │  (10k neurons/day)          │
        │   • bonsai-4b  (speed)  │    └────────────────────────────┘
        │   • lfm3-vl-2b (vision) │                │
        │   • systemone (decide)  │                ▼
        │  systemd + watchdog     │    ┌────────────────────────────┐
        └────────────────────────┘    │  Gemini 2.5 Flash (~1.5k    │
                        │              │  req/day) — hard questions, │
                        ▼              │  long-context, vision      │
        ┌────────────────────────────┐└────────────────────────────┘
        │  Cloudflare R2 + D1 (free)  │
        │  • artifacts, exports,      │
        │    telemetry, exports       │
        └────────────────────────────┘
```

Component responsibilities (all serverless pieces fit inside free tiers at pilot scale):

- **`brain-router` (Worker, ~200 lines)**: the only public endpoint. Validates `Authorization: Bearer <school-key>` (keys in KV), counts usage into D1 (per-key daily quota), applies the routing policy, streams the proxied SSE back, and writes a log line per request. Workers stream SSE natively — colibri's streaming passes through unchanged.
- **Cache layer**: educational traffic is highly repetitive (same chapter questions, same explanations). KV-cache canonicalized prompt+params → response for 24 h. This multiplies every free tier; expect 30–60% hit rates on homework-help traffic and near-100% on static curriculum Q&A.
- **The Oracle node**: reaches the internet *outbound* only; the Worker connects to it via Cloudflare Tunnel (`cloudflared`, free, no public IP needed — Oracle gives you a public IP anyway, but Tunnel saves you the firewall dance and hides the origin). TLS terminates at the tunnel; `COLI_API_KEY` is the second factor inside.
- **R2**: PDFs of worksheets, voice files awaiting transcription, exported grades. 10 GB free covers a lot of worksheets.
- **D1**: schema `keys(school, quota, used)`, `usage(key, day, tokens)`, `feedback(id, stars, comment)` — all free-tier sized.

### 5.4 Traffic math: what free tiers actually cover

Assume a class of 40 students × 10 questions/day, average 300 input + 200 output tokens per answer:

- Daily need: 40 × 10 × 500 = **200k tokens/day** (120k in, 80k out).
- **colibri on your Oracle box does all of it for $0** at 12–20 tok/s aggregate (even at a pessimistic 8 tok/s: 80k output tokens = ~2.8 h of engine time spread over a day — 12% duty cycle on one core-pair; comfortably inside the scheduler with 3 KV slots and queue patience).
- Burst/overflow: a school-wide exam week (10× traffic) spills to Workers AI — **10,000 neurons/day ≈ 375k llama-70B input tokens** absorbs the second school *entirely*, or a 10× day of overflow.
- Gemini's 1,500 req/day covers ~1 per-student hard-question escalation daily.
- The composite cost: **$0** up to roughly **two schools / ~80 students**, then linearly into pennies (Workers AI is $0.011 per 1k neurons past free; Gemini Flash ~$0.30/M-ish input — verify current sheet at billing time).

That is a defensible "production grade" claim: redundant backends, honest quotas, cached hot paths, observability (Worker logs → D1), and a hard privacy story — **student PII never leaves your Oracle tenancy unless the router decides to escalate**, and you can make that decision *policy*, not accident (§5.5).

### 5.5 Routing policy design

The router is where the product lives. Concrete policy, in priority order:

1. **Decisions, not text** (System One first): grading a multiple-choice answer, classifying a question's topic/difficulty, checking "is this a safeguarding concern?", "does this need a teacher?" — these are `choice`/`noul` questions. Route to `POST /v1/systemone` on colibri (no generation → ~zero token cost, no hallucination surface, calibrated confidence you can threshold). Your 2-core box can answer **thousands of these per hour**. This is the architectural insight the whole composite should be built around: *most educational "AI" calls are decisions, and decisions are nearly free.*
2. **Cached** exact/normalized hits → KV (free, instant).
3. **Speed tier**: conversational chat, simple explanations, young-learner phrasing → colibri `bonsai-4b`/`lfm3-vl-2b` (12–20 tok/s, streaming, private).
4. **Quality tier**: hard STEM explanations, multi-step math, code exercises → escalate. Preference order: Gemini 2.5 Flash free quota → Workers AI llama-3.3-70b neurons → (optional paid colibri upgrade on a bigger Oracle shape later).
5. **Vision**: worksheet photos → colibri `lfm3-vl-2b` when bandwidth is trivial; OCR-heavy or low-light → Gemini vision overflow.
6. **Privacy gates**: prompts containing student names/PII (regex before send, redact or force-local), safe-search/moderation on user-generated content before it reaches *any* model, per-key quotas that fail soft ("explanation queued, plain answer now").

Cache the *routing decision* too (hash of prompt prefix → chosen tier), so follow-ups in a thread stay on one model unless quality signals say otherwise.

---

## 6. Original ideas — beyond the obvious deployment

Ideas I'd actually pursue, roughly in value order; all are compatible with the audited architecture (nothing here requires forking colibri):

1. **"The decision API is the product" — a grading copilot.** Build the teacher-facing service on System One, not chat. A teacher uploads an exam + rubric; every auto-grade question becomes a batch of `choice`/`score` calls with the rubric as `criteria`; colibri returns calibrated probabilities, and the UI shows teachers only the *low-confidence* items (confidence < threshold) for human review. Your 2-core box grades a full class's objective items in minutes, at zero marginal cost, with an auditable confidence trail (important for school procurement: it's a measurement, not a vibe). This flips the "AI in schools" story from "AI answers students" (expensive, scary) to "AI pre-grades and flags" (cheap, teacher-in-command).
2. **Curriculum-tuned expert pins as a feature.** colibri learns `.coli_usage` routing heat from *your* traffic. Feed it a week of your curriculum, then snapshot the learned hot-set; ship it with the deployment ("warm cache profiles" per subject). On a 2-core box this is modest; on any future bigger box it's a real moat — your service ships pre-warmed for *physics grade 9* because you tuned it there. colibri's docs treat this as open research (routing-heat A/Bs are a listed open question); a school workload with fixed textbooks is the *ideal* controlled experiment to contribute back — good open-source citizenship that also gets you upstream attention.
3. **Kanban of the classroom, powered by `noul`.** "Is this student idle?" "Did the attempt show real effort?" "Is help needed now or would waiting teach more?" — all `noul` (yes/no-with-probability) questions over the student's event stream. Store probabilities, not answers; trend them per student; surface to teachers as early-warning dashboards. The decision API makes this cheap enough to run *continuously*, which chat-based designs never achieve.
4. **An offline-first device story.** colibri's whole thesis is big models on weak hardware. `bonsai-4b` runs on a 4-GB school lab PC; the *same* API your cloud router speaks. Package "Classroom Brain Local": a single .sh + USB model folder for schools with no internet — same code path as cloud, minus the router. This is a real market (rural/low-bandwidth schools) that serverless-first competitors structurally cannot serve, and it reuses 100% of your work.
5. **Cost-aware routing as a public metric.** Log, per request: tier chosen, tokens, $-marginal (0 for local), latency, confidence. Publish a per-school monthly report: "94% of answers served locally, $0.004 spent." The audit found colibri's culture is measurement-driven; mirror it in your product — procurement officers buy transparency. Technically this is trivial (D1 counters), but it converts the *architecture* into the *sales pitch*.
6. **Voice worksheets via System One scoring.** ASR output → `score`-type question against rubric criteria ("pronunciation targets hit: /ɔ/ 0.8, /æ/ 0.3") → teacher gets per-phoneme heatmaps. You're scoring, not generating, so a wrong answer is a number, never a hallucinated sentence. (ASR itself needs a model — that's an overflow-tier job.)
7. **Contribute the "2-core Arm64 server" benchmark back upstream.** The README's machine table has no Ampere A1 datapoint. Run their `docs/benchmarking.md` protocol on your Oracle box (rotating-prompt median, hardware logged) and open an issue with the results — they explicitly ask for exactly this, and you'll have characterized your production hardware with their own tooling, which doubles as your capacity-planning data.
8. **Later, if this grows**: the paid-Oracle next shape (4 OCPU/24 GB, ~$15/mo, or Ampere A1 with more cores) unlocks `qwen3-coder-q3` for code-teaching and `qwen36-35b` thinking-mode for real reasoning at 6+ tok/s — plus colibri's **cluster mode** (coordinator + workers over TCP, deterministic expert hashing) turns *N cheap Arm boxes* into one bigger engine; that's your scale-out story without ever touching GPU prices. And a second free Oracle tenancy (if you register another account — allowed per terms for separate identities) becomes worker #1 with one `coli cluster worker` command.

---

## 7. Risks and honest limitations

1. **Free-tier fragility is the #1 product risk.** Oracle already halved the free shape once (2026). If it halves again or enforces idle reclamation harder, your local tier shrinks. Mitigation: the router treats local capacity as *optional* (it overflows automatically), keep the heartbeat cron, and keep a $5–15/mo paid-shape upgrade path scripted. Never let a paying-customer SLA depend on a free tier.
2. **Extrapolated performance.** My 2-core tok/s estimates are informed extrapolation (§3.2), not measurements on your exact instance. The variance matters for UX design (streaming hides 8 tok/s well; it does not hide 1 tok/s). **Benchmark before you promise.** `start-here.sh --list` + `docs/benchmarking.md` give you real numbers in an afternoon.
3. **Model licenses ≠ engine license.** Apache-2.0 colibri can carry commercial terms fine; several *models* cannot (Qwen-Image non-commercial; Muse Spark under Meta's agreement; check each GGUF's repo license before commercial use). The safe commercial set today: Qwen3-family Apache-2.0 components, Flint, Inkling-2-Mini, OLMoE, Ternary-Bonsai (Apache 2.0 per README). Keep a LICENSES.md manifest per model you serve. (Not legal advice; have counsel sanity-check the manifest once.)
4. **Single-model processes.** Each `coli serve` holds exactly one model. On your box that's one process (maybe two, tiny ones) — the router abstracts this, but operations (restarts, upgrades) are per-engine. Systemd units per engine, health checks per engine.
5. **No upstream contract.** One maintainer, fast-moving main, no LTS promises. Pin tags, subscribe to the CHANGELOG, and budget a quarterly re-pin. The engine's dependency-free build is your friend here: a pinned checkout from 2026 will still build in 2028.
6. **Content safety is your job.** colibri does no moderation. The router must own it (pre-send regex/redaction + a moderation decision call — System One `noul` can do this locally, which is a nice self-contained loop: your box moderates for the cloud models too).
7. **Privacy story needs finishing.** "PII stays on the Oracle box" is only true if the router *enforces* it (redact-then-escalate, or local-only for flagged content). Build the gate before the first student types their name into a prompt.
8. **Streaming through free-tier proxies:** Cloudflare Workers stream SSE fine, but free-tier Worker CPU-time limits (10 ms CPU/invocation, wall-clock generous) plus cold colibri first-tokens (seconds on 2 cores) mean you must return the Response stream promptly, not buffer it. Standard pattern; just don't accidentally set `stream: false` in the proxy.

---

## 8. Verdict and recommended path

**colibri is real, excellent, and immediately usable by you.** It is one of the rare local-inference projects where "production grade" is not marketing: bounded queues, watchdog recovery, crash-safe KV, Prometheus metrics, multi-protocol APIs, 891 test files, read-only-pinned CI, and an Apache-2.0 license — all verified in this audit. Its limitation on your hardware is not quality but *capacity*: your Oracle 2-OCPU/12-GB box places you firmly in the small-model tier (`bonsai-4b` ≈ 12–20 tok/s, `lfm3-vl-2b` for vision, System One nearly free), which is *still enough* to run a genuinely useful educational pilot for 1–2 schools at $0.

**Recommended path, in order:**

1. **Day 1**: `./start-here.sh --model bonsai-4b --yes` on the Oracle box; run `--list` and the benchmarking protocol; record your real tok/s (contribute the datapoint upstream — idea 7).
2. **Week 1**: systemd + Caddy + watchdog timeouts (Appendix A); KV slots pinned per conversation; point one OpenAI-SDK test app at it. Verify Claude Code works against it as a free coding-agent backend (it does — `ANTHROPIC_BASE_URL`, any non-empty key).
3. **Weeks 2–3**: build the `brain-router` Worker (auth, quota, cache, routing policy §5.5) with Workers AI + Gemini as overflow; the decision-first grading copilot (idea 1) as the first product surface, because it's the highest value per token and the cheapest to run on your box.
4. **Month 2+**: add the local/offline distribution (idea 4), publish the cost-transparency report (idea 5), and only then consider a paid Oracle shape or cluster mode for the quality tier.
5. **Do not**: attempt GLM-5.2/Kimi-class models on this box, build on `main` without pinning, serve Qwen-Image commercially, or let a paid SLA depend on any free tier.

The composite in §5 is the honest answer to "production grade on free resources": colibri (the only credible *free, resident, private* LLM backend you own) for the 90% case, serverless free tiers as the elastic 10% and the entire service plane, and System One as the design insight that makes a 2-core box punch far above its weight.

---

## Appendix A — Command cheat-sheet for your server

```bash
# ---------- install (once) ----------
sudo apt install -y git python3 build-essential
git clone https://github.com/JustVugg/colibri && cd colibri
./start-here.sh --model bonsai-4b --yes    # builds arm64 engine + downloads model + serves
./start-here.sh --list                      # honest per-model estimates for this box

# ---------- models that fit 2 OCPU / 12 GB ----------
# bonsai-4b         1.2 GB disk, 3/4 GB RAM   ~fast small chat/thinking
# bonsai-9b         2.6 GB disk, 4/6 GB RAM   better quality, slower
# lfm3-vl-2b (GGUF) ~2 GB disk, ~3/4 GB RAM   vision (worksheet photos)
# inkling2-mini-iq2 9 GB disk, 4/12 GB RAM     strongest quality that fits (tight)

# ---------- production serve ----------
COLI_API_KEY="$(openssl rand -hex 24)" \
COLI_KV_SLOTS=3 \
COLI_ENGINE_DECODE_STALL_TIMEOUT=300 \
COLI_ENGINE_CANCEL_TIMEOUT=30 \
COLI_ENGINE_STALL_TIMEOUT=600 \
./coli serve --host 127.0.0.1 --port 8000 --kv-slots 3 --max-tokens 512 \
   --model ~/colibri-models/bonsai-4b --model-id bonsai-4b

# ---------- ops ----------
./coli doctor --model ~/colibri-models/bonsai-4b   # read-only readiness check
./coli plan  --model ~/colibri-models/bonsai-4b    # RAM/slot budget for this box
./coli status / ./coli stop / ./coli logs -n 50
curl -s localhost:8000/health | jq .                 # scheduler snapshot
curl -s -H "Authorization: Bearer $COLI_API_KEY" localhost:8000/metrics | head

# ---------- point clients at it ----------
export OPENAI_BASE_URL=http://SERVER:8000/v1 OPENAI_API_KEY=$COLI_API_KEY
export ANTHROPIC_BASE_URL=http://SERVER:8000 ANTHROPIC_API_KEY=$COLI_API_KEY ANTHROPIC_MODEL=bonsai-4b
# decision API:
curl -s http://SERVER:8000/v1/systemone -H "Authorization: Bearer $COLI_API_KEY" \
  -H 'Content-Type: application/json' -d '{
    "state": "Student answered: the ball falls because gravity is a force. Mark scheme: mentions gravity=1, mentions acceleration=1, no air-resistance confusion=1.",
    "questions": {"grade": {"type":"score","instructions":"Score 0-3",
               "criteria":{"score":"0 to 3"}},
               "misconception": {"type":"noul","instructions":"Any air-resistance misconception?"}}}'

# ---------- systemd unit sketch ----------
# [Service]
# Environment=COLI_API_KEY=... COLI_KV_SLOTS=3 COLI_ENGINE_DECODE_STALL_TIMEOUT=300
# WorkingDirectory=/home/ubuntu/colibri/c
# ExecStart=/home/ubuntu/colibri/c/coli serve --host 127.0.0.1 --port 8000 --kv-slots 3 --max-tokens 512 --model /home/ubuntu/colibri-models/bonsai-4b --model-id bonsai-4b
# Restart=always
# Caddyfile: your-domain { reverse_proxy 127.0.0.1:8000 }
# anti-idle (free-tier reclamation): cron every 4h -> curl health; nightly 60s chat job
```

## Appendix B — Sources

Repository (audited directly, commit `3f367b9b`, v2.4.0): README.md (model tables, benchmarks, architecture), `docs/api.md` (gateway, scheduler metrics, KV slots, watchdog), `docs/ENVIRONMENT.md` (env registry), `docs/cluster.md`, `docs/MCP_SERVER.md`, `ui/README.md`, `c/openai_server.py` (scheduler, auth), `.github/workflows/ci.yml` + `check.yml`, `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `docker/`.

External facts (checked 2026-12-12):
- Oracle Always Free current limits: <https://www.oracle.com/cloud/free> and the halving/enforcement reporting: <https://www.infoq.com/news/2026/07/oracle-cloud-free-tier-limits>, <https://terminalbytes.com/oracle-cloud-free-tier-changes-2026>, <https://news.ycombinator.com/item?id=49183750>
- Hugging Face Inference pricing/free-credit status: <https://huggingface.co/docs/inference-providers/en/pricing>, <https://klymentiev.com/blog/huggingface-inference-api>
- Cloudflare Workers AI free allocation and neuron pricing: <https://developers.cloudflare.com/workers-ai/platform/pricing>
- Gemini API free-tier limits: <https://aistudio.google.com/docs/pricing>, <https://aistudio.google.com/docs/rate-limits>, community confirmation of ~1,500 RPD for 2.5 Flash: <https://discuss.ai.google.dev/t/grounding-free-quota-clarifying-2026-rules-for-gemini-2-5-flash-paid-tier-1/144593>
- Groq free-tier limits: <https://console.groq.com/docs/rate-limits>
- colibri upstream project context: <https://github.com/JustVugg/colibri>

*Performance figures for 8-core machine A ("Ryzen 7 PRO 8700GE") and the 2-core extrapolations are from the repository's own benchmark tables and my capacity model (§3.2); treat the latter as planning estimates until you run the repo's benchmark protocol on the actual instance.*
