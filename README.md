# DSV41 offload — full source: DeepSeek-V4.1-Flash on two DGX Spark (GB10) nodes with an x86 RTX 3090 offload host

> **Retired.** PLI Labs retired DGX sPLIce for DeepSeek-V4.1-Flash-1017 on November 5, 2026. For DeepSeek-V4.1-Flash-1214 on two DGX Sparks, see [DGX Megaspeed Honeypot](https://github.com/ProprietaryLegal/DGX-MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2) ([weights](https://huggingface.co/ProprietaryLegal/DGX-MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2)).

This is the October 27, 2026 integration snapshot of DGX sPLIce (source revision `27d3ca2b78b1`).
Two DGX Sparks ran the model. An x86 host served the Engram tables from RAM and ran the DSpark drafter
on two RTX 3090s linked by NVLink. The archive includes the launch scripts, packed KV pages and measurement tools.
The weights are separate. The experiment notes describe the state of each test when it was written.

**Hugging Face:** [Card and files](https://huggingface.co/ProprietaryLegal/dsv41-offload) · [collection](https://huggingface.co/collections/ProprietaryLegal/deepseek-v41-flash-on-two-dgx-sparks) · **Weights:** [DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-LegalWeighted-DGX-Spark](https://huggingface.co/ProprietaryLegal/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-LegalWeighted-DGX-Spark) · **DGX sPLIce:** [DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload) · **Progress log:** [deepseek-v41-flash-2x-dgx-spark-progress](https://github.com/ProprietaryLegal/deepseek-v41-flash-2x-dgx-spark-progress) · **Hub:** [pli-labs](https://github.com/ProprietaryLegal/pli-labs)

The [October 27 deployment](reports/build/BUILD.md) used the [`production`](https://github.com/ProprietaryLegal/dsv41-offload/tree/production) branch. It requires the image, model and a local K1 promotion record. The later [DGX sPLIce release](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload) added sampled drafting.

<!-- pli:blurb:start -->

> Published by [PLI Labs](https://proprietarylegal.ai/labs.html), the open research arm of [Proprietary Legal Intelligence](https://proprietarylegal.ai). PLI builds AI systems around a legal organization's own work product, combining retrieval, staged workflows, validation, and attorney review. Visit [proprietarylegal.ai](https://proprietarylegal.ai) to explore our work and discuss what your organization needs.

<!-- pli:blurb:end -->

## Deployment on October 27, 2026

Labels: **MEASURED** on our hardware; **ESTIMATED** by arithmetic; **UPSTREAM** someone else's number on someone else's stack
(self-reported, not reproduced here).

| | Value | Label |
|---|---|---|
| Single-stream decode, production (short prompt / 32K / 150K, medians of 38 / 38 / 14 runs) | 57.5 / 51.8 / 51.7 tok/s | MEASURED |
| Decode per request with 3 / 4 concurrent users at 32K | 30.2 / 24.8 tok/s | MEASURED |
| Prefill at 150K tokens | ~2,170 tok/s (time to first token ~69 s) | MEASURED |
| Speculation on vs off (on-Spark DSpark drafter, October 22) | 56.0 vs 41.9 tok/s short; 64.6 vs 41.0 at 32K | MEASURED |
| KV pool after moving the drafter off the Sparks and increasing the KV budget | 989,460 to 1,604,926 tokens (+62 %) | MEASURED |
| KV pool with page packing at 6 GiB per rank | 1,604,926 to 2,502,600 tokens (+55.9 %), max request 327,680 | MEASURED |
| Remote Engram (x86 RAM over RDMA) | byte-exact; −5.4 to −5.7 % time to first token | MEASURED |
| Rank-0 firmware display reservation 2 GB → 512 MiB | +1,532 MiB usable memory | MEASURED |
| Public two-Spark V4.1-Flash prose decode reported in October 2026 | 56.8–59.3 tok/s | UPSTREAM |

Exact versions, serving settings, overlays and the full measured table are in
[`reports/build/BUILD.md`](reports/build/BUILD.md).

## Layout

The files here mirror GitHub’s `main` branch. The production snapshot and experiment branches are on GitHub. The `production` settings enabled K1 and the remote drafter. The `main` settings did not. The [runbook](RUNBOOK.md) starts with the earlier one-card setup.

| Path | What |
|---|---|
| `serve.sh`, `start.sh`, `stop.sh`, `dsv41.env`, `RUNBOOK.md` | two-node TP2 launch on the serving image (rank 0 head, rank 1 worker) |
| `offload/dspark/` | remote DSpark drafter: Spark-side `remote_dspark` speculator, x86 worker (EXL3 K2 experts, CUDA graphs, TP2 over NVLink), native-weight kernels, depth policy, sampled drafting reference code, drafter-training tooling (D2) |
| `offload/drafter/acc_split/` | DP-2 acceptance split: drafted tokens accepted per round by prompt, token budget, segment, batch and window, with the metric reconciliation (analysis only) |
| `offload/engram/`, `offload/transport/` | Engram tables in x86 RAM; the `ofl` RDMA RC / TCP request–response transport |
| `offload/kvpack/` | packed KV pages and head-memory switches (K1) |
| `offload/prefixstore/` | prefix KV store tiers; the MC1 tier is on the separate `lane/matter-cache` branch |
| `offload/launch/` | measurement windows, admission checks and scoped remote commands. The WIN2 rule is on `lane/win2` |
| `offload/gb10_budget/` | window cells, memory floors, budgets |
| `offload/upstream_adopt/` | upstream patches and tests. The UP3, UPF and UPX experiments have separate branches below |
| `offload/promote/` | promotion packages with exact rollback |
| `offload/audit/` | numerics and RNG audits |
| `reports/` | test results for this tree (`reports/tests/`) and the production build record (`reports/build/`) |

**GitHub branches.** Each records a point in the project’s history.
The original commit on each branch identifies its source revision.

| Branch | What it holds |
|---|---|
| `main` | The integration snapshot (all merged work, including the DP-2 acceptance split). |
| `production` | The October 27 deployment (source tag `prod-k1-327-ops1-20261026`). Its K1 guard requires a local promotion record and rollback files under `logs/k1-promotion/`. |
| `lane/win2` | The shared measurement rule WIN2 with its third revision (R3). |
| `lane/census` | The expert census: CEN0 tables (experts and bytes touched per verify round) and the CEN1/CEN3/CEN4 window runners. |
| `lane/lsuite` | The legal evaluation suite: runner, scorers and pre-registered pass rule (task data not included). |
| `lane/matter-cache` | MC1, an opt-in, restart-surviving matter tier for the prefix KV cache (code only). |
| `lane/dw1` | DW1 drafter-wait measurements: per-stage step timer, one CUDA graph per step, fused-pair identity probe. |
| `lane/dp5` | DP-5 locked-clock sweep for the drafter worker GPUs, with its report tabulator. |
| `lane/pp4` | Sampled drafting (PP3/PP4): top-32 sampled drafts with their probabilities carried to the verifier. |
| `lane/pp4-win2` | PP4 admission and measurement on the WIN2 rule (including the admission API fix). |
| `lane/pp4-promote` | The PP4 installation and rollback package. Sampled drafting entered service on October 29. |
| `lane/nbw-win2` | The unused WIN2 retest for the native-weight drafter. That drafter never entered service. |
| `lane/pc1-win2` | PC1 prefill-chunk experiments for time to first token (default-off settings, paired TTFT gates). |
| `lane/sp-prefill` | R-SP, prompt-only sequence-parallel prefill on K1 (CPU-qualified overlay, default off). |
| `lane/tv1` | TV1 verification reductions (default-off compact verification, FP8 candidate-only scorer, 0.9-nat near-tie). |
| `lane/up2-adopt` | Adoption of upstream patches (UP2) under the WIN2-R3 run sheet. |
| `lane/up3-win2` | UP3 upstream arms isolated on pinned production, in fenced two-node windows. |
| `lane/upfix` | Upstream vLLM fixes and top-k kernels (R-UPF). |
| `lane/upx` | Idle cache release and expert-row splitting (R-UPX battery runner). |

## What is not here (data boundary)

No model weights or shards; no prompt sets, captured requests or generated model text; no benchmark or window output files;
no client data of any kind. Specifically:

- **Benchmark corpus.** Supply public CourtListener opinions as `opinions_cl.jsonl` and public RECAP filings as `filings_recap.jsonl`. Each line is a JSON object with `text` and optional `title`, `court` and `date`. The [original driver](bench.py) reads them from `data/`. For [bench2.py](offload/bench/bench2.py), use `--data-dir` to point to the directory. The two hashes in [data/SHA256SUMS](data/SHA256SUMS) identify the original extracts. The paths are examples. The package omits both extracts. Only the original files will match those hashes.
- **Prompt sets live outside the code.** `bench.py` and `offload/bench/bench2.py` read their workloads and record
  vocabulary from the JSON file named by `DSV41_BENCH_SPEC_FILE`; `offload/engram/tests/logit_ab.py` reads its prompts
  from `DSV41_LOGIT_AB_PROMPTS_FILE`; `offload/dspark/worker/tools/parity_ref.py` reads its text from
  `DSV41_PARITY_TEXT_FILE`; the six greedy reference prompts come from `DSV41_GREEDY_PROMPTS_FILE`. The code paths are
  unchanged; only the literals moved. Still withheld: `quality.py`, `functest.py`, `offload/dspark/d2/prompts.py` and its test.
- **Legal suite (`lane/lsuite`):** runner, scorers and the pre-registered pass rule only. The task file
  (`tasks.v1.json`) and its source data are not published; test fixtures are synthetic.
- **Matter cache (`lane/matter-cache`):** code only — no matter names, namespace keys, exclusion lists or their
  hashes. The exclusion tool fails closed until `--expect-sha256` names the operator's own reviewed list.
- **Host names and paths are role names and placeholders.** `sparkhead` = DGX Spark rank 0 (API), `sparkworker` = rank 1,
  `x86host` = the x86 offload host with the RTX 3090s, `controller` = the workstation that runs the measurement harness;
  `HEAD_IP`, `LAN_IP`, `TAILNET_IP` stand for addresses. Our directories appear as neutral absolute paths:
  `/opt/dsv41/data` (data and state on the controller), `/opt/dsv41/x86host-data` (the offload host),
  `/opt/dsv41/campaigns/DSV41-OFFLOAD` (measurement campaign files), `/opt/dsv41/repos`, and home directories
  `/home/operator`, `/home/rank0user`, `/home/rank1user`. Point them at your own locations before use. `GX10` is the ASUS
  product name. The `10.202.x.x` addresses are private point-to-point RoCE links.
  Replace the four GPU placeholders (`GPU-00000001-…` through `GPU-00000004-…`) with your own IDs from `nvidia-smi -L`.
  `window/coordinator` stands for the operator in `WINDOW_COORDINATOR` and `D2_COORDINATOR`. Service names such as `drafting-client` are examples.
  For scripts that source `~/.config/dsv41/paths.sh`, set `HARNESS_PYTHON` there to the path of your Python interpreter.
- **Pinned hashes.** Checksums of files changed for publication refer to their published bytes.
  The measurements predate the changes to names, paths, identifiers and prompt loaders.

## Tests and build

The repository’s `tools/check_docs.py` checks Markdown links and headings. Its other checks need the original lane index (`documents/README.md`) and Window 4 tables (`offload/results/COMPARISON.md`). Those files stayed outside the public archive. The [two-card comparison](https://github.com/ProprietaryLegal/dsv41-dspark-drafter-tp2-nvlink#controlled-gb10-comparison-2026-10-23) gives the corrected range.

The [October 28 CPU tests](reports/tests/TESTS.md) covered the original snapshots in a network-isolated sandbox.
On `main`, 2,559 tests passed, 714 distinct tests failed or raised errors and 300 were skipped.
The report breaks down the results by branch and explains which tests require hardware, local files or a different environment.
These counts predate the placeholder changes. [`reports/build/BUILD.md`](reports/build/BUILD.md) records the production image digest, pinned commits,
serving settings, overlays and the measured performance table.

## Method notes worth copying

- During the paired tests we paused production, alternated the candidate and control on the same nodes,
  then checked the restored deployment against six greedy references.
- A schedule test judged only where the candidate and control are identical is an A/A test; it can still "lose" by chance.
  Measure where the configurations actually differ.
- Exact greedy identity is the right gate for restores and the wrong one for drafting changes: BF16 near-ties flip at
  0.5/1.0-nat logit steps. Use a near-tie tolerance (with the differing token located on the common prefix), and
  distributional checks.
- Paired per-request seeds and many short requests shrink run-to-run noise far more than longer runs.
- Acceptance depends mostly on the prompt (one 32K summary prompt holds 1.59 accepted drafts per round over 70 runs, one
  short drafting prompt 1.00 over 77): compare arms on the same prompt identity, never pooled across prompts.

## Licence

Original PLI Labs code: Apache-2.0 (`LICENSE`). Third-party material keeps its licence and attribution — see `NOTICE` and
`LICENSES/`. DeepSeek supplies the model and the DSpark drafter; no model files are distributed.
