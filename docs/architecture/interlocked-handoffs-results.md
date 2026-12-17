# Interlocked handoffs: 2026-12-17 measurement record

[Revisions, implementation review and reproduction](interlocked-handoffs.md)

**Inconclusive.** The two baseline runs differed by 199.2 decode tokens/s. GPU utilization
sampled before the two candidate launches was 53% and 76%, versus 7% before both baseline
launches. These snapshots cannot identify the cause or quantify interference during inference.
The apparent decode loss and prefill gain are both smaller than the spread within the experiment.

## GPU ABBA

`6298d2eb` (A) and `27593aa3` (B), Release, WSL2 x86-64, RTX 5090, **600 W** in all four
runs, driver 616.92, CUDA toolkit 13.3.73. Qwen4 35B A3B Unbound NVFP4, direct PLE,
NVFP4 KV, DFlash2, spec 8, seed 42. Each run used one batch slot, context 16,720 and
10,240 primary expert slots (16.9 GiB, 100% in VRAM, zero spill). All four exited successfully.

| Order | Free MiB before | GPU busy before | Decode tok/s | ms/window | Passes/s | 16K prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A | 29185 | 7% | 360.98 | 13.419 | 74.52 | 2439.44 |
| B | 24503 | 53% | 424.72 | 11.405 | 87.68 | 2533.96 |
| B2 | 24501 | 76% | 392.49 | 12.342 | 81.02 | 4728.10 |
| A2 | 29208 | 7% | 560.14 | 8.648 | 115.63 | 3851.27 |
| A pooled | | | 439.03 | 11.034 | 90.63 | 3145.36 |
| B pooled | | | 407.97 | 11.874 | 84.22 | 3631.03 |

Divide total generated tokens and total windows by total decode seconds for throughput and
passes/s. Divide total decode milliseconds by total windows for ms/window. Prefill is the
arithmetic mean of the two engine rates per build. Observed B versus A: decode −7.1%,
ms/window +7.6%, passes/s −7.1%, prefill +15.4%. These are descriptive figures only.

### Fixture values from `basalt-bench -o json`

| Fixture | Tokens | Windows | Accepted drafts | A ms | B ms | B2 ms | A2 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv | 1200 | 395 | 805 | 4400.7 | 4758.5 | 5298.5 | 3480.9 |
| struct | 7230 | 990 | 6241 | 15794.2 | 11705.3 | 14919.4 | 9091.6 |
| prose | 1200 | 603 | 597 | 6482.8 | 6209.7 | 4317.9 | 4619.6 |
| pp16384 (prompt) | 16676 | | | 6836 | 6581 | 3527 | 4330 |

The decode counts matched in every run. No token-by-token comparison was recorded. The 16K
fixture had 16,676 prompt tokens, including formatting. The benchmark did not exercise the
production three-slot workload or the two-card handoff.

## CPU checks

The DirectFile async tests passed in all four runs. PLE concurrent ticket counts below are
from timed stress tests with mixed request sizes and injected delays. They measure neither
bytes read nor inference throughput. The candidate's own test adds collector and close coverage.

| Harness | Row bytes | A | B | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| Each revision's test | 90 | 1301 | 1393 | 1399 | 1326 |
| Each revision's test | 176 | 1265 | 1372 | 1332 | 1275 |
| Same baseline source | 90 | 1277 | 1405 | 1085 | 1134 |
| Same baseline source | 176 | 1302 | 1064 | 1115 | 1126 |

All 12 CPU invocations passed. The first harness averaged 1,291.75 tickets for A and
1,374 for B (+6.4%). The common harness averaged 1,209.75 for A and 1,167.25 for B
(−3.5%). Neither comparison establishes a repeatable gain.

The candidate passed all eight focused CTest targets in the [guide](interlocked-handoffs.md).
The expanded DirectFile test passed five consecutive runs with 8,192 reads, concurrent
producers and collectors, and ring wraparound. PLE concurrency passed under AddressSanitizer
and UndefinedBehaviorSanitizer. ThreadSanitizer failed to start in WSL with `unexpected memory
mapping`; rerun on a supported host. Windows, Arm64 and physical two-GPU execution remain unverified.

## Evidence identifiers

Both `git archive` builds reported `commit: unknown`. The source revisions come from the
archive selection, with binary hashes below for identification. The original model file hash
was not recorded. The original local archive `basalt-6298d2eb-vs-27593aa3.tar.gz` includes
`abba-opbwxic1/{A,B,B2,A2}/` with commands, results, engine and draft logs, plus CPU and
build logs. The archive is local and can expire; the tables above preserve the comparison inputs.

```text
SHA-256                                                           File
2d1076e0df73f816e9fb7c5d989c44ec741e89cab22f394772fda1e4d29284e3  basalt-6298d2eb-vs-27593aa3.tar.gz
ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b  data/profiles/qwen4exp-40x256.prof
d13b4bc1b6a8de24027e1be930404306a6a534ce2fff9369e4e9754c29cc9bd5  A/bin/basalt
2016972794fb32e4a45f0b634e7ec445a430afd713661b77a76faffd0306bc19  A/bin/basalt-bench
1bf798617125e421d22caa7fc90418c4a22881f1cb08ad0406aafd97dc6d0e7b  B/bin/basalt
7cd46d418a3860d226f41badc9a2f23da2db2c6f5ece442da07996c35d5b544d  B/bin/basalt-bench
b1bb6ca81457e46b3c72358259db4ee1824f75fd148714addbf9a7ef7795b7fa  A/results.json
d1a709c37157155f5a781386e50d48430fe77c2b3d90adb992372fb683f09f78  B/results.json
ab2dcf32d34b97160873677f69696c64d12f56bf4c6003af14d685d9d803685a  B2/results.json
c2efbeca51026b4b45d4d345db5efc504b8019ecd73890e88add31bf24cd0212  A2/results.json
```
