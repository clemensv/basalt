# Interlocked handoffs: review and rerun guide

**Decision: keep `perf/interlocked-handoffs` experimental.** The first comparison had large
run-to-run variation and unequal GPU load. Repeat it with exclusive GPU access before merging.
The [measurement record](interlocked-handoffs-results.md) contains the original numbers, build
identities and limitations. The running service was restored to its previous binary.

## What to check out

| Role | Git revision |
|---|---|
| A: `prod` when measured | `6298d2eb9e8a4ae85bdd63e56eef4a924965f340` |
| B: reviewed candidate | `27593aa394d74f6e135b5c9fb6766e4b118ffb07` |

Use the hashes for a reproduction. If `prod` has advanced, record the new pair and start a
fresh comparison. **Do not deploy `bb45a262`**: its worker can sleep through shutdown because
the stop flag changes separately from the atomic value being waited on. The fix is in `27593aa3`.

## Change map and invariants

- **`83318147`, Linux direct I/O** ([source](../../src/platform/direct_file.cpp)).
  Separate sequence rings dispatch reads and return completions. A successful submission
  holds one of 4,096 outstanding reservations until collection. A full queue returns an error.
  PLE allows up to 1,024 in flight; expert file reads use 32. Wake packets have independent
  capacity. A consumer can release its ring slot out of order, so a wrapping producer must
  wait for that specific slot before writing it. Close cuts off admission, releases waiters,
  drains accepted work and joins workers before resetting storage. Windows retains its existing path.
- **`f3a48916`, PLE** ([source](../../src/ngram/ple_reader.cpp)). Small read plans and up to four
  uses per page stay inline. Each pooled ticket has its own completion flag and condition variable.
  The worker accounts for every page, including cancellations and split rows. Exactly one collector
  consumes the ticket. A concurrent collector must finish before the state can be recycled.
  The reader mutex still protects cache and ticket bookkeeping. Keep output buffers alive through
  collection or shutdown and join callers before destroying the reader.
- **`27593aa3`, handoff and scratch** ([rounds](../../src/program/serve/batch_round.cpp),
  [mailbox](../../src/program/serve/split_pipe_mailbox.hpp), [gate](../../src/models/qwen4exp/serve/pipe_gate.hpp)).
  One serving thread owns the job; one worker publishes completion. Drain before stopping, join
  before freeing sessions. The gate publishes the final decrement before checking registered
  waiters. A timed-out gate stays broken. Normal batch rounds reuse thread-local vectors; nested
  rounds get private storage. Clear request and session pointers before their windows expire.
- **`27593aa3`, protocol** ([ingress](../../src/program/serve/protocol.cpp),
  [output](../../src/program/serve/slot_window.cpp)). All deque mutations, including selective
  `BSTOP` and `BYIELD` removal, update the atomic nonempty hint under the queue lock.
  Ready `BT` lines share a write in group order before drafting. Preserve `BP` before `BT`,
  skip prompt reads and previously emitted lines, and count the shared write once.

For a regression, compare A with `83318147` and `f3a48916` **only in isolated I/O tests**.
Both intermediate commits include the earlier shutdown bug. For engine-level isolation, apply
the I/O commits individually on a disposable branch from A, then test the reviewed serving
changes as a unit. Record actual tested hashes.

## Rebuild and test

Run in Bash from the repository root on Linux or WSL with Git, Ninja, CMake, GCC, CUDA and
cuBLAS headers/libraries. This builds Qwen4exp only. Keep both trees outside the live install.
The original system used CUDA 13.3 and the cuBLAS 13 package's `nvidia/cu13` directory.
If the toolkit lacks `cublasLt.h`, set `CU13` to that directory before running these commands.

```bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
if [[ -n ${CU13:-} ]]; then
  export CPATH="$CU13/include${CPATH:+:$CPATH}"
  export LD_LIBRARY_PATH="$CU13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
ROOT=$(mktemp -d)
echo "$ROOT"
for pair in A:6298d2eb B:27593aa3; do
  tree="$ROOT/${pair%:*}"
  rev=$(git rev-parse "${pair#*:}^{commit}")
  mkdir "$tree"
  echo "$rev" > "$tree/revision.txt"
  git archive "$rev" | tar -x -C "$tree"
  cmake -S "$tree" -B "$tree/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp \
    -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
  ninja -C "$tree/build" -j2 basalt basalt-bench direct_file_async_test \
    ple_reader_concurrency_test ple_reader_ram_test pipe_gate_test \
    split_pipe_teardown_order_test protocol_test protocol_lines_test between_requests_test
  ctest --test-dir "$tree/build" --output-on-failure --no-tests=error \
    -R '^(direct_file_async|ple_reader_concurrency|ple_reader_ram|pipe_gate|split_pipe_teardown_order|protocol|protocol_lines|between_requests)_test$'
  sha256sum "$tree"/bin/{basalt,basalt-bench} > "$tree/binaries.sha256"
done
```

For comparable CPU workloads, compile the **same A test source** against both implementations.
Run on the same filesystem; record whether direct I/O or buffered fallback was used.

```bash
for side in A B; do
  tree="$ROOT/$side"
  g++ -std=c++20 -O3 -pthread -I"$tree/include" \
    "$ROOT/A/tests/ngram/ple_reader_concurrency_test.cpp" \
    "$tree/src/ngram/ple_reader.cpp" "$tree/src/platform/direct_file.cpp" \
    "$tree/build/libplatform.a" -o "$tree/ple-fixed"
done
for run in A B B2 A2; do
  timeout 120 "$ROOT/${run:0:1}/ple-fixed" | tee "$ROOT/$run.cpu.log"
done
```

## Repeat the GPU comparison

1. Reserve a fresh maintenance window. Use an external controller that can run while the model
   is offline. Record the active model, drain the gateway and native requests, and stop through
   the owning runtime controller. Keep a WSL client open throughout. Arrange restoration on
   failure as well as success. Do not force-cancel work or replace the installed binary.
2. Use the same physical GPU, pack and profile throughout. Check for other compute or graphics
   workloads. Record utilization, free memory, clocks, temperature and power **throughout** each
   run. Reject interference or power changes. Keep the fixture order and one cold process per run.
3. In the same Bash session, set `PACK` to the absolute path of
   `Qwen4-35B-A3B-Unbound-NVFP4.basalt`. The profile ranks experts; `--expert-cache` sets
   capacity. If 10,240 slots cannot fit, stop and establish a new matched baseline.

```bash
: "${PACK:?set PACK to the Unbound pack}"
profile="$ROOT/A/data/profiles/qwen4exp-40x256.prof"
cmp "$profile" "$ROOT/B/data/profiles/qwen4exp-40x256.prof"
sha256sum "$profile" "$PACK" > "$ROOT/inputs.sha256"
for run in A B B2 A2; do
  tree="$ROOT/${run:0:1}"
  out="$ROOT/run-$run"
  mkdir "$out"
  nvidia-smi -i 0 --query-gpu=power.limit,memory.free,utilization.gpu \
    --format=csv > "$out/before.csv"
  (cd "$tree" && bin/basalt-bench --engine "$tree/bin/basalt" --model "$PACK" \
    --gpu 0 --expert-profile "$profile" --expert-cache 10240 --kv nvfp4 \
    --ple-io direct --prefill 512 --drafter dflash2 --spec 8 --seed 42 \
    -o json --logs "$out" > "$out/results.json" 2> "$out/stderr.log")
done
```

4. Verify each JSON reports 600 W, `expert_slots_primary=10240`, `spill_experts=0`, matching
   fixture counts and settings. Preserve the JSON, engine and draft logs, telemetry and hashes.
   Restore the original service through its controller, reload the prior model and verify health
   plus a completion through the gateway.
5. Before merging, reproduce any gain across independent ABBA blocks, compare decode window
   time and passes/s alongside prefill, and check greedy token identity. Run a fixed request mix
   at 1, 2 and 3 concurrent slots with the same prompts, reporting time to first token and
   inter-token p50/p99, CPU time, context switches, PLE wait and submit times. Exercise shutdown
   on a two-card split separately. A single-slot run cannot validate the multi-slot or split paths.
   Follow the [benchmark and quality rules](../../CONTRIBUTING.md) for publication.
