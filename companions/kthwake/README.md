# KthWake · Sliding-window threshold scheduler

Wake a waiting task when three tool results arrive within 20 ms. If results stop, clear the signal at the exact expiry time. KthWake turns these rolling-count rules into callbacks for an event loop.

Place one index between each ordered stream of arrivals and your dispatcher. Pass in a timestamp and a count. Read out the IDs of rules that changed, their new states, and the next idle deadline. A single host timer can serve all rules on that stream.

[Browser timeline](https://pgg-kthwake.tancurl3.chatgpt.site) · [Offline timeline](demo/index.html) · [Single C++17 header](include/kthwake.hpp) · [Python binding](#use-from-python) · [Benchmark results](EVIDENCE.md)

| Example time | Input to the index | Output for the three-in-20-ms rule |
| --- | --- | --- |
| 100 ms | Two results finish | Waiting |
| 105 ms | One more result finishes | Rule 0 turns on. The idle deadline is 120 ms. |
| 120 ms | Timer fires with zero arrivals | Rule 0 turns off. |

On a held-out Azure code-serving trace with 4,096 modeled individual-rate subscriptions, KthWake emitted 330,890 timestamped transitions in **37.1 ms**, against **75.0 ms** for the fastest of three native heap alternatives. A dedicated rank heap won the shared-rate and burst registries on the same trace.

## Run in a minute

**Try the rule offline.** Open [demo/index.html](demo/index.html) on GitHub, choose **Download raw file**, and open the saved HTML in your browser. The rule is active at 5 ms. Choose **Next callback** to see it clear at 20 ms. You can edit the arrival times and replay the trace.

[Run the three-in-20-ms rule in Compiler Explorer](https://godbolt.org/z/no6T73qfr). Edit the arrival count or the window and rerun the C++17 example to see the callback times.

**Run the Linux x86-64 CLI without a compiler.** This standalone build includes the stdin streaming fix from [source commit 35bb2cb](https://github.com/pgg898200-ship-it/chronosieve/tree/35bb2cbec1fdfe6e31addb85ce2d7b9e247b439e/companions/kthwake). It requires glibc 2.34 or newer and libstdc++ providing `GLIBCXX_3.4.32` and `CXXABI_1.3.13`. In a new directory, download, verify, and run the three-in-20-ms rule:

```sh
curl -fLO https://raw.githubusercontent.com/pgg898200-ship-it/chronosieve/0b6cac4a2a3262e7e912b0aeb6fae89b806d8a60/companions/kthwake/downloads/cli-35bb2cb/kthwake-linux-x86_64 &&
printf '%s  %s\n' d9c25b40778b512aa31dbd879cf38ec21662f294cb4d201844cfb75d561dc35a kthwake-linux-x86_64 | sha256sum -c - &&
chmod +x kthwake-linux-x86_64 &&
printf '3,20\n' > guards.csv &&
printf '100,2\n105,1\n' | ./kthwake-linux-x86_64 --idle guards.csv -
```

Rule 0 turns on at 105 ms and clears at 120 ms when the input closes. To rebuild the executable from the linked source, run `g++ -std=c++17 -O3 -DNDEBUG -s -Iinclude src/main.cpp -o kthwake-linux-x86_64` in `companions/kthwake`. The published build used Debian GCC 14.2.0-19.

**Run the native example.** With Make and a C++17 compiler, clone the release branch and run the bundled trace.

```sh
git clone --depth 1 --branch releases/kthwake-0.1.0 https://github.com/pgg898200-ship-it/chronosieve.git
cd chronosieve/companions/kthwake
make example
```

The example applies two arrivals at 100 ms and one at 105 ms. The three-in-20-ms rule turns on at 105 and turns off at 120. A separate five-ms activity rule stays on when the 105-ms batch replaces events expiring at that instant.

```sh
# GUARDS contains k,window. TICKS contains time,arrivals.
./build/kthwake --idle examples/guards.csv examples/ticks.csv
# {"t":100,"id":1,"active":true}
# {"t":105,"id":0,"active":true}
# {"t":110,"id":1,"active":false}
# {"t":120,"id":0,"active":false}
```

Omit `--idle` to compare snapshots only at supplied ticks. Pass `-` for the tick file to stream from standard input. Send a newline after each tick. The CLI flushes its changes before waiting for the next row, so a producer can read a response while keeping stdin open. A tick with no changes emits no row. In `--idle` mode, a later tick or end of input advances logical time during silence. The CLI writes JSONL, accepts integer CSV or whitespace-delimited inputs and reports malformed rows on stderr.

The Python [rolling budget example](examples/rolling_budget.py) shows how an ordered stream of weighted token charges crosses a rolling threshold and when it clears.

## Embed the header

Copy `include/kthwake.hpp`. There are no native dependencies beyond the C++17 standard library. A subscriber's ID is its zero-based position in the input.

```cpp
#include "kthwake.hpp"

kthwake::Index ix({{3, 20}, {1, 5}});
auto changed = [](std::uint32_t id, bool active) {
    // Queue the indicated agent's state change here.
    (void)id;
    (void)active;
};
ix.step(100, 2, changed);
ix.step(105, 1, changed);
auto next = ix.next_expiry();          // 110
if (next) ix.step(*next, 0, changed); // the five-ms rule turns off
```

## Use from Python

**CPython 3.12 on glibc Linux x86-64.** In a virtual environment, install the published wheel directly. Pip checks the release SHA-256. This command needs neither a compiler nor a repository checkout.

```sh
python -m pip install --no-index --no-deps 'https://raw.githubusercontent.com/pgg898200-ship-it/chronosieve/f6df7cdb54362fea22003a814ac83fcc7b179a8f/companions/kthwake/downloads/v0.1.0/kthwake-0.1.0-cp312-cp312-linux_x86_64.whl#sha256=2b30f8fad84d3a279d06991b377c5e44c04762201b3710f27720f29e290453f2'
```

The wheel uses the CPython 3.12 ABI. Its extension references glibc symbols through `GLIBC_2.14` and libstdc++ symbols through `GLIBCXX_3.4.29` and `CXXABI_1.3.13`. The release team verified the install on Debian 13 with glibc 2.41.

**Build from the release archive.** For CPython 3.13 or a different build target, use a C++17 compiler and the development headers matching your Python interpreter. A build error mentioning a missing `Python.h` means those headers must be installed or added to the compiler's include path. Install setuptools and wheel in the virtual environment before running:

```sh
python -m pip install --no-index --no-deps --no-build-isolation 'https://raw.githubusercontent.com/pgg898200-ship-it/chronosieve/f6df7cdb54362fea22003a814ac83fcc7b179a8f/companions/kthwake/downloads/v0.1.0/kthwake-0.1.0.tar.gz#sha256=61cbe6b242fd53b9aaf439dae7a8c80792a56513e6311c6efd6cb9e17be1e2cd'
```

To build from an existing source checkout, run `python -m pip install --no-build-isolation .` in `companions/kthwake`. Check the installed binding from any directory:

```python
from kthwake import Index
ix = Index([(3, 20), (1, 5)])
assert ix.step(100, 2) == [(1, True)]
assert ix.step(105, 1) == [(0, True)]
assert ix.next_expiry() == 110
assert ix.step(110) == [(1, False)]
assert ix.next_expiry() == 120
assert ix.step(120) == [(0, False)]
assert ix.next_expiry() is None
```

From a checkout, run `python examples/asyncio_scheduler.py` for the live example. It arms one timer per stream, reuses it while its deadline holds, and handles event-loop delays by emitting intervening transitions at their logical times. If a change callback raises an ordinary exception, the example reports the error, rule ID, state and logical timestamp to the asyncio exception handler. It continues delivering other changes and scheduling idle expiries. Each callback receives one attempt. The Python binding materializes tuples for the changed subscribers. The native benchmark measures C++ callbacks.

All five release files and their checksums are available from [the versioned download directory](https://github.com/pgg898200-ship-it/chronosieve/tree/f6df7cdb54362fea22003a814ac83fcc7b179a8f/companions/kthwake/downloads/v0.1.0). The [original 0.1.0 Linux x86-64 CLI](https://raw.githubusercontent.com/pgg898200-ship-it/chronosieve/f6df7cdb54362fea22003a814ac83fcc7b179a8f/companions/kthwake/downloads/v0.1.0/kthwake-linux-x86_64) has [published SHA-256 checksums](https://raw.githubusercontent.com/pgg898200-ship-it/chronosieve/f6df7cdb54362fea22003a814ac83fcc7b179a8f/companions/kthwake/downloads/v0.1.0/SHA256SUMS). It requires glibc ≥2.34 and libstdc++ with GLIBCXX_3.4.32. The source build uses the host toolchain.

## Time and delivery contract

- A rule `(k, W)` is true when at least `k` arrivals lie in `(t-W, t]`. Use any consistent integer time unit.
- `step(t, n, cb)` atomically adds `n` arrivals and evaluates all rules at that timestamp. A jump in time yields the net change since the prior evaluation. Combine simultaneous events into one batch when a single snapshot is required. Equal-time calls create distinct snapshots.
- For a complete logical timeline, apply each idle deadline strictly *before* the next arrival, then apply the arrival. An expiry equal to an arrival belongs to the same snapshot. Drain remaining deadlines if the stream ends.
- `next_expiry()` is the first representable tick at which a currently true guard falls if arrivals stop. It returns empty when no such tick exists. The maximum unsigned 64-bit tick is valid.
- Guard registration is static. Each index is single-threaded. Callbacks are synchronous and must not reenter the index. Group/order your output explicitly if consumers require a global ordering. Different guards can have identical rules.
- Positive `uint32_t` thresholds and positive `uint64_t` windows are supported, as are `uint64_t` arrival multiplicities. Timestamps must be nondecreasing. An upstream watermark is needed to order late network events.
- The index computes local state changes. Applications supply delivery, persistence, synchronization between shards and the clock.

## Reproduce

```sh
make test
python3 replay/prepare.py --out /tmp/kthwake-replay
python3 replay/verify.py ./build/kthwake /tmp/kthwake-replay
python3 replay/measure.py --inputs /tmp/kthwake-replay --out /tmp/kthwake-results.json
python3 bench/run.py --out /tmp/kthwake-synthetic.jsonl
```

Bundled inputs support offline replay. The benchmark verifies emitted transitions before timing; raw per-run measurements and unfavorable cases ship with the release. See [EVIDENCE.md](EVIDENCE.md) for the measured workload and boundaries and [PROGRAM.md](PROGRAM.md) for the research and adoption criteria.

## License

Apache-2.0. The bundled trace files carry their upstream attribution and licenses in `replay/`.
