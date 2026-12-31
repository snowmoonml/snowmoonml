# Snowmoon tests

Run the suites from the repository root with the pinned LuaJIT.

| Scope | Command |
| --- | --- |
| CPU training and operator tests | `make test-ml` |
| Inference benchmark configuration, CPU only | `make test-inference-plan` |
| CUDA backend and model tests | `make test-cuda` |
| Focused CUDA BF16 inference checks | `make test-cuda-inference` |
| Apple Metal tests | `make test-metal` |

Operator and model tests live in [ops](ops/) and [nn](nn/).
Device-specific checks live in [backend](backend/), gradient checks
in [autograd](autograd/), and checkpoint coverage in
[checkpoint](checkpoint/). [benchmarks](benchmarks/) tests the runner
and its inputs.
Use [check.lua](check.lua) for assertions and [fixtures](fixtures/)
for shared test inputs. Some test modules return a function and take
the target device when invoked. The Makefile shows the invocation for
each suite.

The [inference benchmark suite](../benchmarks/inference/README.md)
uses the focused inference test before recording timings.
`make test-ml` also checks the benchmark plan parser on CPU.
