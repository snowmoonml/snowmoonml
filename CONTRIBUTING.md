# Contributing to Snowmoon ML

## Build and run locally

Use Git, GNU Make, and a C compiler on a 64-bit macOS or Linux host.
From the checkout, build the pinned LuaJIT and run the CPU quickstart.

```sh
make quickstart
```

Follow the [CLI install instructions](README.md#install) to run other
scripts with `snowmoon run`. LuaRocks is also required for the packaging
checks below.

## Run the tests

```sh
make test
```

Run `make test-cuda` on a supported NVIDIA GPU for CUDA changes. Run
`make fuzz` for seeded comparisons with Lua references and record the seed
when reporting a failure. See the [test workloads](docs/guide.md#test-workloads)
for seed replay, allocator checks, and performance baselines.

Mirror library paths in focused tests, for example
[`snowmoon/nn/linear.lua`](snowmoon/nn/linear.lua) and
[`tests/nn/linear_test.lua`](tests/nn/linear_test.lua). Include known-value
and gradient checks when adding primitives. For performance changes,
share before-and-after measurements for the same workload, device, and
precision.

## Project layout

- [`snowmoon/`](snowmoon/) contains the tensor library, autograd, layers,
  optimizers, and CPU and CUDA backends.
- [`bin/snowmoon`](bin/snowmoon) is the user-facing launcher.
- [`tests/`](tests/) contains correctness and integration checks.
- [`examples/`](examples/) contains training recipes and runnable demos.
- [`benchmarks/`](benchmarks/) contains profiling and comparison harnesses.

See [DESIGN.md](DESIGN.md) for the layer rules and public API boundaries.

## Build and test a local package

With LuaRocks installed, run `make rock` to build the local binary rock.
Use `make test-rock` to install it into an empty LuaRocks tree and run the
quickstart from outside the checkout. See the
[packaging and release checks](docs/guide.md#tensor-api-and-local-packaging)
for CUDA verification and release rehearsals.
