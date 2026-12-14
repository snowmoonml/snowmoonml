# Snowmoon ML

Snowmoon is a machine learning framework for LuaJIT with tensors, automatic
differentiation, neural network layers, and optimizers for CPU and NVIDIA GPUs.

## Install

Run the installer from the checkout on 64-bit macOS or Linux.

```sh
sh scripts/install-from-source.sh
```

The installer checks Git, GNU Make, the C compiler, and LuaRocks before
building. If tools are missing, it shows how to install them. Add
`$HOME/.local/bin` to `PATH` if needed.

Use `make install` directly when GNU Make is available. Both commands
accept `PREFIX=/path/to/prefix`. For CUDA setup, see the
[engine guide](docs/guide.md#cuda-verification).

## Usage

Run the CPU training example from the checkout. It uses two data points
and needs no dataset download.

```sh
snowmoon run examples/quickstart.lua
```

```text
cpu | loss 0.693147 -> 0.021477 | 2/2 correct
```

Use the same API from a Lua script or notebook cell.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3}, nil, {requires_grad = true})
local loss = (x * x):sum()
loss:backward()
print(x.grad:get(3)) -- 6
```

Use `snowmoon help` to see the commands, `snowmoon --version` to check the
installed version, and `snowmoon doctor` to check CPU and CUDA readiness.
See the [command guide](docs/guide.md#command-conventions) for launcher flags
and JSON diagnostics.

## Training examples

| Example | From the checkout |
| --- | --- |
| MNIST classifier | `make mnist` |
| Tiny Shakespeare language model | `make tiny-gpt` prints training and validation loss as it runs. |
| Six-layer Shakespeare model with checkpoint resume | [Training and replay guide](docs/guide.md#train-the-shakespeare-char-recipe) |
| Speech Commands keyword spotting | `make kws-features` then `make kws` |
| LibriSpeech CTC speech recognition | [Training and evaluation guide](docs/guide.md#train-and-evaluate-speech-recognition) |

The [engine guide](docs/guide.md) covers the tensor API, checkpoints, and
profiling.

## Notebook

Install [Snowmoon Notebook](https://github.com/snowmoonml/notebook) to use
the browser editor or the LuaJIT kernel in Jupyter. Launch the browser
editor with `snowmoon notebook`.

## Development installation

See [CONTRIBUTING.md](CONTRIBUTING.md) for the source build, tests, and project
layout. [DESIGN.md](DESIGN.md) covers the architecture and milestones.

## License

Snowmoon uses the [BSD 3-Clause license](LICENSE).
