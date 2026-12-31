# Snowmoon ML
<img width="1200" height="630" alt="snowmoon-ml-social-preview" src="https://github.com/user-attachments/assets/500b2f51-f98c-47e7-a577-44a4ba37cf6b" />

Snowmoon is a machine learning framework for LuaJIT with tensors, automatic
differentiation, neural network layers, and optimizers. It runs on CPU,
NVIDIA CUDA, and Apple Metal with a subset of FP32 training operations.

## Install

### Prebuilt release

Prebuilt releases are distributed on [GitHub Releases](https://github.com/snowmoonml/snowmoonml/releases).
Install Snowmoon on macOS ARM64 or Linux x86-64 without a compiler or LuaRocks.

```sh
curl -fsSL https://github.com/snowmoonml/snowmoonml/releases/latest/download/install.sh -o snowmoon-install.sh &&
  sh snowmoon-install.sh
```

Release notes, checksums, and known limits are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

### Build from source

```sh
git clone https://github.com/snowmoonml/snowmoonml.git
cd snowmoonml
make install
```

The source build checks for Git, GNU Make, a C compiler, and LuaRocks.
The prebuilt installer and `make install` put `snowmoon` under `~/.local/bin` by default.
Add that directory to `PATH` if needed and run `snowmoon doctor`.
See the [CUDA](docs/guide.md#cuda-verification) and
[Apple Metal](docs/guide.md#apple-metal) guides for GPU use.

### Install with LuaRocks

The [LuaRocks package](https://luarocks.org/modules/snowmoon/snowmoon) builds
from source with a C compiler and an existing LuaJIT 2.1 build with GC64.
Use the standard install command with LuaRocks configured for LuaJIT and
`luajit` on your `PATH`.

```sh
luarocks install snowmoon
snowmoon doctor
```

Add the LuaRocks tree's `bin` directory to `PATH` if needed. For a custom
LuaJIT installation, pass `--lua-dir="$LUAJIT_PREFIX" --lua-version=5.1`
before `install`, with `LUAJIT_PREFIX` pointing to the directory containing
`bin/luajit` and its headers. Set `SNOWMOON_LUAJIT` to the executable's
absolute path if it is outside `PATH` or if you installed the original
`0.1.0-1` rock from LuaRocks.org.

## Usage

Run the CPU training example from the checkout. It uses two data points
and needs no dataset download.

```sh
snowmoon run examples/quickstart.lua
```

```text
cpu | loss 0.693147 -> 0.021478 | 2/2 correct
```

Use the same API from a Lua script.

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

The [documentation site](https://docs.snowmoonml.com/) includes the Lua API
reference, training guides, and installation instructions. The
[engine guide](docs/guide.md) covers checkpoints and profiling.

## Notebook

[Snowmoon Notebook](https://notebook.snowmoonml.com/) is a separate browser
editor and LuaJIT kernel for Jupyter. See its
[installation instructions](https://github.com/snowmoonml/notebook#install).

## Development installation

See [CONTRIBUTING.md](CONTRIBUTING.md) for the source build, tests, and project
layout. [DESIGN.md](DESIGN.md) covers the architecture and milestones.

## License

Snowmoon is licensed under the [Apache License 2.0](LICENSE). The
[original BSD 3-Clause notice](LICENSE-BSD-3-Clause) is preserved from
the early notebook kernel. LuaJIT ships with its own copyright notice.
