# Snowmoon roadmap

Snowmoon 0.1.0 ships the documented eager tensor, autograd, layer, optimizer,
checkpoint, and launcher APIs. The first release targets macOS ARM64 and
Linux x86-64 CPU, CUDA FP32 on T4, CUDA FP32 and BF16 on L4, and two-GPU
NCCL restart and context-parallel verification on A10.

See the [architecture](DESIGN.md), [engine guide](docs/guide.md), and
[release notes](RELEASE_NOTES.md) for supported behavior and the tested
configurations. [Contributing](CONTRIBUTING.md) describes the test and
packaging workflow.

## Follow-up work

- Measure time to quality and peak memory on matched language-model and
  keyword-spotting runs.
- Improve LibriSpeech recognition quality while keeping the CTC comparison
  and deterministic restart tests.
- Evaluate long-context retrieval with matched supervised token budgets
  and a diverse held-out set.
- Extend distributed coverage after measuring single-node bottlenecks.
- Expand accelerator and model interoperability coverage as supported
  implementations and reproducible tests become available.
