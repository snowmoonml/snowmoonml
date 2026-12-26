# Speech Commands project replay

This workflow trains the existing keyword spotter for 3,072 updates and
evaluates the complete Speech Commands v0.02 official test split. The GPU run
saves inference weights and float32 logits in class and clip order. A fresh CPU
process loads those weights and compares logits and predictions across all
4,890 clips. It also recomputes features from eight original WAVs and checks
their predictions against the cache, including three model errors.

Run from the engine checkout with the dataset prepared and a Modal image
containing the feature cache.

```sh
make kws-features
node examples/modal_cuda.cjs --run-kws-project "$KWS_IMAGE"
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
project=build/release-checks/kws-project
mkdir -p "$project/clips"
"$runner" benchmarks/kws/project.lua build/speech-commands "$project"
```

Set `SNOWMOON_OPENBLAS` to a compatible OpenBLAS library to accelerate the CPU
replay. The project output contains `kws.chk`, `kws-test-logits.f32`,
`kws-test-logits.f32.json`, `predictions.tsv`, and `clips/`. The replay
requires the `.json` metadata to match the current model identity, test split,
feature-cache manifest identity, class count, and clip count before comparing
logits. Rebuild earlier feature-cache formats with `make kws-features` and
regenerate the logits metadata against the rebuilt cache. The current
manifest includes the generated feature bytes as part of its identity.
Use that directory as the workspace for `examples/speech-commands.ipynb` from
the Snowmoon Notebook checkout. The notebook loads the checkpoint, recomputes
predictions from the WAVs, and lets you play the three misclassified clips.

## L4 project result

The run evaluated all 4,890 test clips after 3,072 updates and reached
**88.49% top-1 accuracy** (4,327 correct). Training and evaluation took
25 seconds. The fresh CPU replay agreed with every CUDA label. The largest
absolute logit error was `1.53e-5`, and relative L2 error was `3.04e-7`.
All eight selected original WAVs reproduced their cached predictions.

The previous benchmark logged 88.69% for a separately trained checkpoint.
This comparison uses the 88.49% run’s saved weights on both devices. One of
the three reviewed errors was `go` classified as `no` with a 75.53% softmax
score. The other two were `down` and `left` classified as `_unknown_`.

The run reused prepared image `im-QuwtW6bqv5XUd0aRu2Z4Jv` and stopped the
sandbox after saving the artifacts. Logs are `kws-project-l4.log` and
`kws-project-parity.log` in `build/release-checks/`.
