# Speech Commands project replay

This workflow trains the keyword spotter for 3,072 updates on Speech Commands
v0.02. It repeats training with a fresh-process restart at update 1,536 and
compares the complete training checkpoint and all official test logits byte
for byte. A separate CPU process loads the resumed checkpoint and compares
predictions across all 4,890 clips. It also recomputes eight original WAVs and
checks their predictions against the cache. Qualification requires 88.2%
top-1 accuracy and the logit and label parity bounds checked by `project.lua`.

Run from the engine checkout with a Modal image that provides the pinned
LuaJIT build, `curl`, and the CUDA runtime. Dataset preparation runs on a CPU
sandbox and returns a new image ID. Save the ID for the GPU check.

```sh
node examples/modal_cuda.cjs --prepare-kws "$KWS_PARENT_IMAGE"
node examples/modal_cuda.cjs --run-kws-project "$KWS_RELEASE_IMAGE"
```

The launcher prints the output directory under `build/release-checks/`.
It contains `restart.chk`, `kws.chk`, `kws-test-logits.f32`, its JSON sidecar,
and `kws-replay.tar.gz`. Extract the replay archive to get `predictions.tsv`
and `clips/`. Replay checks the checkpoint step and model identity, feature
identity, class order, clip count, and logits payload fingerprint. It also
verifies the cache against the official test WAV contents. Earlier feature
cache formats require rebuilding before generating current replay artifacts.

With a local copy of the dataset, set `SNOWMOON_OPENBLAS` to a compatible
OpenBLAS library to accelerate the same CPU replay. Run `make kws-features`
then run the following from the engine checkout.

```sh
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
mkdir -p "$PROJECT_DIR/clips"
"$runner" benchmarks/kws/project.lua build/speech-commands "$PROJECT_DIR"
```
Use that directory as the workspace for `examples/speech-commands.ipynb` from
the Snowmoon Notebook checkout. The notebook loads the checkpoint, recomputes
predictions from the WAVs, and lets you play the three misclassified clips.

## Run inference with the installed engine

Extract `kws-replay.tar.gz` to a replay directory, then build the standalone
demo with the matching `kws.chk`.

```sh
sh benchmarks/kws/bundle.sh "$PROJECT_DIR/kws.chk" "$REPLAY_DIR" kws-demo.tar.gz
mkdir kws-demo
tar -xzf kws-demo.tar.gz -C kws-demo
cd kws-demo
snowmoon run examples/kws/predict.lua kws.chk clips/*.wav
```

The command prints one JSON record per WAV with the predicted label,
confidence, and checkpoint update. Compare predictions with the third
column of `predictions.tsv`. The second column records the true label.
The bundle includes attribution for the selected clips. [Speech Commands dataset](https://research.google/blog/launching-the-speech-commands-dataset/)

To replay the bundle during package qualification, set
`SNOWMOON_RELEASE_KWS_BUNDLE` to its absolute path and
`SNOWMOON_RELEASE_KWS_BUNDLE_SHA256` to the expected digest. The installed
CPU launcher compares every WAV's predicted label and confidence with the
archived prediction table and verifies that all predictions use the same
checkpoint step.

## Batch 41 L4 release rehearsal

The uninterrupted and restarted runs both reached **89.00% top-1 accuracy**
(4,352 of 4,890) after 3,072 updates. Restarting at update 1,536 produced a
byte-identical training checkpoint and test logits. CPU replay had zero label
disagreements, a maximum absolute logit error of `1.53e-5`, and relative L2
error of `2.95e-7`. All eight raw WAVs reproduced their cached predictions.

The L4 run used driver `620.70.10` and prepared image
`im-01MAST4G6Z0WBAB2CDK30EVK9K`. The archive and logs are in
`/path/to/workspace/projects/snowmoon-stage-next-ten-batch41/`.

## Earlier L4 project result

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
