# Frozen LibriSpeech training step

Replay one update of the existing convolutional speech model from a fixed set of
log-mel features, weights, and AdamW moments. The batch has four real utterances,
unequal encoded lengths, and repeated adjacent labels. The check uses LuaJIT.

## Reproduce the check

Start with the `train-1h.cache` and `asr-1h.weights` artifacts from the
[LibriSpeech example](../../docs/guide.md#train-and-evaluate-speech-recognition).
Run these commands from the repository root.

```sh
make luajit
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
fixtures=build/release-checks/asr-frozen
mkdir -p "$fixtures"
"$runner" benchmarks/asr/frozen_step.lua capture \
  build/librispeech/train-1h.cache "$fixtures" build/librispeech/asr-1h.weights
"$runner" benchmarks/asr/frozen_step.lua verify "$fixtures" cpu
```

Capture uses the first seeded batch to initialize AdamW moments from the supplied
weights, then saves the second batch alongside that training state. The supplied
weights file contains parameters only. Keep `batch.cache` and `initial.chk`
together when repeating a measurement. On a CUDA machine, run `verify` with
`cuda` to compare both devices in the same process. To use the existing Modal
profile, set `image_id` to the prepared CUDA image ID and run this command.

```sh
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixtures"
```

## What passed

### WAV and log-mel features

Use the same LibriSpeech utterance from `batch.cache` and an FFmpeg decode of
its original FLAC as the independent PCM reference. The Lua signal reference
uses a direct Fourier transform, explicit mel triangle edges, and centered
variance for normalization. Run this after capturing `batch.cache`.

```sh
source=build/librispeech/librispeech_finetuning/1h/0/other/4262/14486/4262-14486-0000.flac
wav="$fixtures/4262-14486-0000.wav"
pcm="$fixtures/4262-14486-0000.pcm"
ffmpeg -nostdin -v error -i "$source" -map 0:a:0 -c:a pcm_s16le "$wav"
ffmpeg -nostdin -v error -i "$source" -map 0:a:0 -c:a pcm_s16le -f s16le "$pcm"
"$runner" benchmarks/asr/verify_features.lua "$wav" "$pcm" "$fixtures/batch.cache" 4262-14486-0000
```

All 166,400 samples matched exactly at 16 kHz. Both implementations and the
cache returned 1,038 frames of 40 bands. Maximum absolute error was `2.34e-12`
for raw log-mel values and `1.19e-7` for normalized float32 values in the cache.
An in-memory substitution that changed one feature by `0.01` failed at that
feature. Logs are `asr-wav-reference.log` and `asr-wav-fault.log` under
`build/release-checks/` for this run.

### Encoder forward pass

The reference computes the convolution directly from the input frames, then
evaluates the ReLUs, residual additions, and classifier with Lua numbers. It
reads the same checkpoint parameters as the model via the scalar tensor API.
The comparison checks all five stages before CTC, including padded positions,
with an exact shape and encoded-length check, maximum absolute error at most
`3e-4`, and relative L2 error at most `1e-5` at each stage.

| Stage | Lua CPU relative L2 | OpenBLAS relative L2 |
| --- | ---: | ---: |
| Stride-2 convolution | `3.62e-8` | `3.09e-7` |
| Stem ReLU | `3.65e-8` | `3.27e-7` |
| First residual block | `5.36e-8` | `3.76e-7` |
| Second residual block | `5.95e-8` | `3.43e-7` |
| Classifier logits | `6.58e-8` | `3.20e-7` |

An in-memory test substitution changed the first residual addition to
subtraction. The convolution and its ReLU still passed, and the check stopped
at the first residual block. Logs for both backends and the substitution are
`asr-encoder-lua.log`, `asr-encoder-openblas.log`, and `asr-encoder-fault.log`
under `build/release-checks/` for this run.

### CTC and optimizer replay

| Check | Result |
| --- | --- |
| CTC loss vs. independent probability-space Lua reference on local CPU | Absolute error `9.38e-8` |
| CTC logit gradients vs. reference on local CPU | Maximum absolute error `9.09e-13` |
| CTC logit gradients for padded frames | Exactly zero for all 44 padded frames |
| Loss on the frozen batch, CPU and A10G | `3.614709854` on both |
| End-to-end encoder logits and input gradients, CPU vs. A10G | Relative L2 error `1.78e-7` and `5.25e-7` |
| Largest CPU vs. A10G error over eight parameter updates | Relative L2 error `3.06e-6` |
| Largest CPU vs. A10G error across both AdamW moments | Relative L2 error `4.43e-7` |

The local run used OpenBLAS. The Modal run used the CPU backend available in
the prepared image for its CPU comparison, disabled TF32 for CUDA, and stopped
the sandbox after the check. Logs are `asr-frozen-cpu.log` and
`asr-frozen-a10g.log` under `build/release-checks/` for this run.

CTC currently transfers CUDA logits to the host for the loss and backward
calculation. The prior CUDA replay covers that transfer and the device's
encoder, autograd, and AdamW. The new encoder comparison was run on the CPU.
It starts at cached features and checks forward values. The separate WAV check
covers feature extraction on one utterance. Measuring held-out CER requires a
matched learning-curve run.

## Findings from other frameworks and playbooks

| Source | What to apply in Snowmoon |
| --- | --- |
| CTC paper and PyTorch | Match the mathematical contract before comparing numbers. Snowmoon takes batch-first raw logits and one-based labels. PyTorch CTC takes time-first log probabilities, and its mean reduction divides each example by its target length before averaging. Keep adjacent repeats and unequal lengths in test cases. [Original CTC paper](https://www.cs.toronto.edu/~graves/icml_2006.pdf), [PyTorch CTC API](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) |
| Optax and NVIDIA NeMo | Retain per-utterance loss, true output lengths, and the padding mask when diagnosing failures. Optax exposes per-example losses. NeMo passes encoded lengths from the model into the loss and separately measures WER. [Optax CTC](https://optax.readthedocs.io/en/latest/api/generated/optax.losses.ctc_loss_with_forward_probs.html), [NeMo CTC model](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/models/ctc_models.py) |
| Icefall and NeMo's data pipeline | Keep a long, padding-heavy batch for stress tests alongside the ordinary replay. Independently check waveform normalization, feature parameters, and the pre-padding frame count. Icefall also saves sampler state for restart. [Icefall Zipformer training](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/train.py), [NeMo audio preprocessing](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/data/audio_to_text_dali.py) |
| JAX Training Cookbook and FlashAttention | Treat parameters, optimizer state, and the step counter as explicit inputs to a replay. Compare forward and backward outputs against an independent implementation. FlashAttention tests how far the fused kernel deviates from a higher precision reference alongside a baseline's error. [JAX Training Cookbook](https://docs.jax.dev/en/latest/the-training-cookbook.html), [FlashAttention tests](https://github.com/Dao-AILab/flash-attention/blob/main/tests/test_flash_attn.py) |
| Smol and Ultra-Scale playbooks | Use short controlled runs to decide which longer experiment is worth running. For a GPU optimization, profile the real step and check that the winning kernel reduces synchronized whole-step time on the same workload. [Smol ablation playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook), [Ultra-Scale configuration guide](https://nanotron-ultrascale-playbook.static.hf.space/index.html#finding_the_best_training_configuration) |
| Libri-Light and MLPerf | A quality or speed claim needs a matched recipe and a stated target. The published Libri-Light TDS baseline uses a much larger model and a language model for decoding. For a framework comparison, match the data, model, initialization, optimizer, and decoder, then measure time to the same quality. [Libri-Light TDS baseline](https://github.com/facebookresearch/libri-light/blob/main/baselines/TDS/README.md), [MLPerf Training rules](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc) |

If profiling later shows that host CTC and its transfers dominate step time,
[Warp-CTC](https://github.com/baidu-research/warp-ctc) offers a standalone C API
for a targeted comparison. Its layout, blank index, lengths, and loss reduction
need to be matched to Snowmoon first.

## Held-out transcription review

Run the full `test-clean` feature cache through the saved checkpoint. The
review samples five utterances across the duration distribution, decodes their
original FLACs to WAV with FFmpeg, and recomputes log-mel features for each
clip. It checks the features, encoder lengths, logits, decoded text, and blank
counts against the batch evaluation. These commands run in the engine checkout.

```sh
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
project=build/release-checks/asr-transcription-project
mkdir -p "$project/clips"
cp build/librispeech/asr-1h.weights "$project/asr.weights"
"$runner" benchmarks/asr/project.lua build/librispeech/test-clean.cache \
  "$PWD/build/librispeech/LibriSpeech/test-clean" "$project"
```

Open `examples/librispeech-transcription.ipynb` from the Notebook checkout in
this workspace. The review uses `asr.weights`, `transcripts.tsv`, and `clips/`.

The 2,620-utterance run recorded 99.94% WER and 88.12% CER. No utterance was
all blank, and 23.76% of frames were blank. Decoded text averaged 14.50
characters against 107.45 in the references. Each of the five WAV replays
matched the batch features, logits, and transcripts exactly. The review
confirms that short, repetitive transcripts also occur when starting from
raw audio.

The evaluator now obtains blank counts from the same CTC pass that produces
greedy token sequences. On this machine with single-threaded OpenBLAS, one
complete `make asr-evaluate` run took 49 seconds before the change and 15
seconds after it. The transcript previews and all evaluation metrics agreed.
Logs are `asr-project-baseline.log`, `asr-project-optimized.log`, and
`asr-transcription-project.log` in `build/release-checks/`.

### Batch size and padding

Compare each utterance against its result at batch size eight, including the
complete valid logits, encoded length, decoded text, and blank-frame count.
On the official test set, sizes one, eight, and sixteen yielded identical
results for all 2,620 utterances, with 0, 5,307, and 12,267 padded output frames.

```sh
"$runner" benchmarks/asr/batch_invariance.lua build/librispeech/test-clean.cache \
  build/librispeech/asr-1h.weights cpu
```

The ASR model now masks features outside each supplied length before its
first convolution. On the frozen training batch, the test replaces the padded
features with nonzero values and compares a single update from the same AdamW
state at splits `1+3`, `2+2`, and `1+1+1+1`. It checks loss, feature and parameter
gradients, parameter deltas, and both moments. Padded feature gradients must be
exactly zero.

```sh
"$runner" benchmarks/asr/frozen_step.lua batch-split "$fixtures" cpu
node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixtures" batch-split
```

The largest parameter-update difference was `1.49e-8` with the CPU Lua kernels
and `4.17e-7` on the A10G. This check uses the existing CPU CTC implementation
on CUDA inputs. Logs are `asr-batch-invariance-masked-cpu.log`,
`asr-microbatch-cpu.log`, and `asr-microbatch-a10g.log` in `build/release-checks/`.

In sequential runs with one OpenBLAS thread, full evaluation took 40 seconds
with the padding mask using the contiguous CPU `where` path and 41 seconds
with the mask bypassed. Transcript previews and aggregate metrics matched.

### Encoder backward pass

Use the same frozen batch to check how an independently calculated CTC logit
gradient propagates through the encoder. The reference perturbs the inputs or
one parameter tensor in both directions, runs the plain-Lua encoder in
float64, and projects each result onto the fixed CTC gradient. The central
difference checks one direction per tensor against Snowmoon's autograd.

```sh
"$runner" benchmarks/asr/frozen_step.lua encoder-gradients "$fixtures"
```

All nine directions passed on the Lua CPU and OpenBLAS paths. The largest
relative error was `6.52e-5` for the stem weights. An in-memory substitution
that reduced only the stem weight gradient by 1% failed at that tensor. Logs
are `asr-encoder-gradients-lua.log`, `asr-encoder-gradients.log`, and
`asr-encoder-gradients-fault.log`.

## Matched LibTorch training

This CPU replay compares the same convolutional encoder, residual layers, CTC
reduction, and AdamW recipe using Snowmoon and LibTorch. Both receive the same
float32 features, initial weights, and shuffled batches. The resumed run also
loads the same optimizer moments, step counters, and next batch. Both use the
same greedy decoder and speaker-disjoint evaluation. The LibTorch reference
uses native C++ convolution, autograd, CTC, and AdamW. Snowmoon's one-based
labels are converted to zero-based labels at the reference boundary.

With an unpacked [LibTorch CPU SDK](https://docs.pytorch.org/cppdocs/installing.html),
set `LIBTORCH` to its absolute path and run from the engine checkout. The
recorded runs used LibTorch 2.9.1 on macOS arm64 and one OpenBLAS thread for
Snowmoon. Set `SNOWMOON_OPENBLAS` to the local OpenBLAS library to reproduce that
setup.

```sh
make luajit
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
run=build/release-checks/asr-matched-training
mkdir -p "$run"
c++ -std=c++17 -O2 -shared -fPIC \
  -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  benchmarks/asr/libtorch.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -lc10 -o "$run/asr-reference.so"
"$runner" benchmarks/asr/split.lua build/librispeech/train-1h.cache \
  "$run/train.cache" "$run/dev.cache"
OPENBLAS_NUM_THREADS=1 "$runner" benchmarks/asr/compare_training.lua \
  "$PWD/$run/asr-reference.so" "$run/train.cache" "$run/dev.cache" "$run/asr-training.tsv" 32
```

To run the resumed comparison, train to step 512 on the same split using
`make asr-train ASR_STEPS=512 ASR_TRAIN_CACHE="$run/train.cache" ASR_CHECKPOINT="$run/step-512.checkpoint"`.
Append that checkpoint path to `compare_training.lua`. The recorded split used
225 training utterances from 19 speakers and 61 development utterances from
five different speakers. The official `test-clean` split was reserved.

| 32-update replay | Final validation CTC, Snowmoon / LibTorch | Final validation CER, Snowmoon / LibTorch | Largest training CTC gap |
| --- | ---: | ---: | ---: |
| Fresh | 4.43217 / 4.42808 | 86.56% / 86.31% | 0.00651 |
| Resumed at step 512 | 4.18015 / 4.18091 | 87.12% / 87.01% | 0.00197 |

The fresh run's validation CTC fell from 8.542 and its CER improved at first,
then rose from about 78% at step 24 to about 86% at step 32 on both engines.
From the resumed checkpoint, both finished with about 25 decoded characters
per utterance against a reference average of 170 and a blank share around 26%.
The quality failure reproduced in LibTorch on the same recipe. The maximum
absolute difference between individual logits grew during training, even as
loss and CER tracked closely. This is a short trajectory check.

Shifting the starting Snowmoon classifier bias by `0.1` for every class
triggered the initial logit comparison. A uniform shift preserves the CTC loss
and greedy output, so agreement in those metrics alone would miss the change.

### Blank score calibration on development speakers

The batch 43 probe holds the step-512 model fixed and runs one forward pass
per development batch. It subtracts 0, 0.5, 1, 2, or 4 from the blank logit
before greedy decoding. For each of the five development speakers, it
selects a penalty by WER on the other four and scores the held-out speaker.
The training speakers are disjoint from all five development speakers.

```sh
luajit benchmarks/asr/blank_penalty.lua \
  build/asr-development-baseline/train.cache \
  build/asr-development-baseline/dev.cache \
  build/asr-development-baseline/step-512.checkpoint
```

| Decoder | WER | CER |
| --- | ---: | ---: |
| Greedy baseline | 99.95% (1,957/1,958) | 85.79% |
| Penalty selected on the other speakers | 100.10% (1,960/1,958) | 85.37% |

A fixed penalty of 4 reduced CER to 78.50% while WER rose to 101.33%.
The held-out comparison supports retaining greedy decoding for this recipe.
The probe used 61 development utterances and reserved official test-clean.

If a comparison fails, the log identifies the update and metric or the exact
utterance, frame, and class for an initial logits mismatch. It prints a replay
command using the same LibTorch library, caches, and initial checkpoint. Change
the report and timing paths in that command if you want to keep the partial
reports from the first run.

Open `examples/librispeech-training.ipynb` from Snowmoon Notebook in a
workspace containing `asr-training.tsv` to review the paired measurements and
plots. The benchmark writes validation loss, WER, CER, decoded lengths, and
blank-frame percentages to the TSV every eight updates.

### Mixed-length training step and checkpoint replay

The four-utterance fixture contains repeated adjacent labels and unequal
encoded lengths. The check replaces the padded input features with large
nonzero values and compares CTC against the clean batch. It checks the
logits, CTC gradients, parameter gradients, and one AdamW update against
LibTorch. It also checks that every padded input feature and output logit
receives zero gradient. The optimizer comparison evaluates AdamW from the
same initial parameters and moments using each engine's measured gradients.

```sh
fixture=build/release-checks/asr-frozen
results=$(mktemp -d)
"$runner" benchmarks/asr/mixed_length.lua reference "$fixture" "$results/reference.chk" "$PWD/$run/asr-reference.so"
"$runner" benchmarks/asr/mixed_length.lua verify "$fixture" "$results/reference.chk" cpu
for phase in full first resumed; do
  "$runner" benchmarks/asr/mixed_length.lua "$phase" "$fixture" "$results" cpu > "$results/$phase.log" || exit
done
cmp "$results/first.chk" "$results/loaded.chk"
cmp "$results/full.chk" "$results/resumed.chk"
cmp "$results/full.log" "$results/resumed.log"
```

macOS CPU and an A10G with CUDA 12.6.3 matched the LibTorch 2.9.1 CPU
reference. The CTC loss differed by `4.77e-7`, the maximum logit-gradient
error was `4.98e-7`, and all 44 padded output frames had zero gradient on
both devices. The maximum AdamW residual after accounting for the parameter
gradients was `3.34e-8`. The A10G passed with both the host CTC fallback and
`SNOWMOON_CTC_CUDA=1`.

On each device, a fresh process restored the model, optimizer, and sampler
after three updates. The next five batches and losses matched uninterrupted
training, and the final checkpoints were byte-identical. The CUDA restart
used native CTC. The unit tests also cover mixed alignments with exactly
enough frames for repeated labels, an empty target, and extra NaN padding.

## CPU training step profile

Profile the frozen four-utterance batch with one OpenBLAS thread. Each trial
restores the same parameters and AdamW state before timing model forward,
CTC loss, backward, and the optimizer update. The timer separates the CTC
gradient calculation from the rest of backward. Checkpoint loading, data
loading, and the three warm-up trials are outside the reported times.

```sh
"$runner" benchmarks/asr/profile_step.lua "$fixtures" asr-step-after.tsv
```

The CTC kernel now limits its dynamic programming to states that can be
reached from the start and can still reach a valid ending. The bounds honor
the mandatory blank between repeated labels. The pruning keeps the log-space
arithmetic and loss reduction and also skips irrelevant states when computing
the backward probabilities. It keeps the original scratch matrix size.

| Stage | Before median | After median | Time saved |
| --- | ---: | ---: | ---: |
| CTC forward | 45.98 ms | 36.87 ms | 19.8% |
| CTC backward | 94.49 ms | 74.02 ms | 21.7% |
| CTC total | 140.41 ms | 110.36 ms | 21.4% |
| Whole step | 289.52 ms | 266.63 ms | 7.9% |

The measurement alternated baseline, updated, updated, baseline across four
fresh processes, with 18 timed trials per version. Whole-step timings varied
more than CTC timings. The loss was `3.614709854` on every trial. In 512 seeded
cases, float32 losses and gradients exactly matched the unpruned implementation,
including empty targets, repeated labels, padded frames, and strided logits.
The resumed 32-update LibTorch comparison produced a byte-identical validation
TSV after the change.

The raw reports are `asr-step-before.tsv` and `asr-step-after.tsv` under
`build/release-checks/asr-step-profile/`. Open
`examples/librispeech-step-profile.ipynb` in a Notebook workspace containing
both reports to see the phase medians and per-trial timings.

### CPU masking and bias broadcasts

Pass an optional kernel report path to attribute the measured phases to CPU
operations. These measurements use the same frozen update and separately time
kernel bodies, so collection overhead is excluded from the main timing runs.

```sh
"$runner" benchmarks/asr/profile_step.lua "$fixtures" phases.tsv kernels.tsv
```

The bias path reads a contiguous trailing vector once per logical row without
recomputing the input offsets for each element. It preserves operand order for
operations such as subtraction. The `where` path accepts either scalar branch
with a contiguous tensor branch. Its backward rule computes only gradients
for branches that the graph tracks. In the encoder backward pass, that removed
three of six selector calls.

| Configuration | Encoder forward | Other backward | Whole step |
| --- | ---: | ---: | ---: |
| Baseline after CTC pruning | 91.79 ms | 58.76 ms | 265.40 ms |
| Masking only | 67.01 ms | 26.17 ms | 204.91 ms |
| Bias only | 45.21 ms | 65.65 ms | 231.39 ms |
| Combined | 9.49 ms | 15.88 ms | 129.51 ms |

Each configuration used 18 timed trials with one OpenBLAS thread. Whole-step
latency on this batch fell by 51.2%. The resumed LibTorch comparison reproduced
its previous validation report byte for byte. The frozen update passed on CPU
and A10G, including both AdamW moments. The A10G run measured correctness.

The phase and kernel reports are under `build/release-checks/asr-cpu-kernels/`.
Open the profile notebook with `asr-step-before.tsv`, `asr-step-after.tsv`,
`where.tsv`, and `bias.tsv` to view the configurations side by side.

### Save CTC derivatives for backward

A tracked CTC loss computes the logit derivatives while its forward alignment
tables are still available. It saves one float64 value per valid logit and
releases the alignment tables as scratch. Backward applies the caller's seed
and the same per-utterance normalization, then writes the float32 gradient.
The saved values are reusable when a caller repeats backward with another
seed. Evaluation continues to use the loss-only path.

| Stage | Recomputed | Saved derivative |
| --- | ---: | ---: |
| CTC forward | 36.69 ms | 70.66 ms |
| CTC backward | 73.90 ms | 0.05 ms |
| CTC total | 110.63 ms | 70.72 ms |
| Whole step | 152.89 ms | 103.96 ms |

The medians use 18 trials per version from four alternating processes on the
same frozen batch and OpenBLAS setup. Median latency fell by 36.1% for CTC and
32.0% for the whole step. The four recordings have 2,168 valid encoded frames
and 29 output classes, so the live loss retains 502,976 bytes, about 491 KiB.
A lifetime check verified that dropping the loss releases that storage across
48 repetitions. The prior backend and the saved-derivative backend produced
the same float32 results for 512 tracked losses, 512 evaluation losses, and
1,024 seeded gradients.

The paired profile TSVs and checks are under
`build/release-checks/asr-ctc-derivatives/`. Use the step profile notebook to
compare CTC total and whole-step time alongside the phase breakdown.

### Matched CPU throughput on changing batches

To time the matched training run, append the timing TSV path after the
checkpoint path. Use an empty checkpoint argument for a fresh run.

```sh
OPENBLAS_NUM_THREADS=1 "$runner" benchmarks/asr/compare_training.lua \
  "$PWD/$run/asr-reference.so" "$run/train.cache" "$run/dev.cache" \
  "$run/asr-training.tsv" 32 "$run/step-512.checkpoint" "$run/asr-update-times.tsv"
```

Each update times zeroing gradients, forward, CTC, backward, and AdamW. The
LibTorch timer also includes conversion of labels and lengths to its input
format. Feature loading and validation are outside both timers. Snowmoon and
LibTorch alternate which engine runs first. Both use one thread. The summary
excludes the first four updates from each run and reports aggregate throughput
in valid encoded frames per second.

| CPU implementation | Snowmoon median | LibTorch median | Snowmoon frames/s | LibTorch frames/s |
| --- | ---: | ---: | ---: | ---: |
| Existing recurrence | 358.89 ms | 123.37 ms | 15,790 | 46,091 |
| Reused backward emissions | 358.07 ms | 124.17 ms | 15,774 | 46,905 |

Each row pools 56 measured updates across two 32-update replays of the same
checkpoint. The two implementations ran in baseline, experimental, experimental,
baseline order. Reusing each state's emitted probability improved frozen-batch
CTC time from 83.04 to 66.41 ms. On changing batches the results overlapped and
aggregate throughput was effectively equal. The experiment was reverted. All
validation TSVs matched byte for byte.

Open `examples/librispeech-training.ipynb` with `asr-training.tsv` and
`asr-update-times.tsv`. Add `asr-update-times-repeat.tsv` for the same batches
to pool two runs. Reports for this comparison are under
`build/release-checks/asr-cpu-throughput/`.

### Opt-in native C alignment

Build the optional library locally. Point `SNOWMOON_CTC_LIB` at the result
when running the matched benchmark or the ordinary speech training command.
Feature handling, logit validation and normalization, allocation, gradient
scaling, and optimizer updates still run through the LuaJIT engine. The shared
library receives validated log probabilities and caller-owned host buffers.

```sh
make ctc-native
SNOWMOON_CTC_LIB="$PWD/build/libsnowmoon_ctc.so" OPENBLAS_NUM_THREADS=1 \
  "$runner" benchmarks/asr/compare_training.lua \
  "$PWD/$run/asr-reference.so" "$run/train.cache" "$run/dev.cache" \
  "$run/asr-training.tsv" 32 "$run/step-512.checkpoint" "$run/asr-update-times-native.tsv"
```

| CTC implementation | Snowmoon median | LibTorch median | Snowmoon frames/s | LibTorch frames/s |
| --- | ---: | ---: | ---: | ---: |
| Lua | 374.26 ms | 123.31 ms | 15,292 | 46,260 |
| Native C | 195.72 ms | 123.39 ms | 28,150 | 46,533 |

Each row pools 56 updates after warm-up from two matched runs, in Lua, native,
native, Lua order. On this CPU workload, the native aligner reduced median
Snowmoon update time by 47.7%. All four validation reports matched byte for
byte. The two implementations also agreed exactly on 512 tracked losses,
512 evaluation losses, and 1,024 seeded gradients. The native library built
on Linux in the prepared Modal image and passed the frozen A10G update.

To repeat the Linux and CUDA check with the existing image, run
`node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixtures" native`.

Results are under `build/release-checks/asr-ctc-native/`. For a combined
Notebook report, open `examples/librispeech-training.ipynb` in the `lua-1`
results workspace. It reads the two Lua timing files plus
`asr-update-times-native.tsv` and `asr-update-times-native-repeat.tsv`.

### CUDA update with parallel host CTC

The encoder and optimizer run on the GPU. CTC accepts host logits and returns
host gradients for the transfer back to CUDA. The profiler times the whole
update with a single end-of-step barrier and runs separate synchronized trials
for the phase breakdown. The host CTC column sums time inside the loss and
gradient kernels. It excludes CUDA transfers.

Capture eight real utterances from the development training split and use the
existing Modal image to profile the Lua aligner and the native aligner with
one and four workers. The sandbox requests four CPU cores for all variants.

```sh
fixture=build/release-checks/asr-gpu-profile/fixture
mkdir -p "$fixture"
"$runner" benchmarks/asr/frozen_step.lua capture "$run/train.cache" "$fixture" "$run/step-512.checkpoint" 8
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixture" profile
results=build/release-checks/asr-gpu-profile/a10g
"$runner" benchmarks/asr/summarize_cuda_profile.lua "$results" "$results/asr-cuda-profile.tsv"
```

The fixture contains 6,103 valid encoded frames. Each median uses 18 trials per
configuration. The timed update restores the same model and AdamW state, and
all three configurations reported the same loss, `3.286329985`.

| Host alignment | Whole step | Host CTC | Loss phase | Encoder forward | Other backward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lua | 238.63 ms | 230.84 ms | 230.92 ms | 0.90 ms | 1.53 ms |
| Native C, one worker | 153.50 ms | 150.09 ms | 150.36 ms | 0.97 ms | 1.39 ms |
| Native C, four workers | 46.94 ms | 44.52 ms | 44.73 ms | 0.89 ms | 1.30 ms |

With four workers, the measured step took 69.4% less time than the one-worker
native run. The workers process independent utterances, and Lua sums the
results in batch order. Each active worker needs scratch space for one
utterance's alignment. The 32-update LibTorch comparison with threaded CTC
produced the same validation report byte for byte. The A10G sandbox stopped
after saving the measurements.

Use `SNOWMOON_CTC_THREADS=4` with `SNOWMOON_CTC_LIB` to enable the four-worker
path. Open `examples/librispeech-cuda-profile.ipynb` in a workspace containing
`asr-cuda-profile.tsv` to review the synchronized phases and whole-step results.

### Opt-in CUDA CTC alignment

Set `SNOWMOON_CTC_CUDA=1` when running CUDA workloads to use the device aligner.
NVRTC compiles the kernel for the available GPU. The kernel advances a bounded
log-space trellis in float64. It assigns one block per utterance and divides
the work within each frame across threads. Logits and gradients stay on the
device. Target metadata and a scalar validation status cross the host boundary.

```sh
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixture" device-profile
results=build/release-checks/asr-device-ctc/a10g
"$runner" benchmarks/asr/summarize_cuda_profile.lua "$results" "$results/asr-cuda-profile.tsv" device
```

The two paths used the same eight utterances, weights, and AdamW state. Each
median uses 18 trials. Host measurements used four CTC workers. The update
time comes from trials without profiler barriers between phases.

| GPU | Host CTC step | CUDA CTC step | Host CTC loss phase | CUDA CTC loss phase |
| --- | ---: | ---: | ---: | ---: |
| A10G | 59.70 ms | 40.49 ms | 49.82 ms | 37.84 ms |
| T4 | 52.80 ms | 42.04 ms | 48.27 ms | 39.86 ms |

Both GPUs passed 128 seeded loss checks and 256 backward comparisons against
the float64 host reference. The largest absolute gradient error was `2.78e-16`.
The frozen replay checked encoder logits, input and parameter gradients,
parameter updates, and both AdamW moments. The T4 run verified the integrated
opt-in path. Its peak requested CUDA tensor bytes were 143,203,156 for the
host path and 101,327,812 for the device path across the profile process.
The numeric and speed results cover these short runs on the frozen batch.

Raw reports, logs, and the Notebook exports live under
`build/release-checks/asr-device-ctc/`. The CUDA profile notebook reads the
same `asr-cuda-profile.tsv` format for host-only and device comparisons.

### Matched CUDA replay on changing batches

Replay updates 513 through 544 of the development recipe with both CTC paths
on the same GPU. Each starts from the step-512 checkpoint and reads the same
cached batch before the next input is loaded. The replay alternates which
path runs first and waits for the GPU at each timing boundary. The time covers
the encoder, loss, backward, and optimizer update. It excludes data loading,
validation, and the first four updates from the timing summary.

```sh
fixture=build/release-checks/asr-cuda-replay/fixture
mkdir -p "$fixture"
cp "$run/train.cache" "$run/dev.cache" "$fixture/"
cp "$run/step-512.checkpoint" "$fixture/initial.chk"
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixture" device-replay
```

Repeat with `SNOWMOON_MODAL_GPU=T4` to verify both paths on that GPU. The
launcher prepares the archive before allocating the GPU, uses the existing
image, copies out the reports, and stops the sandbox.

| GPU | Four-worker host median | CUDA CTC median | Reduction | CUDA CTC faster |
| --- | ---: | ---: | ---: | ---: |
| A10G | 38.32 ms | 34.63 ms | 9.6% | 24 of 28 timed updates |
| T4 | 52.97 ms | 38.26 ms | 27.8% | 22 of 28 timed updates |

Batches contained 853 to 6,618 valid encoded frames. On each GPU the two paths
produced exactly the same training losses for all 32 updates. All 61 validation
transcripts and blank counts matched at each of five checkpoints. The maximum
differences in validation logits, model weights, parameter gradients, and
both AdamW moments were zero within each paired replay. The speed benefit
varied by batch, especially on smaller batches.

Open `examples/librispeech-cuda-replay.ipynb` from Snowmoon Notebook alongside
`asr-cuda-updates.tsv` and `asr-cuda-validation.tsv` under the card's results
directory in `build/release-checks/asr-cuda-replay/`.

### Split the forward and reverse CUDA trellises

`SNOWMOON_CTC_CUDA_SPLIT=1` enables a second alignment mode alongside
`SNOWMOON_CTC_CUDA=1`. Separate CUDA blocks compute the prefix and suffix
trellises from the same logits. A later kernel calculates posteriors across
frames, accumulating each class in the same state order. The split training
path holds a full reverse trellis as scratch. Evaluation uses the forward
pass without that workspace.

```sh
fixture=build/release-checks/asr-cuda-replay/fixture
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixture" split-replay
```

Each GPU ran both CUDA aligners twice against the same host control in
fused, split, split, fused order. The benchmark pools 56 measured updates per
path after warm-up. Both configurations replay the step-512 checkpoint and
same batches. Memory numbers are process peaks across the entire paired
replay, including both models and validation.

| GPU | Fused median | Split median | Latency reduction | Peak requested with fused / split | Peak reserved with fused / split |
| --- | ---: | ---: | ---: | ---: | ---: |
| A10G | 34.70 ms | 15.79 ms | 54.5% | 332.18 / 352.00 MiB | 992.94 / 1,080.81 MiB |
| T4 | 36.72 ms | 20.60 ms | 43.9% | 331.07 / 359.63 MiB | 993.00 / 1,087.39 MiB |

Each GPU passed 128 CTC loss cases and 256 seeded backward comparisons with
a maximum absolute gradient error of `2.78e-16`. The paired training losses
matched exactly, and all validation reports on each GPU were byte-identical.
Both sandboxes stopped after copying the reports locally.

Open `examples/librispeech-ctc-alignment.ipynb` from Snowmoon Notebook in the
GPU results directory under `build/release-checks/asr-ctc-split/` to compare
latency, throughput, and process memory across the four runs.

### Pack the reachable CUDA CTC states

`SNOWMOON_CTC_CUDA_PACKED=1` works with both CUDA alignment flags. Each frame
stores its reachable state range with two guard entries on each side. A row
offset identifies that range in both trellises. The guard entries let the
recurrence read neighboring states as the band moves by up to two positions.
Training falls back to dense rows when the guarded rows would fill at least
as much trellis space as the dense layout.

```sh
fixture=build/release-checks/asr-cuda-replay/fixture
SNOWMOON_MODAL_GPU=A10G node examples/modal_cuda.cjs --verify-asr "$image_id" "$fixture" packed-replay
```

The same 32-update replay tested dense, packed, packed, dense on each GPU.
The table pools 56 timed updates per path. Memory is the maximum across the
two repetitions for each path, including the host control model, the CUDA
model, and validation. Across the 32 batches, reachable states plus guards
and row offsets used 29.38% fewer bytes than two dense trellises.

| GPU | Median update, dense / packed | Encoded frames/s, dense / packed | Peak requested, dense / packed | Peak reserved, dense / packed |
| --- | ---: | ---: | ---: | ---: |
| A10G | 16.74 / 17.51 ms | 299,631 / 288,051 | 360.48 / 392.37 MiB | 1,088.31 / 997.85 MiB |
| T4 | 19.58 / 19.60 ms | 213,188 / 185,406 | 356.24 / 341.20 MiB | 1,083.85 / 997.31 MiB |

Packing remains opt-in. It lowered reserved memory on both GPUs. Requested
memory varied between repetitions, with A10G packed peaks of 392.37 and
339.79 MiB. A few slow updates reduced T4 throughput despite a nearly
unchanged median. At update 526, packed took 103.75 and 153.03 ms across the
two runs, and dense took 24.83 and 81.18 ms.

Both GPUs passed the 128 loss and 256 gradient comparisons. The maximum
absolute gradient error was `2.78e-16` against the CPU reference. Dense and
packed training losses matched exactly and produced byte-identical validation
reports at five checkpoints per GPU. Each checkpoint compared 61 transcripts.
Both sandboxes stopped after copying the reports.

Open `examples/librispeech-ctc-alignment.ipynb` from Snowmoon Notebook in the
GPU results directory under `build/release-checks/asr-ctc-packed/` to review
latency, throughput, process memory, and the per-update timing differences.
