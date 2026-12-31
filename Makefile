# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

LUAJIT_REVISION := $(shell cat third-party/luajit.commit)
LUAJIT_BUILD := build/luajit/$(LUAJIT_REVISION)
LUAJIT_SOURCE := $(LUAJIT_BUILD)/source
LUAJIT_PREFIX := $(CURDIR)/$(LUAJIT_BUILD)/install
LUAJIT := $(LUAJIT_PREFIX)/bin/luajit
LUAROCKS ?= luarocks
PREFIX ?= $(HOME)/.local
ROCKSPEC := snowmoon-0.1.0-1.rockspec
ROCK_VERSION := $(patsubst snowmoon-%,%,$(basename $(ROCKSPEC)))
ROCK_ARCH = $(shell $(LUAROCKS) config arch)
ROCK = $(abspath build/rocks/$(basename $(ROCKSPEC)).$(ROCK_ARCH).rock)
DLPACK := build/native/snowmoon/_dlpack.so
METAL := build/native/snowmoon/_metal.so
ROCK_DEVICE ?= cpu
RELEASE_DEVICE ?= $(ROCK_DEVICE)
RELEASE_CORPUS ?= build/tiny-shakespeare.txt
RELEASE_BASELINE ?= $(PERF_BASELINE)
RELEASE_BUNDLE_DIR ?= build/release-bundles
MNIST_EPOCHS ?= 3
MNIST_OPTIMIZER ?= sgd
MNIST_DATA ?= build/mnist
GPT_STEPS ?= 128
GPT_DEVICE ?= cpu
GPT_VALIDATION_BATCHES ?= 32
PERF_DEVICE ?= cpu
BENCH_DEVICE ?= cpu
BENCH_MODE ?= both
FUZZ_SEEDS ?= 32
FUZZ_ROUNDS ?= 24
FUZZ_START ?= 9137
FUZZ_DEVICE ?= cpu
KWS_STEPS ?= 128
KWS_DEVICE ?= cpu
KWS_EVAL ?= validation
KWS_DATA := build/speech-commands
KWS_FEATURES := $(KWS_DATA)/features-v1
ASR_DATA := build/librispeech
ASR_TRAIN_CACHE ?= $(ASR_DATA)/train-1h.cache
ASR_CHECKPOINT ?= $(ASR_DATA)/asr-1h.weights
ASR_STEPS ?= 512
ASR_OVERFIT_STEPS ?= 600
ASR_DEVICE ?= cpu
ONNX_PYTHON ?= python3
SNOWMOON_DOCS_ROOT ?= ../snowmoon-docs

ifeq ($(shell uname -s),Darwin)
export MACOSX_DEPLOYMENT_TARGET ?= 11.0
endif

.PHONY: luajit test test-ml test-cuda test-cuda-compile fuzz stability milestones cuda-bundle mnist tiny-gpt kws-fetch kws-features kws
.PHONY: asr-features asr-train asr-evaluate asr-overfit asr-diagnose ctc-native dlpack-native
.PHONY: quickstart rock check-install install install-rock release-bundle test-rock test-release test-onnx-external test-cuda-bundle test-cuda-topology freeze-candidate qualify-candidate test-candidate-contracts
.PHONY: performance bench bench-inference
.PHONY: test-cuda-allocator test-cuda-lifetime test-cuda-soak test-cuda-trim test-cuda-slow test-cuda-distributed test-cuda-context-parallel
.PHONY: test-cuda-inference test-inference-plan
.PHONY: metal-native test-metal test-rocm test-rocm-compile test-rocm-mnist
luajit: $(LUAJIT_BUILD)/install/.ready

$(LUAJIT_BUILD)/install/.ready:
	mkdir -p "$(LUAJIT_SOURCE)"
	git -C "$(LUAJIT_SOURCE)" init -q
	git -C "$(LUAJIT_SOURCE)" cat-file -e "$(LUAJIT_REVISION)^{commit}" 2>/dev/null || \
		git -C "$(LUAJIT_SOURCE)" fetch --no-tags https://luajit.org/git/luajit.git refs/heads/v2.1
	git -C "$(LUAJIT_SOURCE)" checkout --quiet --detach "$(LUAJIT_REVISION)"
	$(MAKE) -C "$(LUAJIT_SOURCE)" CC="$(CC)" PREFIX="$(LUAJIT_PREFIX)"
	$(MAKE) -C "$(LUAJIT_SOURCE)" CC="$(CC)" PREFIX="$(LUAJIT_PREFIX)" install
	"$(LUAJIT)" -e 'assert(require("ffi").abi("gc64"), "Snowmoon requires GC64")'
	touch "$@"

test: test-ml
	"$(LUAJIT)" tests/training/overfit.lua

quickstart: luajit
	"$(LUAJIT)" examples/quickstart.lua

freeze-candidate: luajit
	@test -n "$(CANDIDATE_DIR)" || { echo 'Set CANDIDATE_DIR to a new output directory.' >&2; exit 1; }
	"$(LUAJIT)" scripts/freeze_candidate.lua . "$(SNOWMOON_DOCS_ROOT)" "$(CANDIDATE_DIR)"

qualify-candidate: luajit
	@test -n "$(CANDIDATE_DIR)" && test -n "$(QUALIFICATION_DIR)" || { \
		echo 'Set CANDIDATE_DIR and a new QUALIFICATION_DIR.' >&2; exit 1; }
	SNOWMOON_DOCS_ROOT="$(SNOWMOON_DOCS_ROOT)" SNOWMOON_QUALIFICATION_PROFILE="$(QUALIFICATION_PROFILE)" \
		"$(LUAJIT)" scripts/qualify_candidate.lua "$(CANDIDATE_DIR)" "$(QUALIFICATION_DIR)"

test-candidate-contracts: luajit
	sh tests/release/candidate_matrix_test.sh "$(LUAJIT)"
	sh tests/release/context_parallel_report_test.sh "$(LUAJIT)"
	sh tests/release/packing_scale_test.sh "$(LUAJIT)"
	"$(LUAJIT)" tests/release/retrieval_suite_test.lua
	sh tests/release/context_extension_report_test.sh "$(LUAJIT)"
	"$(LUAJIT)" tests/release/context_extension_summary_test.lua
	@model_dir="$${SNOWMOON_TINYSTORIES_DIR:-build/pretrained/tinystories-1m}"; \
	if [ -d "$$model_dir" ]; then \
		sh tests/release/tinystories_inputs_test.sh "$(LUAJIT)" "$$model_dir"; \
	else \
		printf '%s\n' 'SKIP TinyStories input fixture. Set SNOWMOON_TINYSTORIES_DIR to the local model directory.'; \
	fi

ctc-native: build/libsnowmoon_ctc.so

build/libsnowmoon_ctc.so: native/cpu/ctc.c
	mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c99 -O3 -fPIC -fno-fast-math -pthread -shared $(LDFLAGS) "$<" -lm -o "$@"

dlpack-native: $(DLPACK)

$(DLPACK): native/dlpack.c
	mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c99 -O2 -fPIC -shared $(LDFLAGS) "$<" -o "$@"

metal-native: $(METAL)

$(METAL): native/metal/bridge.m
	mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -O2 -fPIC -bundle $(LDFLAGS) "$<" -lobjc -o "$@"

test-metal: luajit metal-native
	LUA_CPATH="$(CURDIR)/build/native/?.so;;" "$(LUAJIT)" tests/backend/metal/training_test.lua

test-rocm: luajit
	"$(LUAJIT)" tests/backend/fp32_accelerator.lua rocm

test-rocm-compile: luajit
	"$(LUAJIT)" tests/backend/rocm/compiler_test.lua "$(or $(ROCM_ARCH),gfx942)"

test-rocm-mnist: luajit
	sh benchmarks/mnist/check_rocm.sh "$(LUAJIT)" "$(MNIST_DATA)"

rock: luajit
	mkdir -p build/rocks
	@set -eu; \
		staging=$$(mktemp -d); \
		trap 'rm -rf "$$staging"' EXIT; \
		cp "$(ROCKSPEC)" LICENSE LICENSE-BSD-3-Clause snowmoon.lua "$$staging"; \
		mkdir "$$staging/native"; \
		cp native/dlpack.c "$$staging/native/"; \
		cp -R native/metal "$$staging/native/"; \
		cp -R bin snowmoon "$$staging"; \
		mkdir "$$staging/third-party"; \
		cp third-party/luajit.commit "$$staging/third-party/"; \
		version="$(ROCK_VERSION)"; \
		if command -v sha256sum >/dev/null 2>&1; then sha_cmd="sha256sum"; else sha_cmd="shasum -a 256"; fi; \
		revision=$${SNOWMOON_ENGINE_REVISION:-}; \
		if [ -z "$$revision" ]; then \
			revision=source; \
			if [ "$$(git rev-parse --show-toplevel 2>/dev/null || true)" = "$$(pwd -P)" ]; then \
				revision=$$(git rev-parse HEAD); \
				if [ -n "$$(git status --porcelain)" ]; then revision="$$revision-dirty"; fi; \
			fi; \
		fi; \
		case "$$revision" in *[!A-Za-z0-9._+-]*) echo 'Invalid SNOWMOON_ENGINE_REVISION' >&2; exit 1 ;; esac; \
		luajit_revision=$$(cat third-party/luajit.commit); \
		checksum=$$(sh scripts/package_source_checksum.sh "$$staging" "$(ROCKSPEC)"); \
		platform=$$(printf '%s-%s' "$$(uname -s | tr '[:upper:]' '[:lower:]')" "$$(uname -m)"); \
		docs_revision=$$(printf '%s' "$${SNOWMOON_DOCS_REVISION:-unrecorded}" | tr -cd 'A-Za-z0-9._+-'); \
		[ -n "$$docs_revision" ] || docs_revision=unrecorded; \
		build_id=$$(printf '%s|%s|%s|%s|%s|%s' "$$version" "$$revision" "$$checksum" "$$luajit_revision" "$$platform" "$$docs_revision" | $$sha_cmd | awk '{print $$1}'); \
		printf '%s\n' '-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors' '-- SPDX-License-Identifier: Apache-2.0' 'return {' "    format = 1," "    id = \"$$build_id\"," "    source_revision = \"$$revision\"," "    source_checksum = \"$$checksum\"," "    luajit_revision = \"$$luajit_revision\"," "    package_version = \"$$version\"," "    platform = \"$$platform\"," "    docs_revision = \"$$docs_revision\"," '}' > "$$staging/snowmoon/build_identity.lua"; \
		cd "$$staging"; \
		TMPDIR="$$staging" "$(LUAROCKS)" --lua-dir="$(LUAJIT_PREFIX)" --lua-version=5.1 --tree="$$staging/tree" \
			make --deps-mode=one --pack-binary-rock "$(ROCKSPEC)"; \
		mv "$(notdir $(ROCK))" "$(ROCK)"

check-install:
	@./install --check-build "$(MAKE)" "$(LUAROCKS)" $(CC)

install: check-install
	$(MAKE) rock
	$(MAKE) install-rock RELEASE_ROCK="$(ROCK)"

# LuaRocks can reuse the old module manifest in a same-version forced install.
install-rock: luajit
	@set -eu; \
		rocks() { "$(LUAROCKS)" --lua-dir="$(LUAJIT_PREFIX)" --lua-version=5.1 --tree="$(PREFIX)" "$$@"; }; \
		installed=$$(rocks list --porcelain snowmoon "$(ROCK_VERSION)"); \
		if printf '%s\n' "$$installed" | awk -v version="$(ROCK_VERSION)" \
			'$$1 == "snowmoon" && $$2 == version { found = 1 } END { exit !found }'; then \
			rocks remove --force --deps-mode=one snowmoon "$(ROCK_VERSION)"; \
		fi; \
		rocks install --keep --deps-mode=one "$(or $(RELEASE_ROCK),$(ROCK))"
	command -p install -d "$(PREFIX)/libexec/snowmoon"
	command -p install -m 755 "$(LUAJIT)" "$(PREFIX)/libexec/snowmoon/luajit"
	command -p install -m 644 "$(LUAJIT_SOURCE)/COPYRIGHT" "$(PREFIX)/libexec/snowmoon/LuaJIT-COPYRIGHT"

release-bundle: $(if $(RELEASE_ROCK),luajit,rock)
	@set -eu; \
		staging=$$(mktemp -d); \
		trap 'rm -rf -- "$$staging"' EXIT; \
		$(MAKE) install-rock PREFIX="$$staging" RELEASE_ROCK="$(or $(RELEASE_ROCK),$(ROCK))"; \
		sh scripts/build_release_bundle.sh "$$staging" "$(RELEASE_BUNDLE_DIR)"

test-rock: rock
	sh tests/release/check.sh "$(LUAROCKS)" "$(LUAJIT_PREFIX)" "$(ROCK)" "$(CURDIR)" "$(ROCK_DEVICE)"

test-release: $(if $(RELEASE_ROCK),luajit,rock)
	@if [ "$(RELEASE_CORPUS)" = build/tiny-shakespeare.txt ] && [ ! -f "$(RELEASE_CORPUS)" ]; then \
		sh examples/tiny_gpt/fetch_shakespeare.sh "$(RELEASE_CORPUS)"; \
	fi
	sh tests/release/check.sh "$(LUAROCKS)" "$(LUAJIT_PREFIX)" "$(or $(RELEASE_ROCK),$(ROCK))" "$(CURDIR)" \
		"$(RELEASE_DEVICE)" "$(RELEASE_CORPUS)" "$(RELEASE_BASELINE)"

test-ml: luajit dlpack-native test-inference-plan
	"$(LUAJIT)" -v
	"$(LUAJIT)" tests/core/runtime.lua
	LUA_CPATH="$(CURDIR)/build/native/?.so;;" "$(LUAJIT)" tests/interop/dlpack_test.lua cpu
	"$(LUAJIT)" tests/layers.lua
	"$(LUAJIT)" tests/core/tensor_test.lua
	"$(LUAJIT)" tests/core/float64_test.lua cpu
	"$(LUAJIT)" tests/core/to_table_test.lua cpu
	"$(LUAJIT)" tests/core/creation_test.lua cpu
	"$(LUAJIT)" tests/core/like_test.lua cpu
	"$(LUAJIT)" tests/core/range_test.lua cpu
	"$(LUAJIT)" tests/core/prng_test.lua cpu
	"$(LUAJIT)" tests/jit/random_test.lua cpu
	"$(LUAJIT)" tests/ops/sampling_test.lua cpu
	"$(LUAJIT)" tests/ops/token_sampling_test.lua cpu
	"$(LUAJIT)" tests/nn/generation_test.lua cpu
	"$(LUAJIT)" tests/nn/generation_constrained_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.eval.eval_harness_test")("cpu")'
	"$(LUAJIT)" tests/core/diagnostics_test.lua cpu
	"$(LUAJIT)" tests/data/chat_test.lua cpu
	"$(LUAJIT)" tests/optim/schedule_stateful_test.lua cpu
	"$(LUAJIT)" tests/infrastructure_test.lua cpu
	sh tests/training/random_resume.sh "$(LUAJIT)" cpu
	"$(LUAJIT)" tests/ops/primitives/concat_test.lua cpu
	"$(LUAJIT)" tests/ops/cast_conversion_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/pad_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/split_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/stack_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/indexed_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/nonzero_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.ops.primitives.order_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.classification_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.extra_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.standard_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.curves_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.text_test")("cpu")'
	"$(LUAJIT)" tests/metrics/sentence_split_test.lua
	"$(LUAJIT)" tests/metrics/chrf_test.lua
	"$(LUAJIT)" -e 'require("tests.metrics.weighted_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.report_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.metrics.multilabel_test")("cpu")'
	"$(LUAJIT)" tests/ops.lua
	"$(LUAJIT)" tests/ops/extras_test.lua cpu
	"$(LUAJIT)" tests/ops/einsum_test.lua cpu
	"$(LUAJIT)" tests/ops/linalg_test.lua cpu
	"$(LUAJIT)" tests/ops/lapack_openblas_test.lua
	"$(LUAJIT)" tests/ops/decompositions_test.lua cpu
	"$(LUAJIT)" tests/metrics/agreement_weighted_test.lua
	"$(LUAJIT)" tests/metrics/report_zero_division_test.lua
	"$(LUAJIT)" tests/nn/lp_pool_test.lua
	"$(LUAJIT)" tests/nn/pool2d_ceil_test.lua
	"$(LUAJIT)" -e 'require("tests.nn.pool2d_ceil_device_test")("cpu")'
	"$(LUAJIT)" tests/nn/triplet_distance_test.lua
	"$(LUAJIT)" tests/metrics/multilabel_fbeta_subset_test.lua
	"$(LUAJIT)" tests/metrics/multilabel_confusion_test.lua
	"$(LUAJIT)" tests/ops/pinv_test.lua
	"$(LUAJIT)" tests/ops/linalg_rank_cond_test.lua
	"$(LUAJIT)" tests/ops/lstsq_test.lua
	"$(LUAJIT)" tests/ops/slogdet_test.lua
	"$(LUAJIT)" tests/ops/matrix_power_test.lua
	"$(LUAJIT)" tests/ops/diag_cross_test.lua
	"$(LUAJIT)" tests/ops/diagonal_norm_test.lua
	"$(LUAJIT)" tests/ops/cov_test.lua
	"$(LUAJIT)" tests/ops/linalg_batch_ops_test.lua
	"$(LUAJIT)" tests/ops/linalg_more_test.lua
	"$(LUAJIT)" tests/ops/tensorinv_test.lua
	"$(LUAJIT)" tests/ops/movedim_multi_dot_test.lua
	"$(LUAJIT)" tests/ops/pointwise_extra_test.lua
	"$(LUAJIT)" tests/ops/misc_extra_test.lua
	"$(LUAJIT)" tests/ops/cummax_test.lua
	"$(LUAJIT)" tests/ops/linear_extra_test.lua
	"$(LUAJIT)" tests/ops/linear_shortcuts_test.lua
	"$(LUAJIT)" tests/ops/extra_ops_test.lua
	"$(LUAJIT)" tests/ops/rounding_test.lua
	"$(LUAJIT)" tests/ops/rounding_more_test.lua
	"$(LUAJIT)" tests/ops/math_extra_test.lua
	"$(LUAJIT)" tests/ops/prod_test.lua
	"$(LUAJIT)" tests/nn/circular_pad_test.lua
	"$(LUAJIT)" tests/ops/randperm_ctc_test.lua
	"$(LUAJIT)" tests/ops/div_norm_test.lua
	"$(LUAJIT)" tests/ops/layout_extra_test.lua
	"$(LUAJIT)" tests/ops/metadata_inplace_test.lua
	"$(LUAJIT)" tests/ops/inplace_extra_test.lua
	"$(LUAJIT)" tests/metrics/probabilistic_test.lua
	"$(LUAJIT)" tests/metrics/regression_test.lua
	"$(LUAJIT)" tests/metrics/hamming_test.lua
	"$(LUAJIT)" tests/metrics/overlap_aliases_test.lua
	"$(LUAJIT)" tests/metrics/prf_support_test.lua
	"$(LUAJIT)" tests/ops/more_tensor_ops_test.lua
	"$(LUAJIT)" tests/ops/alias_methods_test.lua
	"$(LUAJIT)" tests/ops/alias_methods_more_test.lua
	"$(LUAJIT)" tests/ops/typical_metadata_test.lua
	"$(LUAJIT)" tests/ops/min_p_sampling_test.lua
	"$(LUAJIT)" tests/ops/more_methods_test.lua
	"$(LUAJIT)" tests/ops/inplace_more_test.lua
	"$(LUAJIT)" tests/ops/trig_test.lua
	"$(LUAJIT)" tests/ops/trig_more_test.lua
	"$(LUAJIT)" tests/ops/math_more2_test.lua
	"$(LUAJIT)" tests/ops/fmax_fmin_test.lua
	"$(LUAJIT)" tests/ops/math_transforms_test.lua
	"$(LUAJIT)" tests/ops/atleast_misc_test.lua
	"$(LUAJIT)" tests/ops/stats_integration_test.lua
	"$(LUAJIT)" tests/ops/cg_test.lua
	"$(LUAJIT)" tests/ops/bicgstab_test.lua
	"$(LUAJIT)" tests/ops/gmres_test.lua
	"$(LUAJIT)" tests/ops/linalg_values_test.lua
	"$(LUAJIT)" tests/ops/indexing_extra_test.lua
	"$(LUAJIT)" tests/ops/inplace_shape_norm_test.lua
	"$(LUAJIT)" tests/ops/unflatten_take_atanh_test.lua
	"$(LUAJIT)" tests/ops/inplace_rounding_test.lua
	"$(LUAJIT)" tests/ops/inplace_math_ops_test.lua
	"$(LUAJIT)" tests/ops/inplace_binary_test.lua
	"$(LUAJIT)" tests/ops/inplace_float_binary_test.lua
	"$(LUAJIT)" tests/data/sinks_test.lua
	"$(LUAJIT)" tests/data/while_test.lua
	"$(LUAJIT)" tests/nn/conv_transpose3d_test.lua
	"$(LUAJIT)" tests/nn/fold_test.lua
	"$(LUAJIT)" -e 'require("tests.nn.float64_modules_test")("cpu")'
	"$(LUAJIT)" tests/data/pad_multiple_test.lua
	"$(LUAJIT)" tests/ops/logical_isclose_test.lua
	"$(LUAJIT)" tests/ops/diff_tile_unbind_test.lua
	"$(LUAJIT)" tests/ops/cumprod_cat_size_test.lua
	"$(LUAJIT)" tests/ops/reductions_extra_test.lua
	"$(LUAJIT)" tests/ops/view_ravel_parameter_test.lua
	"$(LUAJIT)" tests/ops/logcumsumexp_nan_test.lua
	"$(LUAJIT)" tests/ops/random_alias_test.lua
	"$(LUAJIT)" tests/data/chain_test.lua
	"$(LUAJIT)" tests/data/zip_test.lua
	"$(LUAJIT)" tests/data/interleave_enumerate_test.lua
	"$(LUAJIT)" tests/data/json_test.lua
	"$(LUAJIT)" tests/data/repeat_each_test.lua
	"$(LUAJIT)" tests/data/window_test.lua
	"$(LUAJIT)" tests/data/flat_map_test.lua
	"$(LUAJIT)" tests/ops/linalg_aliases_test.lua
	"$(LUAJIT)" tests/core/json_encode_test.lua
	"$(LUAJIT)" tests/metrics/text_extra_test.lua
	"$(LUAJIT)" tests/metrics/aliases_test.lua
	"$(LUAJIT)" tests/core/inspect_helpers_test.lua
	"$(LUAJIT)" tests/core/allclose_test.lua
	"$(LUAJIT)" tests/core/model_directory_test.lua
	"$(LUAJIT)" tests/core/logspace_test.lua
	"$(LUAJIT)" tests/core/geomspace_test.lua
	"$(LUAJIT)" tests/ops/triangular_solve_test.lua
	"$(LUAJIT)" tests/ops/primitives/reduction_axes_test.lua cpu
	"$(LUAJIT)" tests/ops/primitives/cumsum_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.ops.composites.logsumexp_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.ops.composites.categorical_targets_test")("cpu")'
	"$(LUAJIT)" tests/ops/clone_test.lua cpu
	"$(LUAJIT)" tests/ops/where_test.lua cpu
	"$(LUAJIT)" tests/ops/add3_test.lua cpu
	"$(LUAJIT)" tests/ops/movement_test.lua cpu
	"$(LUAJIT)" tests/autograd/backward_test.lua
	"$(LUAJIT)" tests/autograd/value_and_grad_test.lua cpu
	"$(LUAJIT)" tests/autograd/higher_order_test.lua cpu
	"$(LUAJIT)" tests/autograd/saved_versions_stress.lua cpu
	"$(LUAJIT)" tests/autograd/forward_test.lua cpu
	"$(LUAJIT)" tests/autograd/vmap_jvp_test.lua
	"$(LUAJIT)" tests/autograd/grad_argnums_test.lua
	"$(LUAJIT)" tests/jit/vmap_test.lua cpu
	"$(LUAJIT)" tests/jit/module_test.lua cpu
	"$(LUAJIT)" tests/jit/cuda_graph_test.lua cpu
	"$(LUAJIT)" tests/backend/cuda/stream_test.lua cpu
	"$(LUAJIT)" tests/distributed/data_parallel_test.lua cpu
	"$(LUAJIT)" tests/distributed/context_parallel_test.lua cpu
	"$(LUAJIT)" tests/nn/batch_norm_remat_test.lua cpu
	"$(LUAJIT)" tests/nn/activation_linear_test.lua cpu
	"$(LUAJIT)" tests/nn/activation_modules_test.lua
	"$(LUAJIT)" tests/nn/activation_top_level_test.lua
	"$(LUAJIT)" tests/nn/activation_top_level_more_test.lua
	"$(LUAJIT)" tests/nn/activation_top_level_more2_test.lua
	"$(LUAJIT)" tests/nn/rrelu_test.lua
	"$(LUAJIT)" tests/nn/dropout_variants_top_level_test.lua
	"$(LUAJIT)" tests/nn/norm_top_level_test.lua
	"$(LUAJIT)" tests/nn/functional_namespace_test.lua
	"$(LUAJIT)" tests/nn/batch_norm_functional_test.lua
	"$(LUAJIT)" tests/nn/functional_more_namespace_test.lua
	"$(LUAJIT)" tests/nn/pairwise_distance_module_test.lua
	"$(LUAJIT)" tests/nn/nn_cdist_onehot_test.lua
	"$(LUAJIT)" tests/nn/top_level_nn_exports_test.lua
	"$(LUAJIT)" tests/nn/top_level_linear_extra_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.swiglu_test")("cpu")'
	"$(LUAJIT)" tests/nn/sequential_test.lua cpu
	"$(LUAJIT)" tests/nn/attention_encoder_test.lua cpu
	"$(LUAJIT)" tests/nn/quantized_linear_test.lua cpu
	"$(LUAJIT)" tests/autograd/custom_gradient_test.lua cpu
	"$(LUAJIT)" tests/autograd/custom_operator_test.lua cpu
	"$(LUAJIT)" tests/jit/custom_operator_test.lua cpu
	"$(LUAJIT)" tests/autograd/testing_test.lua cpu
	"$(LUAJIT)" tests/autograd/remat_test.lua cpu
	"$(LUAJIT)" tests/autograd/graph_test.lua cpu
	"$(LUAJIT)" tests/autograd/saved_versions_test.lua
	"$(LUAJIT)" tests/autograd/gradient_reference_test.lua
	"$(LUAJIT)" tests/core/dtype_reference.lua cpu
	"$(LUAJIT)" tests/core/precision.lua cpu
	"$(LUAJIT)" tests/core/float16_test.lua cpu
	"$(LUAJIT)" tests/optim/grad_scaler_test.lua cpu
	"$(LUAJIT)" tests/optim/master_weights_test.lua cpu
	"$(LUAJIT)" tests/optim/schedule_extra_test.lua
	"$(LUAJIT)" tests/optim/schedule_wsd_test.lua
	"$(LUAJIT)" tests/optim/hooks_test.lua
	"$(LUAJIT)" tests/optim/add_param_group_test.lua
	"$(LUAJIT)" tests/optim/zero_grad_test.lua
	"$(LUAJIT)" tests/jit/module_lifetime.lua
	"$(LUAJIT)" tests/nn/bf16_parameter_modules_test.lua cpu
	"$(LUAJIT)" tests/nn/functional_extra_test.lua
	"$(LUAJIT)" tests/nn/functional_more_test.lua
	"$(LUAJIT)" tests/nn/loss_extra_test.lua
	"$(LUAJIT)" tests/nn/pixel_unflatten_test.lua
	"$(LUAJIT)" tests/nn/pool1d_test.lua
	"$(LUAJIT)" tests/nn/pad_channel_test.lua
	"$(LUAJIT)" tests/nn/margin_loss_test.lua
	"$(LUAJIT)" tests/nn/similarity_loss_test.lua
	"$(LUAJIT)" tests/nn/bilinear_transform_test.lua
	"$(LUAJIT)" tests/nn/softmax2d_test.lua
	"$(LUAJIT)" tests/nn/module_methods_extra_test.lua
	"$(LUAJIT)" tests/nn/swiglu_module_test.lua
	"$(LUAJIT)" tests/nn/normalize_test.lua
	"$(LUAJIT)" tests/nn/functional_pooling_test.lua
	"$(LUAJIT)" tests/nn/triplet_loss_test.lua
	"$(LUAJIT)" tests/nn/multi_margin_test.lua
	"$(LUAJIT)" tests/nn/parameter_containers_test.lua
	"$(LUAJIT)" tests/nn/container_mutation_test.lua
	"$(LUAJIT)" tests/nn/containers_remove_rename_test.lua
	"$(LUAJIT)" tests/nn/swish_test.lua
	"$(LUAJIT)" tests/nn/logsumexp_module_test.lua
	"$(LUAJIT)" tests/nn/dropout_nd_test.lua
	"$(LUAJIT)" tests/nn/alpha_dropout_test.lua
	"$(LUAJIT)" tests/nn/binary_hinge_loss_test.lua
	"$(LUAJIT)" tests/nn/removal_clear_test.lua
	"$(LUAJIT)" tests/nn/module_dict_test.lua
	"$(LUAJIT)" tests/nn/local_response_norm_test.lua
	"$(LUAJIT)" tests/nn/padding_reflect_replication_test.lua
	"$(LUAJIT)" tests/nn/padding_geometric_nd_test.lua
	"$(LUAJIT)" tests/nn/rnn_test.lua
	"$(LUAJIT)" tests/nn/module_count_test.lua
	"$(LUAJIT)" tests/nn/norm_rank_variants_test.lua
	"$(LUAJIT)" tests/nn/nll_loss_test.lua
	"$(LUAJIT)" tests/nn/nll_more_loss_test.lua
	"$(LUAJIT)" tests/nn/multilabel_padding_upsample_test.lua
	"$(LUAJIT)" -e 'require("tests.nn.conv2d_test")("cpu")'
	"$(LUAJIT)" tests/nn/conv_transpose_test.lua cpu
	"$(LUAJIT)" tests/nn/volume_test.lua cpu
	"$(LUAJIT)" tests/nn/adaptive_pool_test.lua cpu
	"$(LUAJIT)" tests/nn/recurrent_test.lua cpu
	"$(LUAJIT)" tests/nn/recurrent_stacked_test.lua cpu
	"$(LUAJIT)" tests/nn/transformer_test.lua cpu
	"$(LUAJIT)" tests/nn/attention_scope_test.lua cpu
	"$(LUAJIT)" tests/nn/long_context_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.llama_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/packed_documents_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.llama_context_test")("cpu")'
	"$(LUAJIT)" tests/nn/tinystories_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/llama_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/gpt2_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/gpt2_train_test.lua
	"$(LUAJIT)" tests/nn/llama_train_test.lua
	"$(LUAJIT)" tests/nn/gpt_neo_train_test.lua
	"$(LUAJIT)" tests/nn/bert_mlm_train_test.lua
	"$(LUAJIT)" tests/nn/bert_classifier_train_test.lua
	"$(LUAJIT)" -e 'require("tests.nn.distilbert_model_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.nn.qwen2_mistral_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.nn.gptj_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/gptj_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/gptj_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.opt_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/opt_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/opt_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.t5_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/t5_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/t5_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.gpt_neox_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/gpt_neox_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/gpt_neox_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.bloom_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/bloom_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/bloom_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.falcon_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/falcon_generate_test.lua cpu
	"$(LUAJIT)" tests/nn/falcon_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.vit_model_test")("cpu")'
	"$(LUAJIT)" tests/nn/qwen2_mistral_cli_test.lua cpu
	"$(LUAJIT)" tests/nn/distilbert_classifier_train_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.nn.bert_model_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.nn.gpt_neo_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.nn.gpt2_test")("cpu")'
	"$(LUAJIT)" tests/nn/embedding_bag_test.lua cpu
	"$(LUAJIT)" tests/nn/init_test.lua cpu
	"$(LUAJIT)" tests/nn/init_extra_test.lua cpu
	"$(LUAJIT)" tests/nn/module_list_test.lua cpu
	"$(LUAJIT)" tests/nn/criterion_test.lua cpu
	"$(LUAJIT)" tests/optim/adaptive_test.lua cpu
	"$(LUAJIT)" tests/optim/adam_test.lua cpu
	"$(LUAJIT)" tests/optim/pytorch_optimizers_test.lua cpu
	"$(LUAJIT)" tests/optim/adafactor_test.lua cpu
	"$(LUAJIT)" tests/optim/adafactor_hf_test.lua cpu
	"$(LUAJIT)" tests/optim/shampoo_test.lua cpu
	"$(LUAJIT)" tests/optim/lbfgs_test.lua cpu
	"$(LUAJIT)" tests/optim/muon_test.lua cpu
	"$(LUAJIT)" tests/optim/soap_test.lua cpu
	"$(LUAJIT)" tests/core/deterministic.lua cpu
	sh tests/training/adaptive_resume.sh "$(LUAJIT)" cpu
	"$(LUAJIT)" -e 'require("tests.nn.resize2d_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.nn.pool2d_test")("cpu")'
	"$(LUAJIT)" tests/nn/group_norm_test.lua cpu
	"$(LUAJIT)" tests/nn/binary_cross_entropy_test.lua cpu
	"$(LUAJIT)" tests/nn/regression_loss_test.lua cpu
	"$(LUAJIT)" tests/nn/kl_div_test.lua cpu
	"$(LUAJIT)" tests/nn/parameter_binding_test.lua cpu
	"$(LUAJIT)" tests/nn/lora_test.lua cpu
	"$(LUAJIT)" tests/nn/kv_cache_test.lua cpu
	"$(LUAJIT)" tests/jit/onnx_export_test.lua
	"$(LUAJIT)" tests/training.lua
	"$(LUAJIT)" tests/data/batches_test.lua
	"$(LUAJIT)" tests/core/json_test.lua
	"$(LUAJIT)" tests/data/tokenizer_test.lua
	"$(LUAJIT)" tests/data/sentencepiece_test.lua
	"$(LUAJIT)" tests/data/stream_test.lua
	"$(LUAJIT)" tests/data/select_test.lua
	"$(LUAJIT)" tests/data/writers_test.lua
	"$(LUAJIT)" tests/data/jsonl_test.lua
	"$(LUAJIT)" tests/data/csv_test.lua
	"$(LUAJIT)" tests/data/npy_test.lua
	"$(LUAJIT)" tests/data/lines_gzip_test.lua
	"$(LUAJIT)" tests/data/bytes_gzip_test.lua
	"$(LUAJIT)" tests/data/webdataset_test.lua
	"$(LUAJIT)" tests/data/kws_cache_test.lua
	"$(LUAJIT)" tests/data/kws_cli_test.lua
	"$(LUAJIT)" tests/data/shard_test.lua
	"$(LUAJIT)" tests/data/shuffle_test.lua
	"$(LUAJIT)" tests/data/slice_test.lua
	"$(LUAJIT)" tests/data/tokenized_test.lua
	"$(LUAJIT)" tests/data/skip_blank_test.lua
	"$(LUAJIT)" tests/data/max_line_bytes_test.lua
	"$(LUAJIT)" tests/data/extra_options_test.lua
	"$(LUAJIT)" tests/data/map_test.lua
	"$(LUAJIT)" tests/data/filter_test.lua
	"$(LUAJIT)" tests/data/array_test.lua
	"$(LUAJIT)" tests/data/memmap_test.lua
	"$(LUAJIT)" tests/data/range_test.lua
	"$(LUAJIT)" tests/data/cycle_test.lua
	"$(LUAJIT)" tests/data/filter_map_take_test.lua
	"$(LUAJIT)" tests/data/tsv_test.lua
	"$(LUAJIT)" tests/data/pad_sequence_test.lua
	"$(LUAJIT)" tests/data/pack_sequences_test.lua
	"$(LUAJIT)" tests/data/document_mask_test.lua cpu
	"$(LUAJIT)" tests/asr_spec_augment_test.lua
	"$(LUAJIT)" tests/nn/ctc_beam_decode_test.lua
	"$(LUAJIT)" tests/release/rockspec_coverage.lua
	sh tests/release/stage4_regression_test.sh "$(LUAJIT)"
	"$(LUAJIT)" tests/data/prefetch_test.lua
	sh tests/data/stream_resume.sh "$(LUAJIT)" cpu
	sh tests/data/stream_resume.sh "$(LUAJIT)" cpu prefetch
	sh tests/data/mnist_resume.sh "$(LUAJIT)" cpu
	"$(LUAJIT)" tests/optim/groups_test.lua cpu
	"$(LUAJIT)" tests/optim/schedules_test.lua
	"$(LUAJIT)" tests/optim/grad_clip_test.lua cpu
	"$(LUAJIT)" tests/optim/accumulate_test.lua cpu
	"$(LUAJIT)" tests/backend/cuda/allocator_test.lua
	"$(LUAJIT)" tests/backend/metal/allocator_test.lua
	"$(LUAJIT)" tests/backend/metal/bindings_test.lua
	"$(LUAJIT)" tests/backend/rocm/compiler_test.lua mock
	"$(LUAJIT)" tests/backend/cuda/compiler_test.lua
	"$(LUAJIT)" tests/backend/cuda/runtime_test.lua
	"$(LUAJIT)" tests/nn/transformer_integration_test.lua
	"$(LUAJIT)" tests/nn/model_conformance_test.lua cpu
	"$(LUAJIT)" tests/nn/hf_models_test.lua cpu
	"$(LUAJIT)" tests/gpt_reference.lua cpu
	"$(LUAJIT)" tests/checkpoint/integration_test.lua cpu
	"$(LUAJIT)" tests/checkpoint/safetensors_test.lua cpu
	sh tests/release/sharded_write_race.sh "$(LUAJIT)"
	sh tests/release/sharded_write_recovery.sh "$(LUAJIT)"
	"$(LUAJIT)" tests/checkpoint/config_test.lua
	"$(LUAJIT)" tests/checkpoint/metadata_test.lua
	"$(LUAJIT)" tests/checkpoint/compatibility_test.lua
	"$(LUAJIT)" tests/checkpoint/read_tensor_test.lua
	sh tests/training/shakespeare_char.sh "$(LUAJIT)" cpu
	sh tests/training/shakespeare_cli.sh "$(LUAJIT)"
	sh tests/training/shakespeare_quality.sh "$(LUAJIT)"
	"$(LUAJIT)" tests/audio.lua
	"$(LUAJIT)" -e 'require("tests.jit.compile_test")("cpu")'
	"$(LUAJIT)" tests/jit/trace_serialize_test.lua cpu
	"$(LUAJIT)" -e 'require("tests.jit.fusion_test")("cpu")'
	"$(LUAJIT)" -e 'require("tests.core.bfloat16")("cpu")'
	"$(LUAJIT)" -e 'require("tests.asr")("cpu")'

test-cuda: luajit dlpack-native
	sh tests/data/stream_resume.sh "$(LUAJIT)" cuda
	sh tests/data/stream_resume.sh "$(LUAJIT)" cuda prefetch
	"$(LUAJIT)" tests/cuda.lua
	"$(LUAJIT)" tests/ops/primitives/reduction_axes_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/cumsum_test.lua cuda
	"$(LUAJIT)" tests/ops/cast_conversion_test.lua cuda
	"$(LUAJIT)" tests/optim/groups_test.lua cuda
	"$(LUAJIT)" tests/optim/grad_clip_test.lua cuda
	"$(LUAJIT)" tests/optim/accumulate_test.lua cuda
	"$(LUAJIT)" tests/core/to_table_test.lua cuda
	"$(LUAJIT)" tests/ops/clone_test.lua cuda
	"$(LUAJIT)" tests/ops/where_test.lua cuda
	"$(LUAJIT)" tests/ops/add3_test.lua cuda
	"$(LUAJIT)" tests/ops/movement_test.lua cuda
	"$(LUAJIT)" tests/core/creation_test.lua cuda
	"$(LUAJIT)" tests/core/range_test.lua cuda
	"$(LUAJIT)" tests/core/prng_test.lua cuda
	"$(LUAJIT)" tests/jit/random_test.lua cuda
	"$(LUAJIT)" tests/ops/sampling_test.lua cuda
	"$(LUAJIT)" tests/ops/token_sampling_test.lua cuda
	"$(LUAJIT)" tests/nn/generation_test.lua cuda
	"$(LUAJIT)" tests/nn/generation_constrained_test.lua cuda
	sh tests/training/random_resume.sh "$(LUAJIT)" cuda
	"$(LUAJIT)" tests/ops/primitives/concat_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/pad_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/split_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/stack_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/indexed_test.lua cuda
	"$(LUAJIT)" tests/ops/primitives/nonzero_test.lua cuda
	"$(LUAJIT)" tests/autograd/graph_test.lua cuda
	"$(LUAJIT)" tests/autograd/custom_gradient_test.lua cuda
	"$(LUAJIT)" tests/autograd/custom_operator_test.lua cuda
	"$(LUAJIT)" tests/jit/custom_operator_test.lua cuda
	"$(LUAJIT)" tests/autograd/testing_test.lua cuda
	"$(LUAJIT)" tests/autograd/remat_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.conv2d_test")("cuda")'
	"$(LUAJIT)" tests/nn/conv_transpose_test.lua cuda
	"$(LUAJIT)" tests/nn/volume_test.lua cuda
	"$(LUAJIT)" tests/nn/adaptive_pool_test.lua cuda
	"$(LUAJIT)" tests/nn/recurrent_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.float64_modules_test")("cuda")'
	"$(LUAJIT)" tests/nn/recurrent_stacked_test.lua cuda
	"$(LUAJIT)" tests/nn/transformer_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.bert_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/gpt2_train_test.lua cuda
	"$(LUAJIT)" tests/nn/llama_train_test.lua cuda
	"$(LUAJIT)" tests/nn/gpt_neo_train_test.lua cuda
	"$(LUAJIT)" tests/nn/bert_mlm_train_test.lua cuda
	"$(LUAJIT)" tests/nn/bert_classifier_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.distilbert_model_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.nn.qwen2_mistral_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.nn.gptj_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/gptj_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/gptj_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.opt_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/opt_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/opt_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.t5_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/t5_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/t5_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.gpt_neox_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/gpt_neox_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/gpt_neox_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.bloom_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/bloom_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/bloom_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.falcon_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/falcon_generate_test.lua cuda
	"$(LUAJIT)" tests/nn/falcon_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.vit_model_test")("cuda")'
	"$(LUAJIT)" tests/nn/distilbert_classifier_train_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.metrics.extra_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.classification_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.standard_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.curves_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.text_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.weighted_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.report_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.metrics.multilabel_test")("cuda")'
	"$(LUAJIT)" tests/ops/einsum_test.lua cuda
	"$(LUAJIT)" tests/ops/linalg_test.lua cuda
	"$(LUAJIT)" tests/ops/decompositions_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.ops.primitives.order_test")("cuda")'
	"$(LUAJIT)" tests/optim/pytorch_optimizers_test.lua cuda
	"$(LUAJIT)" tests/optim/adafactor_test.lua cuda
	"$(LUAJIT)" tests/optim/adafactor_hf_test.lua cuda
	"$(LUAJIT)" tests/optim/shampoo_test.lua cuda
	"$(LUAJIT)" tests/optim/lbfgs_test.lua cuda
	"$(LUAJIT)" tests/optim/muon_test.lua cuda
	"$(LUAJIT)" tests/optim/soap_test.lua cuda
	"$(LUAJIT)" tests/nn/embedding_bag_test.lua cuda
	"$(LUAJIT)" tests/nn/init_test.lua cuda
	"$(LUAJIT)" tests/optim/adaptive_test.lua cuda
	"$(LUAJIT)" tests/core/deterministic.lua cuda
	sh tests/training/adaptive_resume.sh "$(LUAJIT)" cuda
	"$(LUAJIT)" tests/ops/sigmoid_softplus_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.resize2d_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.nn.pool2d_test")("cuda")'
	"$(LUAJIT)" -e 'require("tests.nn.pool2d_ceil_device_test")("cuda")'
	"$(LUAJIT)" tests/nn/group_norm_test.lua cuda
	"$(LUAJIT)" tests/nn/binary_cross_entropy_test.lua cuda
	"$(LUAJIT)" tests/nn/regression_loss_test.lua cuda
	"$(LUAJIT)" tests/nn/kl_div_test.lua cuda
	"$(LUAJIT)" tests/nn/parameter_binding_test.lua cuda
	"$(LUAJIT)" tests/backend/cuda/allocator_integration_test.lua
	"$(LUAJIT)" tests/core/dtype_reference.lua cuda
	"$(LUAJIT)" tests/core/float64_test.lua cuda
	"$(LUAJIT)" tests/core/precision.lua cuda
	"$(LUAJIT)" tests/core/float16_test.lua cuda
	"$(LUAJIT)" tests/optim/grad_scaler_test.lua cuda
	"$(LUAJIT)" tests/optim/master_weights_test.lua cuda
	"$(LUAJIT)" tests/fuzz.lua 4 16 9137 cuda
	"$(LUAJIT)" tests/backend/cuda/gpt_update_test.lua
	"$(LUAJIT)" tests/gpt_reference.lua cuda
	"$(LUAJIT)" tests/checkpoint/integration_test.lua cuda
	"$(LUAJIT)" tests/checkpoint/safetensors_test.lua cuda
	"$(LUAJIT)" tests/nn/lora_test.lua cuda
	"$(LUAJIT)" tests/nn/kv_cache_test.lua cuda
	"$(LUAJIT)" tests/nn/attention_scope_test.lua cuda
	"$(LUAJIT)" tests/nn/long_context_test.lua cuda
	"$(LUAJIT)" tests/nn/packed_documents_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.eval.eval_harness_test")("cuda")'
	"$(LUAJIT)" tests/core/diagnostics_test.lua cuda
	"$(LUAJIT)" tests/data/chat_test.lua cuda
	"$(LUAJIT)" tests/optim/schedule_stateful_test.lua cuda
	"$(LUAJIT)" tests/infrastructure_test.lua cuda
	"$(LUAJIT)" -e 'require("tests.nn.llama_context_test")("cuda")'
	"$(LUAJIT)" tests/data/document_mask_test.lua cuda
	"$(LUAJIT)" tests/jit/onnx_export_test.lua cuda
	"$(LUAJIT)" tests/autograd/value_and_grad_test.lua cuda
	"$(LUAJIT)" tests/autograd/higher_order_test.lua cuda
	"$(LUAJIT)" tests/autograd/saved_versions_stress.lua cuda
	"$(LUAJIT)" tests/autograd/forward_test.lua cuda
	"$(LUAJIT)" tests/jit/vmap_test.lua cuda
	"$(LUAJIT)" tests/jit/trace_serialize_test.lua cuda
	"$(LUAJIT)" tests/jit/module_test.lua cuda
	"$(LUAJIT)" tests/jit/cuda_graph_test.lua cuda
	"$(LUAJIT)" tests/backend/cuda/stream_test.lua cuda
	"$(LUAJIT)" tests/nn/batch_norm_remat_test.lua cuda
	"$(LUAJIT)" tests/nn/activation_linear_test.lua cuda
	"$(LUAJIT)" tests/nn/quantized_linear_test.lua cuda
	LUA_CPATH="$(CURDIR)/build/native/?.so;;" "$(LUAJIT)" tests/interop/dlpack_test.lua cuda
	sh tests/data/mnist_resume.sh "$(LUAJIT)" cuda
	sh tests/training/shakespeare_char.sh "$(LUAJIT)" cuda
	"$(LUAJIT)" tests/stability.lua cuda

test-inference-plan: luajit
	sh tests/benchmarks/inference_plan_test.sh "$(LUAJIT)"

test-cuda-inference: luajit
	sh tests/backend/cuda/inference_smoke.sh "$(LUAJIT)"

test-cuda-distributed: luajit
	sh tests/distributed/data_parallel.sh "$(LUAJIT)"

test-cuda-context-parallel: luajit
	sh tests/distributed/context_parallel.sh "$(LUAJIT)"

test-cuda-topology: luajit
	sh tests/distributed/topology_restart.sh "$(LUAJIT)"

test-onnx-external: luajit
	PYTHON="$(ONNX_PYTHON)" sh scripts/check_onnx_external.sh

test-cuda-compile: luajit
	"$(LUAJIT)" tests/backend/cuda/compiler_integration_test.lua

test-cuda-allocator: luajit
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda

test-cuda-lifetime: luajit
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 1000 200 reload

test-cuda-soak: luajit
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 10000 7500 soak

test-cuda-slow: luajit
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 1000 200 reload 300
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 10000 7500 soak

test-cuda-trim: luajit
	"$(LUAJIT)" tests/backend/cuda/allocator_integration_test.lua
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 1000 200 reload
	"$(LUAJIT)" tests/training/gpt_allocator.lua cuda 1000 200 trim

cuda-bundle:
	mkdir -p build
	@set -eu; \
		scratch=$$(mktemp -d build/.cuda-bundle.XXXXXX); \
		trap 'rm -rf "$$scratch"' EXIT; \
		COPYFILE_DISABLE=1 tar --no-xattrs --exclude=benchmarks/inference/records --exclude='*/__pycache__' --exclude='*.pyc' -cf "$$scratch/source.tar" Makefile LICENSE LICENSE-BSD-3-Clause third-party/luajit.commit bin/snowmoon snowmoon.lua snowmoon tests native/dlpack.c \
		benchmarks/clock.lua benchmarks/cli.lua benchmarks/check.lua benchmarks/contract.lua benchmarks/import_choice_eval.lua \
		benchmarks/train_steps.lua benchmarks/dlrm/workload.lua \
		benchmarks/inference benchmarks/smollm2/model.lua \
		examples/mnist examples/tiny_gpt examples/kws examples/asr examples/llama examples/gpt2 \
		examples/tinystories examples/bert examples/gptj examples/opt examples/t5 examples/gpt_neox examples/bloom examples/falcon examples/vit examples/cli.lua examples/data_fingerprint.lua \
		examples/run_settings.lua examples/training_checkpoint.lua examples/quickstart.lua \
		benchmarks/kws benchmarks/stage4/regression.lua benchmarks/stage4/regression_checks.lua \
		benchmarks/stage4/tinystories_reference.json benchmarks/stage4/tinystories_finetune_reference.json \
		benchmarks/stage4/context_parallel.lua benchmarks/stage4/context_parallel_sweep.sh \
		benchmarks/stage4/context_parallel_report.lua benchmarks/stage4/context_parallel_results.lua \
		benchmarks/stage4/gpt2_resume.sh benchmarks/stage4/gpt2_resume_fixture.json \
		benchmarks/stage4/gpt2_replay_contract.lua \
		benchmarks/stage4/pretrained_cache.lua benchmarks/stage4/pretrained_cache_contract.lua \
		benchmarks/stage4/tinystories_long_reference.json; \
		gzip -n -c "$$scratch/source.tar" > "$$scratch/source.tar.gz"; \
		mv "$$scratch/source.tar.gz" build/snowmoon-cuda.tar.gz

test-cuda-bundle: luajit cuda-bundle
	sh tests/release/cuda_bundle_test.sh "$(LUAJIT)"

fuzz: luajit
	"$(LUAJIT)" tests/fuzz.lua "$(FUZZ_SEEDS)" "$(FUZZ_ROUNDS)" "$(FUZZ_START)" "$(FUZZ_DEVICE)"

stability: luajit
	"$(LUAJIT)" tests/stability.lua cpu
	$(MAKE) performance PERF_DEVICE=cpu

performance: luajit
	"$(LUAJIT)" tests/performance.lua "$(PERF_BASELINE)" "$(PERF_DEVICE)"

bench: luajit
	"$(LUAJIT)" benchmarks/cli.lua "$(CURDIR)" "$(LUAJIT)" "$(CURDIR)" train "$(or $(strip $(BENCH_CASE)),all)" --device "$(BENCH_DEVICE)" --mode "$(BENCH_MODE)"

bench-inference:
ifneq ($(strip $(BENCH_CASE)),)
	bash benchmarks/inference/run.sh --only "$(BENCH_CASE)"
else
	bash benchmarks/inference/run.sh
endif

milestones:
	$(MAKE) mnist MNIST_EPOCHS=10 MNIST_OPTIMIZER=adamw
	$(MAKE) tiny-gpt GPT_STEPS=4096
	$(MAKE) kws-features
	$(MAKE) kws KWS_STEPS=3072 KWS_EVAL=test
	$(MAKE) asr-features
	$(MAKE) asr-train
	$(MAKE) asr-evaluate
	$(MAKE) stability

mnist: luajit
	sh examples/mnist/fetch_mnist.sh build/mnist
	"$(LUAJIT)" examples/mnist/mlp_mnist.lua build/mnist "$(MNIST_EPOCHS)" "$(MNIST_OPTIMIZER)"

tiny-gpt: luajit
	sh examples/tiny_gpt/fetch_shakespeare.sh build/tiny-shakespeare.txt
	GPT_VALIDATION_BATCHES="$(GPT_VALIDATION_BATCHES)" "$(LUAJIT)" examples/tiny_gpt/tiny_gpt.lua build/tiny-shakespeare.txt "$(GPT_STEPS)" "$(GPT_DEVICE)" "$(GPT_CHECKPOINT)" "$(GPT_RESUME)"

kws-fetch:
	sh examples/kws/fetch_speech_commands.sh "$(KWS_DATA)"

kws-features: luajit kws-fetch
	mkdir -p "$(KWS_FEATURES)"
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" train
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" validation
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" test

kws: luajit
	"$(LUAJIT)" examples/kws/kws.lua --data "$(KWS_FEATURES)" --steps "$(KWS_STEPS)" \
		--device "$(KWS_DEVICE)" --eval-split "$(KWS_EVAL)"

asr-features: luajit
	sh examples/asr/fetch_librispeech.sh "$(ASR_DATA)"
	@set -eu; \
		scratch=$$(mktemp -d "$(ASR_DATA)/.features.XXXXXX"); \
		trap 'rm -rf "$$scratch"' EXIT; \
		for split in train-1h test-clean; do \
			cache="$(ASR_DATA)/$$split.cache"; \
			if [ -f "$$cache" ]; then continue; fi; \
			case "$$split" in \
				train-1h) source="$(abspath $(ASR_DATA))/librispeech_finetuning/1h" ;; \
				test-clean) source="$(abspath $(ASR_DATA))/LibriSpeech/test-clean" ;; \
			esac; \
			"$(LUAJIT)" examples/asr/prepare_asr.lua "$$source" "$$scratch/$$split.cache" "$$scratch/audio.ffconcat"; \
			mv "$$scratch/$$split.cache" "$$cache"; \
		done

asr-train: luajit
	"$(LUAJIT)" examples/asr/asr.lua train "$(ASR_TRAIN_CACHE)" "$(ASR_CHECKPOINT)" "$(ASR_STEPS)" "$(ASR_DEVICE)" "$(ASR_RESUME)" "$(ASR_VALIDATION_CACHE)"

asr-evaluate: luajit
	"$(LUAJIT)" examples/asr/asr.lua evaluate "$(ASR_TRAIN_CACHE)" "$(ASR_CHECKPOINT)" "$(ASR_DATA)/test-clean.cache" "$(ASR_DEVICE)"

asr-overfit: luajit
	"$(LUAJIT)" examples/asr/asr.lua overfit "$(ASR_TRAIN_CACHE)" "$(ASR_OVERFIT_STEPS)" "$(ASR_DEVICE)"

asr-diagnose: luajit
	"$(LUAJIT)" examples/asr/asr.lua diagnose "$(ASR_TRAIN_CACHE)" "$(ASR_CHECKPOINT)" "$(ASR_VALIDATION_CACHE)" "$(ASR_DEVICE)"
