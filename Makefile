LUAJIT_REVISION := $(shell cat third-party/luajit.commit)
LUAJIT_BUILD := build/luajit/$(LUAJIT_REVISION)
LUAJIT_SOURCE := $(LUAJIT_BUILD)/source
LUAJIT_PREFIX := $(CURDIR)/$(LUAJIT_BUILD)/install
LUAJIT := $(LUAJIT_PREFIX)/bin/luajit
LUAROCKS ?= luarocks
ROCKSPEC := snowmoon-0.1.0-1.rockspec
ROCK := $(abspath build/rocks/$(basename $(ROCKSPEC)).all.rock)
MNIST_EPOCHS ?= 3
MNIST_OPTIMIZER ?= sgd
GPT_STEPS ?= 128
GPT_DEVICE ?= cpu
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
ASR_CHECKPOINT ?= $(ASR_DATA)/asr-1h.weights
ASR_STEPS ?= 512
ASR_DEVICE ?= cpu

ifeq ($(shell uname -s),Darwin)
export MACOSX_DEPLOYMENT_TARGET ?= 11.0
endif

.PHONY: luajit test test-ml test-cuda test-cuda-compile fuzz stability milestones cuda-bundle mnist tiny-gpt kws-fetch kws-features kws
.PHONY: asr-features asr-train asr-evaluate
.PHONY: rock test-rock
.PHONY: test-cuda-allocator test-cuda-lifetime test-cuda-soak test-cuda-trim test-cuda-slow
luajit: $(LUAJIT_BUILD)/install/.ready

$(LUAJIT_BUILD)/install/.ready:
	mkdir -p "$(LUAJIT_SOURCE)"
	git -C "$(LUAJIT_SOURCE)" init -q
	git -C "$(LUAJIT_SOURCE)" cat-file -e "$(LUAJIT_REVISION)^{commit}" 2>/dev/null || \
		git -C "$(LUAJIT_SOURCE)" fetch --no-tags https://luajit.org/git/luajit.git refs/heads/v2.1
	git -C "$(LUAJIT_SOURCE)" checkout --quiet --detach "$(LUAJIT_REVISION)"
	$(MAKE) -C "$(LUAJIT_SOURCE)" PREFIX="$(LUAJIT_PREFIX)"
	$(MAKE) -C "$(LUAJIT_SOURCE)" PREFIX="$(LUAJIT_PREFIX)" install
	"$(LUAJIT)" -e 'assert(require("ffi").abi("gc64"), "Snowmoon requires GC64")'
	touch "$@"

test: test-ml
	"$(LUAJIT)" tests/overfit.lua

rock: luajit
	mkdir -p build/rocks
	@set -eu; \
		staging=$$(mktemp -d); \
		trap 'rm -rf "$$staging"' EXIT; \
		cp "$(ROCKSPEC)" LICENSE snowmoon.lua "$$staging"; \
		cp -R snowmoon "$$staging"; \
		cd "$$staging"; \
		"$(LUAROCKS)" --lua-dir="$(LUAJIT_PREFIX)" --lua-version=5.1 --tree="$$staging/tree" \
			make --deps-mode=one --pack-binary-rock "$(ROCKSPEC)"; \
		mv "$(notdir $(ROCK))" "$(ROCK)"

test-rock: rock
	@set -eu; \
		staging=$$(mktemp -d); \
		trap 'rm -rf "$$staging"' EXIT; \
		mkdir "$$staging/consumer"; \
		cp examples/quickstart.lua "$$staging/consumer"; \
		cd "$$staging/consumer"; \
		"$(LUAROCKS)" --lua-dir="$(LUAJIT_PREFIX)" --lua-version=5.1 --tree="$$staging/tree" \
			install --deps-mode=one "$(ROCK)"; \
		diff -r "$(CURDIR)/snowmoon" "$$staging/tree/share/lua/5.1/snowmoon"; \
		diff "$(CURDIR)/snowmoon.lua" "$$staging/tree/share/lua/5.1/snowmoon.lua"; \
		unset LUA_INIT LUA_INIT_5_1; \
		LUA_PATH="$$staging/tree/share/lua/5.1/?.lua" LUA_CPATH= "$(LUAJIT)" quickstart.lua "$${ROCK_DEVICE:-cpu}"

test-ml: luajit
	"$(LUAJIT)" -v
	"$(LUAJIT)" tests/runtime.lua
	"$(LUAJIT)" tests/layers.lua
	"$(LUAJIT)" tests/tensor.lua
	"$(LUAJIT)" tests/ops.lua
	"$(LUAJIT)" tests/autograd.lua
	"$(LUAJIT)" tests/saved_versions.lua
	"$(LUAJIT)" tests/gradient_reference.lua
	"$(LUAJIT)" tests/dtype_reference.lua cpu
	"$(LUAJIT)" tests/module_lifetime.lua
	"$(LUAJIT)" tests/training.lua
	"$(LUAJIT)" tests/cuda_allocator.lua
	"$(LUAJIT)" tests/cuda_target.lua
	"$(LUAJIT)" tests/transformer.lua
	"$(LUAJIT)" tests/gpt_reference.lua cpu
	"$(LUAJIT)" tests/audio.lua
	"$(LUAJIT)" -e 'require("tests.jit")("cpu")'
	"$(LUAJIT)" -e 'require("tests.fusion")("cpu")'
	"$(LUAJIT)" -e 'require("tests.bfloat16")("cpu")'
	"$(LUAJIT)" -e 'require("tests.asr")("cpu")'

test-cuda: luajit
	"$(LUAJIT)" tests/cuda.lua
	"$(LUAJIT)" tests/cuda_empty_cache.lua
	"$(LUAJIT)" tests/dtype_reference.lua cuda
	"$(LUAJIT)" tests/fuzz.lua 4 16 9137 cuda
	"$(LUAJIT)" tests/cuda_gpt.lua
	"$(LUAJIT)" tests/gpt_reference.lua cuda
	"$(LUAJIT)" tests/stability.lua cuda

test-cuda-compile: luajit
	"$(LUAJIT)" tests/cuda_compile.lua

test-cuda-allocator: luajit
	"$(LUAJIT)" tests/gpt_allocator.lua cuda

test-cuda-lifetime: luajit
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 1000 200 reload

test-cuda-soak: luajit
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 10000 7500 soak

test-cuda-slow: luajit
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 1000 200 reload 300
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 10000 7500 soak

test-cuda-trim: luajit
	"$(LUAJIT)" tests/cuda_empty_cache.lua
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 1000 200 reload
	"$(LUAJIT)" tests/gpt_allocator.lua cuda 1000 200 trim

cuda-bundle:
	mkdir -p build
	@set -eu; \
		scratch=$$(mktemp -d build/.cuda-bundle.XXXXXX); \
		trap 'rm -rf "$$scratch"' EXIT; \
		COPYFILE_DISABLE=1 tar --no-xattrs -cf "$$scratch/source.tar" Makefile LICENSE third-party/luajit.commit snowmoon.lua snowmoon tests \
		examples/mnist examples/tiny_gpt examples/kws examples/quickstart.lua; \
		gzip -n -c "$$scratch/source.tar" > "$$scratch/source.tar.gz"; \
		mv "$$scratch/source.tar.gz" build/snowmoon-cuda.tar.gz

fuzz: luajit
	"$(LUAJIT)" tests/fuzz.lua "$(FUZZ_SEEDS)" "$(FUZZ_ROUNDS)" "$(FUZZ_START)" "$(FUZZ_DEVICE)"

stability: luajit
	"$(LUAJIT)" tests/stability.lua cpu
	"$(LUAJIT)" tests/performance.lua "$(PERF_BASELINE)"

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
	"$(LUAJIT)" examples/tiny_gpt/tiny_gpt.lua build/tiny-shakespeare.txt "$(GPT_STEPS)" "$(GPT_DEVICE)"

kws-fetch:
	sh examples/kws/fetch_speech_commands.sh "$(KWS_DATA)"

kws-features: luajit kws-fetch
	mkdir -p "$(KWS_FEATURES)"
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" train
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" validation
	"$(LUAJIT)" examples/kws/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" test

kws: luajit
	"$(LUAJIT)" examples/kws/kws.lua "$(KWS_FEATURES)" "$(KWS_STEPS)" "$(KWS_DEVICE)" "$(KWS_EVAL)"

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
	"$(LUAJIT)" examples/asr/asr.lua train "$(ASR_DATA)/train-1h.cache" "$(ASR_CHECKPOINT)" "$(ASR_STEPS)" "$(ASR_DEVICE)"

asr-evaluate: luajit
	"$(LUAJIT)" examples/asr/asr.lua evaluate "$(ASR_DATA)/train-1h.cache" "$(ASR_CHECKPOINT)" "$(ASR_DATA)/test-clean.cache" "$(ASR_DEVICE)"
