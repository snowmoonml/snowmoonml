LUAJIT_REVISION := $(shell cat third-party/luajit.commit)
LUAJIT_BUILD := build/luajit/$(LUAJIT_REVISION)
LUAJIT_SOURCE := $(LUAJIT_BUILD)/source
LUAJIT_PREFIX := $(CURDIR)/$(LUAJIT_BUILD)/install
LUAJIT := $(LUAJIT_PREFIX)/bin/luajit
MNIST_EPOCHS ?= 3
MNIST_OPTIMIZER ?= sgd
GPT_STEPS ?= 128
GPT_DEVICE ?= cpu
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

.PHONY: luajit test-ml test-cuda test-cuda-compile cuda-bundle mnist tiny-gpt kws-fetch kws-features kws
.PHONY: asr-features asr-train asr-evaluate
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

test-ml: luajit
	"$(LUAJIT)" -v
	"$(LUAJIT)" tests/runtime.lua
	"$(LUAJIT)" tests/layers.lua
	"$(LUAJIT)" tests/tensor.lua
	"$(LUAJIT)" tests/ops.lua
	"$(LUAJIT)" tests/autograd.lua
	"$(LUAJIT)" tests/training.lua
	"$(LUAJIT)" tests/cuda_allocator.lua
	"$(LUAJIT)" tests/transformer.lua
	"$(LUAJIT)" tests/audio.lua
	"$(LUAJIT)" -e 'require("tests.jit")("cpu")'
	"$(LUAJIT)" -e 'require("tests.fusion")("cpu")'
	"$(LUAJIT)" -e 'require("tests.bfloat16")("cpu")'
	"$(LUAJIT)" -e 'require("tests.asr")("cpu")'

test-cuda: luajit
	"$(LUAJIT)" tests/cuda.lua

test-cuda-compile: luajit
	"$(LUAJIT)" tests/cuda_compile.lua

cuda-bundle:
	mkdir -p build
	@set -eu; \
		scratch=$$(mktemp -d build/.cuda-bundle.XXXXXX); \
		trap 'rm -rf "$$scratch"' EXIT; \
		COPYFILE_DISABLE=1 tar --no-xattrs -cf "$$scratch/source.tar" Makefile LICENSE third-party/luajit.commit snowmoon.lua snowmoon tests \
			examples/mnist_data.lua examples/shakespeare_data.lua \
			examples/tiny_gpt.lua examples/tiny_gpt_model.lua examples/fetch_shakespeare.sh \
			examples/kws.lua examples/kws_model.lua examples/speech_commands.lua examples/prepare_kws.lua \
			examples/fetch_speech_commands.sh; \
		gzip -n -c "$$scratch/source.tar" > "$$scratch/source.tar.gz"; \
		mv "$$scratch/source.tar.gz" build/snowmoon-cuda.tar.gz

mnist: luajit
	sh examples/fetch_mnist.sh build/mnist
	"$(LUAJIT)" examples/mlp_mnist.lua build/mnist "$(MNIST_EPOCHS)" "$(MNIST_OPTIMIZER)"

tiny-gpt: luajit
	sh examples/fetch_shakespeare.sh build/tiny-shakespeare.txt
	"$(LUAJIT)" examples/tiny_gpt.lua build/tiny-shakespeare.txt "$(GPT_STEPS)" "$(GPT_DEVICE)"

kws-fetch:
	sh examples/fetch_speech_commands.sh "$(KWS_DATA)"

kws-features: luajit kws-fetch
	mkdir -p "$(KWS_FEATURES)"
	"$(LUAJIT)" examples/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" train
	"$(LUAJIT)" examples/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" validation
	"$(LUAJIT)" examples/prepare_kws.lua "$(KWS_DATA)" "$(KWS_FEATURES)" test

kws: luajit
	"$(LUAJIT)" examples/kws.lua "$(KWS_FEATURES)" "$(KWS_STEPS)" "$(KWS_DEVICE)" "$(KWS_EVAL)"

asr-features: luajit
	sh examples/fetch_librispeech.sh "$(ASR_DATA)"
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
			"$(LUAJIT)" examples/prepare_asr.lua "$$source" "$$scratch/$$split.cache" "$$scratch/audio.ffconcat"; \
			mv "$$scratch/$$split.cache" "$$cache"; \
		done

asr-train: luajit
	"$(LUAJIT)" examples/asr.lua train "$(ASR_DATA)/train-1h.cache" "$(ASR_CHECKPOINT)" "$(ASR_STEPS)" "$(ASR_DEVICE)"

asr-evaluate: luajit
	"$(LUAJIT)" examples/asr.lua evaluate "$(ASR_DATA)/train-1h.cache" "$(ASR_CHECKPOINT)" "$(ASR_DATA)/test-clean.cache" "$(ASR_DEVICE)"
