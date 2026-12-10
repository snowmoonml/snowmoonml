require("tests.data.audio")
require("tests.nn.conv1d_test")(arg[1] or "cpu")
require("tests.core.memory_test")
print("PASS PCM WAV, FFT, log-mel, Conv1d, and memory scopes")
