require("tests.data.audio")
require("tests.nn.conv1d")(arg[1] or "cpu")
require("tests.memory_scope")
print("PASS PCM WAV, FFT, log-mel, Conv1d, and memory scopes")
