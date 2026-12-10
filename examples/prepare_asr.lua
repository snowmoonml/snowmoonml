local speech = require("examples.librispeech_data")
io.stdout:setvbuf("line")
speech.prepare(assert(arg[1], "expected a LibriSpeech split directory"), assert(arg[2], "expected a cache path"),
    assert(arg[3], "expected a temporary FFmpeg manifest path"))
