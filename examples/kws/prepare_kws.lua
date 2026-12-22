-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local speech = require("examples.kws.speech_commands")
io.stdout:setvbuf("line")
speech.prepare(assert(arg[1], "expected WAV directory"), assert(arg[2], "expected feature directory"),
    assert(arg[3], "expected train, validation, or test split"))
