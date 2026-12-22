// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <nvtx3/nvToolsExt.h>

void snowmoon_range_push(const char *name) { nvtxRangePushA(name); }
void snowmoon_range_pop(void) { nvtxRangePop(); }
