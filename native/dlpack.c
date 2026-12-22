// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <stdlib.h>

struct sm_dlpack_legacy;
struct sm_dlpack_versioned;

/* A consumer may release the allocation on any thread. */
void snowmoon_dlpack_free_legacy(struct sm_dlpack_legacy *tensor) {
    free(tensor);
}

void snowmoon_dlpack_free_versioned(struct sm_dlpack_versioned *tensor) {
    free(tensor);
}
