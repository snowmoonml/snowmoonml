#include <nvtx3/nvToolsExt.h>

void snowmoon_range_push(const char *name) { nvtxRangePushA(name); }
void snowmoon_range_pop(void) { nvtxRangePop(); }
