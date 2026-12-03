#include <nvtx3/nvToolsExt.h>

void up_push(const char *name) { nvtxRangePushA(name); }
void up_pop(void) { nvtxRangePop(); }
