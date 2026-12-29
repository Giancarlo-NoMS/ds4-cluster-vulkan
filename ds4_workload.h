#ifndef DS4_WORKLOAD_H
#define DS4_WORKLOAD_H

#include "ds4.h"

/* Apply the process-local policy used by intensive graph/Vulkan workloads.
 * It is a no-op on platforms/builds where the Linux desktop policy does not
 * apply. The call is idempotent and must happen before worker threads start. */
void ds4_apply_desktop_workload_policy(ds4_backend backend);

#endif
