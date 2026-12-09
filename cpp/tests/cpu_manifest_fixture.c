#include "iree/hal/local/executable_library.h"

static int fixture_dispatch(
    const iree_hal_executable_environment_v0_t *environment,
    const iree_hal_executable_dispatch_state_v0_t *dispatch_state,
    const iree_hal_executable_workgroup_state_v0_t *workgroup_state) {
  (void)environment;
  (void)dispatch_state;
  (void)workgroup_state;
  return 0;
}

// The null sentinel is outside the export count but inside the backing arrays.
static const char *const names[] = {"fixture_dispatch_first",
                                    "fixture_dispatch_second", NULL};
static const iree_hal_executable_dispatch_v0_t dispatches[] = {
    fixture_dispatch, fixture_dispatch, NULL};
static const iree_hal_executable_dispatch_attrs_v0_t attrs[] = {
    {.workgroup_size_x = 1, .workgroup_size_y = 1, .workgroup_size_z = 1},
    {.workgroup_size_x = 1, .workgroup_size_y = 1, .workgroup_size_z = 1},
};
static const iree_hal_executable_library_header_t header = {
    .version = IREE_HAL_EXECUTABLE_LIBRARY_VERSION_LATEST,
    .name = "cpu_manifest_fixture",
};
static iree_hal_executable_library_v0_t library = {
    .header = &header,
    .exports = {.count = 2, .ptrs = dispatches, .attrs = attrs, .names = names},
};

__attribute__((visibility("default")))
const iree_hal_executable_library_header_t **
iree_hal_executable_library_query(
    iree_hal_executable_library_version_t max_version,
    const iree_hal_executable_environment_v0_t *environment) {
  (void)environment;
  return max_version >= header.version ? &library.header : NULL;
}
