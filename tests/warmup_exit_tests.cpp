// Copyright © 2026 PicoMLX.

#include <cstdlib>

#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"

using namespace mlx::core;

int main() {
  auto& d = metal::device(Device::gpu);
  // Register before the first warm-up access to exercise late teardown.
  if (std::atexit([] {
        metal::device(Device::gpu).clear_library("warmup_exit");
        metal::stop_warmup();
      }) != 0) {
    return 1;
  }
  if (!metal::begin_warmup_recording("exit-test")) {
    return 2;
  }
  auto lib =
      d.get_library("warmup_exit", [] { return "kernel void exit_test() {}"; });
  d.get_kernel("exit_test", lib);
  auto profile = metal::finish_warmup_recording();
  d.clear_library("warmup_exit");
  if (!metal::start_warmup("exit-test", profile)) {
    return 3;
  }
  // Exit with both scheduling and preparation allowed to be in flight.
  async_eval(arange(1024, Device::gpu));
  return 0;
}
