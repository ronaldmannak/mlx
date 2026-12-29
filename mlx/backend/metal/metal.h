// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <string>
#include <unordered_map>
#include <variant>

#include "mlx/api.h"

namespace mlx::core::metal {

// A profile contains shader source. Only record trusted workloads. Keep the
// digest in trusted storage, separate from the cached bytes.
struct WarmupProfile {
  std::string bytes;
  std::string sha256;
};

// Set key to the model revision, quantization and execution configuration.
// Start recording before the first operation. Only cache misses are recorded.
MLX_API bool begin_warmup_recording(const std::string& key) noexcept;
MLX_API WarmupProfile finish_warmup_recording() noexcept;

// Returns false if validation or scheduling fails. No operation waits for a
// worker. Call stop_warmup to cancel pending work and free unused candidates.
MLX_API bool start_warmup(
    const std::string& key,
    const WarmupProfile& profile,
    unsigned workers = 4) noexcept;
MLX_API void stop_warmup() noexcept;

/* Check if the Metal backend is available. */
MLX_API bool is_available();

/* Check if MLX kernels can use the GPU neural accelerators (NAX). */
MLX_API bool is_nax_available();

/** Capture a GPU trace, saving it to an absolute file `path` */
MLX_API void start_capture(std::string path = "");
MLX_API void stop_capture();

/** Get information about the GPU and system settings. */
MLX_API const
    std::unordered_map<std::string, std::variant<std::string, size_t>>&
    device_info();

/* Set a custom path to mlx.metallib. Must be called before any MLX operation.
 */
MLX_API void set_metallib_path(const std::string& path);
MLX_API const std::string& get_metallib_path();

} // namespace mlx::core::metal
