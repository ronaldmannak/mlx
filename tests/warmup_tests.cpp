// Copyright © 2026 PicoMLX.

#include "doctest/doctest.h"

#include "mlx/backend/metal/device.h"
#include "mlx/config.h"

using namespace mlx::core;

TEST_CASE("Metal warm-up validates profiles and falls back to demand builds") {
  auto& d = metal::device(Device::gpu);
  constexpr auto key = "test-model-v1";
  constexpr auto name = "test_warmup_lib";
  struct Reset {
    ~Reset() {
      metal::stop_warmup();
      metal::finish_warmup_recording();
      metal::device(Device::gpu).clear_library("test_warmup_lib");
    }
  } reset;

  auto first = []() { return "kernel void warm_a() {}"; };
  auto other = []() { return "kernel void warm_b() {}"; };
  REQUIRE(metal::begin_warmup_recording(key));
  CHECK_FALSE(metal::begin_warmup_recording(key));
  REQUIRE(d.get_kernel("warm_a", d.get_library(name, first)) != nullptr);
  auto profile = metal::finish_warmup_recording();
  REQUIRE_FALSE(profile.bytes.empty());
  CHECK_EQ(profile.sha256.size(), 64);
  d.clear_library(name);

  CHECK_FALSE(metal::start_warmup("test-model-v2", profile));
  CHECK_FALSE(metal::start_warmup(key, profile, 0));
  CHECK_FALSE(metal::start_warmup(key, profile, 5));
  auto invalid = profile;
  invalid.bytes.back() ^= 1;
  CHECK_FALSE(metal::start_warmup(key, invalid));
  invalid.bytes.pop_back();
  CHECK_FALSE(metal::start_warmup(key, invalid));
  {
    auto disabled = config::scoped_update({{"MLX_METAL_RUNTIME_COMPILE", 0}});
    CHECK_FALSE(metal::start_warmup(key, profile));
  }

  REQUIRE(metal::start_warmup(key, profile, 1));
  CHECK_FALSE(metal::start_warmup(key, profile));
  // The same library name can refer to a new program.
  REQUIRE(d.get_kernel("warm_b", d.get_library(name, other)) != nullptr);
  d.clear_library(name);
  REQUIRE(d.get_kernel("warm_a", d.get_library(name, first)) != nullptr);
  metal::stop_warmup();
  metal::stop_warmup();
  CHECK(d.get_kernel("warm_a", d.get_library(name, first)) != nullptr);
}
