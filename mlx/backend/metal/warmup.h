// Copyright © 2026 PicoMLX.

#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <sys/sysctl.h>

#include <atomic>
#include <cstring>
#include <future>
#include <string_view>

#include "mlx/backend/metal/device.h"

namespace mlx::core::metal {

// Only the slow paths in Device consult this cache. Workers never acquire
// the locks that protect live libraries and kernels.
class MetalWarmup {
  using Library = NS::SharedPtr<MTL::Library>;
  using Pipeline = NS::SharedPtr<MTL::ComputePipelineState>;
  static constexpr size_t max_bytes = 32 << 20;
  static constexpr size_t max_source = 2 << 20;
  static constexpr size_t max_name = 4096;
  static constexpr size_t max_libs = 512;
  static constexpr size_t max_pipes = 2048;
  static constexpr size_t max_args = 64;
  static constexpr uint32_t version = 1;

  static std::string digest(std::string_view data) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), hash);
    std::string hex;
    for (auto byte : hash) {
      constexpr char digits[] = "0123456789abcdef";
      hex += digits[byte >> 4];
      hex += digits[byte & 15];
    }
    return hex;
  }

  static void check(bool ok) {
    if (!ok) {
      throw std::invalid_argument("Invalid Metal warm-up profile");
    }
  }

  static void put(std::string& out, uint32_t n) {
    out.append(reinterpret_cast<const char*>(&n), sizeof(n));
  }

  static void put(std::string& out, const std::string& s) {
    put(out, s.size());
    out += s;
  }

  struct Reader {
    std::string_view data;

    uint32_t number(size_t limit = UINT32_MAX) {
      check(data.size() >= 4);
      uint32_t n;
      std::memcpy(&n, data.data(), 4);
      data.remove_prefix(4);
      check(n <= limit);
      return n;
    }

    std::string str(size_t limit = max_name) {
      auto size = number(limit);
      check(size <= data.size());
      std::string s(data.substr(0, size));
      data.remove_prefix(size);
      return s;
    }
  };

  static std::string image_id() {
    Dl_info info{};
    check(dladdr(reinterpret_cast<const void*>(&image_id), &info) != 0);
    auto header = static_cast<const mach_header_64*>(info.dli_fbase);
    check(header && header->magic == MH_MAGIC_64);
    auto cmd = reinterpret_cast<const char*>(header + 1);
    for (uint32_t i = 0; i < header->ncmds; ++i) {
      auto load = reinterpret_cast<const load_command*>(cmd);
      if (load->cmd == LC_UUID) {
        auto id = reinterpret_cast<const uuid_command*>(cmd);
        return {reinterpret_cast<const char*>(id->uuid), sizeof(id->uuid)};
      }
      cmd += load->cmdsize;
    }
    throw std::runtime_error("Missing MLX build UUID");
  }

  static std::string identity(Device& d, const std::string& key) {
    char os[128]{};
    size_t size = sizeof(os);
    check(
        !key.empty() && key.size() <= max_name &&
        sysctlbyname("kern.osversion", os, &size, nullptr, 0) == 0);
    std::string id = "MLXMetal";
    put(id, version);
    put(id, image_id());
    put(id, std::string(os, size));
    put(id, std::to_string(d.mtl_device()->registryID()));
    put(id, d.get_architecture());
    put(id, get_metallib_path());
    put(id, key);
    return id;
  }

  struct Recipe {
    std::string name;
    uint32_t mode = 0;
    std::string source;
    std::vector<std::string> functions;
    Library library;
    std::unordered_map<std::string, Pipeline> pipelines;
    bool cleared = false;
  };

  Device& device_;
  std::mutex mutex_;
  const bool recording_;
  const std::string id_;
  std::vector<Recipe> recipes_;
  size_t bytes_ = 0;
  size_t count_ = 0;
  std::atomic<bool> cancelled_{false};
  std::atomic<size_t> next_{0};
  std::vector<std::future<void>> workers_;

  struct Function {
    std::string base;
    std::string hash;
    std::vector<uint32_t> values;
    MTLFCList constants;

    explicit Function(const std::string& key) {
      Reader r{key};
      base = r.str();
      hash = r.str();
      check(!base.empty() && !hash.empty());
      values.resize(r.number(max_args));
      for (auto& value : values) {
        auto type = MTL::DataType(r.number());
        auto index = r.number(65535);
        check(type == MTL::DataTypeBool || type == MTL::DataTypeInt);
        value = r.number(type == MTL::DataTypeBool ? 1 : UINT32_MAX);
        constants.emplace_back(&value, type, index);
      }
      check(r.data.empty());
    }
  };

  static std::string function_key(
      const std::string& base,
      const std::string& hash,
      const MTLFCList& args) {
    check(
        base.size() <= max_name && hash.size() <= max_name &&
        args.size() <= max_args);
    std::string key;
    put(key, base);
    put(key, hash);
    put(key, args.size());
    for (auto [ptr, type, index] : args) {
      check(
          ptr && index <= 65535 &&
          (type == MTL::DataTypeBool || type == MTL::DataTypeInt));
      uint32_t value = 0;
      std::memcpy(&value, ptr, type == MTL::DataTypeBool ? sizeof(bool) : 4);
      put(key, type);
      put(key, index);
      put(key, value);
    }
    return key;
  }

  void decode(const WarmupProfile& profile) {
    check(
        profile.bytes.size() <= max_bytes && profile.sha256.size() == 64 &&
        digest(profile.bytes) == profile.sha256);
    Reader r{profile.bytes};
    check(r.str(max_bytes) == id_);
    recipes_.resize(r.number(max_libs));
    check(!recipes_.empty());
    for (auto& entry : recipes_) {
      entry.name = r.str();
      entry.mode = r.number(2);
      entry.source = r.str(max_source);
      check((&entry == &recipes_.front()) == entry.source.empty());
      entry.functions.resize(r.number(max_pipes - count_));
      count_ += entry.functions.size();
      for (auto& key : entry.functions) {
        key = r.str(3 * max_name);
        (void)Function(key);
      }
    }
    check(r.data.empty() && (count_ || recipes_.size() > 1));
  }

  WarmupProfile encode() {
    std::lock_guard lock(mutex_);
    if (!count_ && recipes_.size() == 1) {
      return {};
    }
    std::string out;
    put(out, id_);
    put(out, recipes_.size());
    for (auto& entry : recipes_) {
      put(out, entry.name);
      put(out, entry.mode);
      put(out, entry.source);
      put(out, entry.functions.size());
      for (auto& key : entry.functions) {
        put(out, key);
      }
    }
    check(out.size() <= max_bytes);
    auto hash = digest(out);
    return {std::move(out), std::move(hash)};
  }

  void prepare(Recipe& entry) {
    auto pool = new_scoped_memory_pool();
    auto lib = entry.source.empty()
        ? device_.default_library_
        : device_.build_library_(
              entry.source, fast::CompileOptions(entry.mode));
    {
      std::lock_guard lock(mutex_);
      if (entry.cleared) {
        return;
      }
      entry.library = lib;
    }
    for (auto& key : entry.functions) {
      if (cancelled_) {
        break;
      }
      try {
        Function f(key);
        auto fn = device_.get_function_(f.base, f.hash, f.constants, lib.get());
        auto pso = device_.get_kernel_(f.hash, fn.get());
        std::lock_guard lock(mutex_);
        if (entry.cleared) {
          return;
        }
        entry.pipelines.try_emplace(key, std::move(pso));
      } catch (...) {
        // A missing specialization does not invalidate the library.
      }
    }
  }

  void work() noexcept {
    while (!cancelled_) {
      auto i = next_.fetch_add(1);
      if (i >= recipes_.size()) {
        break;
      }
      try {
        prepare(recipes_[i]);
      } catch (...) {
        // Demand compilation reports errors for required kernels.
      }
    }
  }

  struct State {
    std::mutex mutex;
    std::shared_ptr<MetalWarmup> current;
  };

  static State& state() {
    // Scheduler threads can still call current() during static destruction.
    // Keep the state alive for the same lifetime as the Metal device.
    static auto* value = new State;
    return *value;
  }

  MetalWarmup(Device& d, const std::string& key, bool recording)
      : device_(d), recording_(recording), id_(identity(d, key)) {}

 public:
  ~MetalWarmup() {
    cancelled_ = true;
    for (auto& worker : workers_) {
      worker.wait();
    }
  }

  static std::shared_ptr<MetalWarmup> current(Device& d) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    return s.current && &s.current->device_ == &d ? s.current : nullptr;
  }

  static bool start(
      const std::string& key,
      const WarmupProfile* profile,
      unsigned workers) noexcept {
    try {
      check(workers && workers <= 4);
      auto& d = device(mlx::core::Device::gpu);
      auto w = std::shared_ptr<MetalWarmup>(new MetalWarmup(d, key, !profile));
      if (profile) {
        w->decode(*profile);
      } else {
        w->recipes_.emplace_back().library = d.default_library_;
      }
      auto& s = state();
      std::lock_guard lock(s.mutex);
      if (s.current) {
        return false;
      }
      if (profile) {
        for (unsigned i = 0; i < workers; ++i) {
          w->workers_.push_back(
              std::async(std::launch::async, &MetalWarmup::work, w.get()));
        }
      }
      s.current = std::move(w);
      return true;
    } catch (...) {
      return false;
    }
  }

  static WarmupProfile finish(bool recording) noexcept {
    try {
      auto& s = state();
      std::shared_ptr<MetalWarmup> w;
      {
        std::lock_guard lock(s.mutex);
        if (!s.current || s.current->recording_ != recording) {
          return {};
        }
        w = std::move(s.current);
      }
      if (recording) {
        return w->encode();
      }
      w->cancelled_ = true;
      for (auto& worker : w->workers_) {
        worker.wait();
      }
    } catch (...) {
    }
    return {};
  }

  Library lookup(const std::string& name, int mode, const std::string& src) {
    if (!recording_) {
      std::lock_guard lock(mutex_);
      for (auto& e : recipes_) {
        if (e.library && !e.cleared && e.name == name && e.mode == mode &&
            e.source == src && !src.empty()) {
          return e.library;
        }
      }
    }
    return {};
  }

  void record(
      const std::string& name,
      int mode,
      const std::string& src,
      const Library& lib) noexcept {
    if (!recording_ || src.empty() || src.size() > max_source ||
        name.size() > max_name) {
      return;
    }
    try {
      std::lock_guard lock(mutex_);
      if (recipes_.size() < max_libs &&
          bytes_ + src.size() + name.size() <= max_bytes) {
        recipes_.push_back({name, uint32_t(mode), src, {}, lib, {}, false});
        bytes_ += src.size() + name.size();
      }
    } catch (...) {
    }
  }

  void invalidate(const std::string& name) {
    std::lock_guard lock(mutex_);
    for (auto& e : recipes_) {
      if (!e.source.empty() && e.name == name) {
        e.cleared = true;
        e.pipelines.clear();
        e.library.reset();
      }
    }
  }

  Pipeline pipeline(
      MTL::Library* lib,
      const std::string& base,
      const std::string& hash,
      const MTLFCList& args) noexcept {
    try {
      auto key = function_key(base, hash, args);
      std::lock_guard lock(mutex_);
      for (auto& e : recipes_) {
        if (!e.cleared && e.library.get() == lib) {
          if (recording_) {
            if (count_ < max_pipes && bytes_ + key.size() <= max_bytes) {
              bytes_ += key.size();
              e.functions.push_back(std::move(key));
              ++count_;
            }
          } else if (auto it = e.pipelines.find(key); it != e.pipelines.end()) {
            return it->second;
          }
          break;
        }
      }
    } catch (...) {
    }
    return {};
  }
};

} // namespace mlx::core::metal
