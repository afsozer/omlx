// SPDX-License-Identifier: Apache-2.0
// Zero-copy, F_NOCACHE 80-byte packed PLE (Engram) reader with fixed userspace
// 4-way LRU cache, static multi-threaded pread pool, and bit-exact NEON BF16
// affine-4 (group_size=32) dequantization into MLX allocator buffers.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <mlx/allocator.h>
#include <mlx/array.h>
#include <mlx/ops.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::ple_staging {
namespace {

constexpr size_t kRowBytes = 80;       // 64B packed u4 + 8B bf16 scales + 8B bf16 biases
constexpr size_t kRowDims = 128;       // 4 groups x 32 elements
constexpr size_t kOutRowBytes = 256;   // 128 x uint16_t (bfloat16)
constexpr size_t kNumStripes = 64;
constexpr uint64_t kEmptyKey = ~uint64_t(0);

// Exact round-to-nearest-even FP32 -> BF16 (matches MLX Metal bfloat16 cast).
static inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

#if defined(__aarch64__)
static inline uint16x4_t f32x4_to_bf16x4_rne(float32x4_t v) {
  uint32x4_t u = vreinterpretq_u32_f32(v);
  uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
  uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);
  uint32x4_t rounded = vaddq_u32(u, bias);
  return vshrn_n_u32(rounded, 16);
}
#endif

// Bit-exact affine 4-bit (group_size=32) dequantization of one 80B PLE row
// into 128 bfloat16 values. Uses non-FMA mul+add to match MLX mx.dequantize.
static inline void dequant_row_80b_to_bf16(const uint8_t* raw, uint16_t* dst) {
  uint16_t sc_u16[4], bi_u16[4];
  std::memcpy(sc_u16, raw + 64, 8);
  std::memcpy(bi_u16, raw + 72, 8);

#if defined(__aarch64__)
  const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
  for (int g = 0; g < 4; ++g) {
    const float32x4_t vsc = vdupq_n_f32(bf16_to_f32(sc_u16[g]));
    const float32x4_t vbi = vdupq_n_f32(bf16_to_f32(bi_u16[g]));
    uint8x16_t packed = vld1q_u8(raw + g * 16);
    uint8x16_t lo = vandq_u8(packed, mask_lo);
    uint8x16_t hi = vshrq_n_u8(packed, 4);
    // Interleave lo/hi so element 2*i is lo[i] and 2*i+1 is hi[i].
    uint8x16x2_t zip = vzipq_u8(lo, hi);
    uint16_t* out_g = dst + g * 32;

    for (int half = 0; half < 2; ++half) {
      uint8x16_t q8 = zip.val[half];
      uint16x8_t q16_lo = vmovl_u8(vget_low_u8(q8));
      uint16x8_t q16_hi = vmovl_u8(vget_high_u8(q8));

      float32x4_t f0 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_lo))), vsc), vbi);
      float32x4_t f1 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_lo))), vsc), vbi);
      float32x4_t f2 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_hi))), vsc), vbi);
      float32x4_t f3 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_hi))), vsc), vbi);

      vst1q_u16(out_g + half * 16 + 0, vcombine_u16(f32x4_to_bf16x4_rne(f0), f32x4_to_bf16x4_rne(f1)));
      vst1q_u16(out_g + half * 16 + 8, vcombine_u16(f32x4_to_bf16x4_rne(f2), f32x4_to_bf16x4_rne(f3)));
    }
  }
#else
  for (int g = 0; g < 4; ++g) {
    float sc = bf16_to_f32(sc_u16[g]);
    float bi = bf16_to_f32(bi_u16[g]);
    const uint8_t* wg = raw + g * 16;
    uint16_t* out_g = dst + g * 32;
    for (int i = 0; i < 16; ++i) {
      uint8_t b = wg[i];
      out_g[2 * i] = f32_to_bf16_rne(static_cast<float>(b & 0x0Fu) * sc + bi);
      out_g[2 * i + 1] = f32_to_bf16_rne(static_cast<float>(b >> 4) * sc + bi);
    }
  }
#endif
}

struct alignas(64) CacheSet {
  uint64_t keys[4];
  uint8_t data[4][kRowBytes];
  uint8_t clock_hand;
  uint8_t ref_bits;
  CacheSet() : clock_hand(0), ref_bits(0) {
    for (int i = 0; i < 4; ++i) keys[i] = kEmptyKey;
  }
};

static inline uint64_t hash_row_id(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Reusable owner-thread MLX buffer pool for common decode sizes (B=1,2,4,6,8).
struct PoolSlot {
  mx::allocator::Buffer buffer;
  void* address = nullptr;
  size_t size = 0;
  bool busy = false;
};

struct BufferPoolState {
  std::mutex mutex;
  std::vector<PoolSlot> slots;
  bool initialized = false;

  ~BufferPoolState() {
    for (auto& s : slots) {
      mx::allocator::allocator().free(s.buffer);
    }
  }

  void ensure_initialized_locked() {
    if (initialized) return;
    initialized = true;
    const size_t common_rows[] = {16, 32, 64, 96, 128};
    slots.reserve(sizeof(common_rows) / sizeof(common_rows[0]) * 6);
    for (size_t rows : common_rows) {
      size_t sz = rows * kOutRowBytes;
      for (int k = 0; k < 6; ++k) {
        auto buf = mx::allocator::allocator().malloc(sz);
        slots.push_back({buf, buf.raw_ptr(), sz, false});
      }
    }
  }

  void release(size_t idx) {
    std::lock_guard<std::mutex> lock(mutex);
    slots[idx].busy = false;
  }
};

struct BufferLease : std::enable_shared_from_this<BufferLease> {
  std::shared_ptr<BufferPoolState> pool;
  size_t slot_index;  // SIZE_MAX means ad-hoc allocation
  mx::allocator::Buffer buffer;
  void* address;
  size_t size;

  BufferLease(
      std::shared_ptr<BufferPoolState> p,
      size_t idx,
      mx::allocator::Buffer b,
      void* addr,
      size_t sz)
      : pool(std::move(p)), slot_index(idx), buffer(b), address(addr), size(sz) {}

  ~BufferLease() {
    if (slot_index != SIZE_MAX && pool) {
      pool->release(slot_index);
    } else if (address != nullptr) {
      mx::allocator::allocator().free(buffer);
    }
  }
};

struct Job {
  std::vector<int64_t> row_ids;
  std::shared_ptr<BufferLease> lease;
  std::atomic<bool> done{false};
  std::atomic<bool> cancelled{false};
  std::mutex wait_mu;
  std::condition_variable wait_cv;
  int error_errno = 0;
  std::string error_msg;

  void cancel() { cancelled.store(true, std::memory_order_release); }
};

// Persistent lightweight worker pool for parallel F_NOCACHE preads.
class PreadPool {
 public:
  explicit PreadPool(int num_threads) {
    num_threads = std::max(1, std::min(num_threads, 16));
    workers_.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this, i]() { worker_loop(i); });
    }
  }

  ~PreadPool() { shutdown(); }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
  }

  // Execute fn(worker_idx, num_workers) across up to max_workers threads.
  template <typename Fn>
  void parallel_for(int active_threads, Fn&& fn) {
    active_threads = std::max(1, std::min(active_threads, static_cast<int>(workers_.size())));
    if (active_threads <= 1) {
      fn(0, 1);
      return;
    }
    std::unique_lock<std::mutex> exec_lock(exec_mu_);
    {
      std::lock_guard<std::mutex> lock(mu_);
      current_fn_ = [&](int tid, int nt) { fn(tid, nt); };
      active_ = active_threads;
      remaining_.store(active_threads, std::memory_order_relaxed);
      ++generation_;
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> done_lock(done_mu_);
    done_cv_.wait(done_lock, [this]() {
      return remaining_.load(std::memory_order_acquire) == 0;
    });
    current_fn_ = nullptr;
  }

  int size() const { return static_cast<int>(workers_.size()); }

 private:
  void worker_loop(int tid) {
    uint64_t my_gen = 0;
    while (true) {
      std::function<void(int, int)> task;
      int nt = 0;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&]() { return stop_ || generation_ != my_gen; });
        if (stop_) return;
        my_gen = generation_;
        if (tid < active_) {
          task = current_fn_;
          nt = active_;
        }
      }
      if (task) {
        task(tid, nt);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dl(done_mu_);
          done_cv_.notify_one();
        }
      }
    }
  }

  std::mutex exec_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::function<void(int, int)> current_fn_;
  uint64_t generation_ = 0;
  int active_ = 0;
  std::atomic<int> remaining_{0};
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

class PackedPleReader {
 public:
  PackedPleReader(const std::string& path, int64_t total_rows, int cache_mb, int num_threads)
      : owner_pid_(::getpid()),
        total_rows_(total_rows),
        pool_state_(std::make_shared<BufferPoolState>()),
        io_pool_(std::max(1, std::min(num_threads, 16))) {
    if (total_rows <= 0) {
      throw std::invalid_argument("total_rows must be positive");
    }
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("open failed for " + path + ": " + std::strerror(errno));
    }
#ifdef F_NOCACHE
    ::fcntl(fd_, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    ::fcntl(fd_, F_RDAHEAD, 0);
#endif
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
      int err = errno;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("fstat failed: " + std::string(std::strerror(err)));
    }
    uint64_t expected = static_cast<uint64_t>(total_rows_) * kRowBytes;
    if (static_cast<uint64_t>(st.st_size) != expected) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error(
          "packed PLE file size mismatch: expected " + std::to_string(expected) +
          ", got " + std::to_string(st.st_size));
    }

    // Power-of-2 set count for 4-way clock cache (~384 B/set, 4 rows/set).
    size_t target_bytes = static_cast<size_t>(std::max(cache_mb, 0)) * 1024ULL * 1024ULL;
    size_t num_sets = 0;
    if (target_bytes >= sizeof(CacheSet) * 64) {
      num_sets = 64;
      while ((num_sets << 1) * sizeof(CacheSet) <= target_bytes) {
        num_sets <<= 1;
      }
    }
    if (num_sets > 0) {
      sets_.resize(num_sets);
      set_mask_ = num_sets - 1;
    }

    // Start single async coordinator thread that drives io_pool_ without blocking
    // the Python/Metal owner thread during Layer 0.
    async_thread_ = std::thread([this]() { async_loop(); });
  }

  ~PackedPleReader() { close(); }

  void close() {
    if (::getpid() != owner_pid_) {
      // Fork child: inherited threads and mutexes do not exist; only close fd.
      if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
      }
      closed_ = true;
      return;
    }
    {
      std::lock_guard<std::mutex> lock(async_mu_);
      if (closed_) return;
      closed_ = true;
      for (auto& job : pending_jobs_) {
        if (job) job->cancel();
      }
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) {
      async_thread_.join();
    }
    std::unique_lock<std::shared_mutex> wlock(rw_mu_);
    io_pool_.shutdown();
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    sets_.clear();
    sets_.shrink_to_fit();
    set_mask_ = 0;
  }

  std::shared_ptr<BufferLease> acquire_buffer(size_t n_rows) {
    size_t sz = n_rows * kOutRowBytes;
    {
      std::lock_guard<std::mutex> lock(pool_state_->mutex);
      pool_state_->ensure_initialized_locked();
      for (size_t i = 0; i < pool_state_->slots.size(); ++i) {
        auto& slot = pool_state_->slots[i];
        if (slot.size == sz && !slot.busy) {
          auto lease = std::make_shared<BufferLease>(
              pool_state_, i, slot.buffer, slot.address, sz);
          slot.busy = true;
          return lease;
        }
      }
    }
    auto buf = mx::allocator::allocator().malloc(sz);
    return std::make_shared<BufferLease>(
        nullptr, SIZE_MAX, buf, buf.raw_ptr(), sz);
  }

  std::shared_ptr<Job> prefetch_async(nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids) {
    size_t n = ids.shape(0);
    if (n == 0) return nullptr;
    auto job = std::make_shared<Job>();
    job->row_ids.assign(ids.data(), ids.data() + n);
    job->lease = acquire_buffer(n);
    async_prefetches_.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(async_mu_);
      if (closed_) {
        throw std::runtime_error("PackedPleReader is closed");
      }
      pending_jobs_.push_back(job);
    }
    async_cv_.notify_one();
    return job;
  }

  mx::array consume(std::shared_ptr<Job> job, const std::vector<int>& out_shape) {
    if (!job) {
      throw std::invalid_argument("Null PLE prefetch job");
    }
    bool already_done = job->done.load(std::memory_order_acquire);
    if (already_done) {
      async_ready_hits_.fetch_add(1, std::memory_order_relaxed);
    } else {
      nb::gil_scoped_release release;
      std::unique_lock<std::mutex> lock(job->wait_mu);
      job->wait_cv.wait(lock, [&]() { return job->done.load(std::memory_order_acquire); });
    }
    if (!job->error_msg.empty()) {
      throw std::runtime_error(job->error_msg);
    }
    std::shared_ptr<BufferLease> lease;
    {
      std::lock_guard<std::mutex> lock(job->wait_mu);
      lease = std::move(job->lease);
    }
    if (!lease) {
      throw std::runtime_error("PLE prefetch job already consumed or cancelled");
    }
    return wrap_lease(std::move(lease), out_shape);
  }

  mx::array gather(
      nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
      const std::vector<int>& out_shape) {
    size_t n = ids.shape(0);
    if (n == 0) {
      mx::Shape sh(out_shape.begin(), out_shape.end());
      return mx::zeros(sh, mx::bfloat16);
    }
    auto lease = acquire_buffer(n);
    std::vector<int64_t> row_ids(ids.data(), ids.data() + n);
    std::string err;
    {
      nb::gil_scoped_release release;
      err = execute_gather(row_ids, static_cast<uint16_t*>(lease->address));
    }
    if (!err.empty()) {
      throw std::runtime_error(err);
    }
    return wrap_lease(std::move(lease), out_shape);
  }

  nb::dict stats() const {
    nb::dict d;
    d["calls"] = calls_.load(std::memory_order_relaxed);
    d["rows_total"] = rows_total_.load(std::memory_order_relaxed);
    d["cache_hits"] = cache_hits_.load(std::memory_order_relaxed);
    d["cache_misses"] = cache_misses_.load(std::memory_order_relaxed);
    d["pread_calls"] = pread_calls_.load(std::memory_order_relaxed);
    d["pread_bytes"] = pread_bytes_.load(std::memory_order_relaxed);
    d["async_prefetches"] = async_prefetches_.load(std::memory_order_relaxed);
    d["async_ready_hits"] = async_ready_hits_.load(std::memory_order_relaxed);
    d["cache_sets"] = sets_.size();
    d["cache_bytes"] = sets_.size() * sizeof(CacheSet);
    return d;
  }

 private:
  mx::array wrap_lease(std::shared_ptr<BufferLease> lease, const std::vector<int>& out_shape) {
    size_t count = 1;
    for (int d : out_shape) {
      if (d <= 0) throw std::invalid_argument("Invalid PLE output shape");
      count *= static_cast<size_t>(d);
    }
    if (count * sizeof(uint16_t) != lease->size) {
      throw std::invalid_argument("PLE output shape byte mismatch");
    }
    auto buf = lease->buffer;
    return mx::array(
        mx::allocator::Data(buf, [lease = std::move(lease)](mx::allocator::Buffer) {}),
        mx::Shape(out_shape.begin(), out_shape.end()),
        mx::bfloat16);
  }

  bool cache_lookup(uint64_t row_id, uint8_t* out_raw) {
    if (sets_.empty()) return false;
    size_t sidx = static_cast<size_t>(hash_row_id(row_id)) & set_mask_;
    std::lock_guard<std::mutex> lock(stripes_[sidx & (kNumStripes - 1)]);
    auto& set = sets_[sidx];
    for (int w = 0; w < 4; ++w) {
      if (set.keys[w] == row_id) {
        std::memcpy(out_raw, set.data[w], kRowBytes);
        set.ref_bits |= static_cast<uint8_t>(1u << w);
        return true;
      }
    }
    return false;
  }

  void cache_insert(uint64_t row_id, const uint8_t* raw) {
    if (sets_.empty()) return;
    size_t sidx = static_cast<size_t>(hash_row_id(row_id)) & set_mask_;
    std::lock_guard<std::mutex> lock(stripes_[sidx & (kNumStripes - 1)]);
    auto& set = sets_[sidx];
    for (int w = 0; w < 4; ++w) {
      if (set.keys[w] == row_id || set.keys[w] == kEmptyKey) {
        set.keys[w] = row_id;
        std::memcpy(set.data[w], raw, kRowBytes);
        set.ref_bits |= static_cast<uint8_t>(1u << w);
        return;
      }
    }
    // 4-way CLOCK replacement.
    while (true) {
      uint8_t h = set.clock_hand & 3u;
      set.clock_hand = static_cast<uint8_t>((h + 1u) & 3u);
      if ((set.ref_bits & (1u << h)) == 0) {
        set.keys[h] = row_id;
        std::memcpy(set.data[h], raw, kRowBytes);
        set.ref_bits |= static_cast<uint8_t>(1u << h);
        return;
      }
      set.ref_bits &= static_cast<uint8_t>(~(1u << h));
    }
  }

  std::string pread_exact(uint64_t row_id, uint8_t* dst) {
    off_t off = static_cast<off_t>(row_id) * static_cast<off_t>(kRowBytes);
    size_t got = 0;
    while (got < kRowBytes) {
      ssize_t n = ::pread(fd_, dst + got, kRowBytes - got, off + static_cast<off_t>(got));
      if (n < 0) {
        if (errno == EINTR) continue;
        return std::string("PLE pread error: ") + std::strerror(errno);
      }
      if (n == 0) {
        return "PLE short read at row " + std::to_string(row_id);
      }
      got += static_cast<size_t>(n);
    }
    return {};
  }

  std::string execute_gather(const std::vector<int64_t>& row_ids, uint16_t* dst_bf16) {
    std::shared_lock<std::shared_mutex> rlock(rw_mu_);
    const size_t n = row_ids.size();
    calls_.fetch_add(1, std::memory_order_relaxed);
    rows_total_.fetch_add(n, std::memory_order_relaxed);

    if (fd_ < 0) return "PackedPleReader is closed";

    // Validate & probe cache.
    struct MissRef {
      uint64_t row_id;
      uint32_t out_idx;
    };
    std::vector<MissRef> misses;
    misses.reserve(n);
    uint8_t tmp_raw[kRowBytes];
    size_t hits = 0;

    for (size_t i = 0; i < n; ++i) {
      int64_t rid = row_ids[i];
      if (rid < 0 || rid >= total_rows_) {
        return "PLE row index out of range: " + std::to_string(rid);
      }
      uint64_t urid = static_cast<uint64_t>(rid);
      if (cache_lookup(urid, tmp_raw)) {
        dequant_row_80b_to_bf16(tmp_raw, dst_bf16 + i * kRowDims);
        ++hits;
      } else {
        misses.push_back({urid, static_cast<uint32_t>(i)});
      }
    }

    cache_hits_.fetch_add(hits, std::memory_order_relaxed);
    if (misses.empty()) return {};

    // Sort misses by row_id so duplicate rows are read once and NVMe sees ascending offsets.
    std::sort(misses.begin(), misses.end(), [](const MissRef& a, const MissRef& b) {
      return a.row_id < b.row_id;
    });

    struct UniqueMiss {
      uint64_t row_id;
      uint32_t start;
      uint32_t count;
    };
    std::vector<UniqueMiss> unique_misses;
    unique_misses.reserve(misses.size());
    for (size_t i = 0; i < misses.size();) {
      size_t j = i + 1;
      while (j < misses.size() && misses[j].row_id == misses[i].row_id) ++j;
      unique_misses.push_back({misses[i].row_id, static_cast<uint32_t>(i), static_cast<uint32_t>(j - i)});
      i = j;
    }

    const size_t u_count = unique_misses.size();
    cache_misses_.fetch_add(misses.size(), std::memory_order_relaxed);
    pread_calls_.fetch_add(u_count, std::memory_order_relaxed);
    pread_bytes_.fetch_add(u_count * kRowBytes, std::memory_order_relaxed);

    // Parallel F_NOCACHE pread + cache insert + NEON BF16 decode.
    std::atomic<size_t> next_idx{0};
    std::mutex err_mu;
    std::string first_err;
    int threads = static_cast<int>(std::min<size_t>(u_count, static_cast<size_t>(io_pool_.size())));

    io_pool_.parallel_for(threads, [&](int, int) {
      uint8_t raw[kRowBytes];
      uint16_t decoded[kRowDims];
      while (true) {
        size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= u_count) break;
        const auto& um = unique_misses[idx];
        std::string err = pread_exact(um.row_id, raw);
        if (!err.empty()) {
          std::lock_guard<std::mutex> lock(err_mu);
          if (first_err.empty()) first_err = std::move(err);
          continue;
        }
        cache_insert(um.row_id, raw);
        if (um.count == 1) {
          dequant_row_80b_to_bf16(raw, dst_bf16 + static_cast<size_t>(misses[um.start].out_idx) * kRowDims);
        } else {
          dequant_row_80b_to_bf16(raw, decoded);
          for (uint32_t k = 0; k < um.count; ++k) {
            std::memcpy(
                dst_bf16 + static_cast<size_t>(misses[um.start + k].out_idx) * kRowDims,
                decoded,
                kOutRowBytes);
          }
        }
      }
    });

    return first_err;
  }

  void async_loop() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(async_mu_);
        async_cv_.wait(lock, [&]() { return closed_ || !pending_jobs_.empty(); });
        if (pending_jobs_.empty()) {
          if (closed_) return;
          continue;
        }
        job = std::move(pending_jobs_.front());
        pending_jobs_.erase(pending_jobs_.begin());
      }
      if (job->cancelled.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(job->wait_mu);
        job->lease.reset();
        job->error_msg = "PLE prefetch job cancelled";
        job->done.store(true, std::memory_order_release);
      } else {
        job->error_msg = execute_gather(job->row_ids, static_cast<uint16_t*>(job->lease->address));
        std::lock_guard<std::mutex> lock(job->wait_mu);
        job->done.store(true, std::memory_order_release);
      }
      job->wait_cv.notify_all();
    }
  }

  pid_t owner_pid_ = 0;
  std::shared_mutex rw_mu_;
  int fd_ = -1;
  int64_t total_rows_ = 0;
  std::vector<CacheSet> sets_;
  size_t set_mask_ = 0;
  std::mutex stripes_[kNumStripes];

  std::shared_ptr<BufferPoolState> pool_state_;
  PreadPool io_pool_;

  std::mutex async_mu_;
  std::condition_variable async_cv_;
  std::vector<std::shared_ptr<Job>> pending_jobs_;
  bool closed_ = false;
  std::thread async_thread_;

  std::atomic<uint64_t> calls_{0};
  std::atomic<uint64_t> rows_total_{0};
  std::atomic<uint64_t> cache_hits_{0};
  std::atomic<uint64_t> cache_misses_{0};
  std::atomic<uint64_t> pread_calls_{0};
  std::atomic<uint64_t> pread_bytes_{0};
  std::atomic<uint64_t> async_prefetches_{0};
  std::atomic<uint64_t> async_ready_hits_{0};
};

}  // namespace

NB_MODULE(_ext, m) {
  m.doc() = "F_NOCACHE 80B packed PLE reader with userspace 4-way clock LRU";
  m.def(
      "abi_probe",
      [](const mx::array& a) { return static_cast<int64_t>(a.size()); },
      nb::arg("a"));
  nb::class_<Job>(m, "Job").def("cancel", &Job::cancel);
  nb::class_<PackedPleReader>(m, "Reader")
      .def(
          nb::init<const std::string&, int64_t, int, int>(),
          nb::arg("path"),
          nb::arg("total_rows"),
          nb::arg("cache_mb") = 128,
          nb::arg("num_threads") = 8)
      .def("gather", &PackedPleReader::gather, nb::arg("indices"), nb::arg("shape"))
      .def("prefetch_async", &PackedPleReader::prefetch_async, nb::arg("indices"))
      .def("consume", &PackedPleReader::consume, nb::arg("job"), nb::arg("shape"))
      .def("stats", &PackedPleReader::stats)
      .def("close", &PackedPleReader::close);
}

}  // namespace omlx::ple_staging
