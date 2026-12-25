// Device memory on the Dataflow backend (DataflowDeviceMemory.h): the Blocks and storages of
// device tensors, and a device input's push and pulled tensors, which instantiate the port's push
// funnel and use the codec here so that DataflowRun.cpp compiles neither for a device.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowDeviceMemory.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/SimaaiGstCompat.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowTensorCodec.h"

#include <gst/allocators/gstdmabuf.h>
#include <gst/gst.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

namespace simaai::neat::runtime::dataflow_device {

namespace {

namespace codec = dataflow_codec;

// The holder of every device wrap with a CPU address (wrap_tensor, wrap_frame): the pushed
// tensor's storage and the mapping its CPU address comes from, a read map of the storage (a port
// of bounded shape) or Core's own mmap of its DMA-BUF (MappedWraps), or none where the storage
// has the address already (Core's own device memory: wrap_own). The pull takes `storage`; the
// mapping ends with the last drop of the Block, before the storage is released. A message wrapped
// by its descriptor alone holds the pushed tensor's TensorBuffer itself, as a host wrap does, and
// no mapping.
// A lent push (DataflowPushItem::lent) leaves `storage` empty: an operator keeps the holder of a
// buffer it admitted long after the frame, and may keep the memory for it, but not the tensor.
struct DeviceAllocation;
struct WrapHold {
  std::shared_ptr<TensorBuffer> storage;
  std::shared_ptr<DeviceAllocation> memory; ///< lent: Core's own memory
  std::weak_ptr<TensorBuffer> lent; ///< lent: the tensor's storage, which the Run holds meanwhile
  std::int64_t byte_offset = 0;
  Mapping mapping;
};

// The map_fn of a pulled slot's storage: the slot's own mapping, for reading. One type, so that a
// push recognises a tensor that leases a slot of a device pool (never wrapped) by it, as the
// codec's SlotLeaseMapper marks a host slot's lease. The pulled tensor is read-only: a CPU write
// needs the pool's write epoch, which only a push holds. Never wrapped: an operator that admitted
// a wrapped buffer keeps its holder after the frame (up to soc_context.h's held_buffers of them),
// which would keep that many of the other Run's slots from its pool.
struct SlotMapper {
  std::shared_ptr<void>
      holder; ///< the storage's holder: a copy of the Message, which keeps the slot
  void* data = nullptr;
  std::size_t size = 0;
  Mapping operator()(MapMode mode) const {
    Mapping mapping;
    if (mode == MapMode::Read) {
      mapping.data = data;
      mapping.size_bytes = size;
      mapping.keepalive = holder;
    }
    return mapping;
  }
};

Device device_of(df::MemoryKind kind) {
  return {kind == df::MemoryKind::Dms0 ? DeviceType::MLA : DeviceType::DSP, 0};
}

std::uint64_t target_flags_of(df::MemoryKind kind) {
  return static_cast<std::uint64_t>(kind == df::MemoryKind::Dms0 ? GST_SIMAAI_MEMORY_TARGET_DMS0
                                                                 : GST_SIMAAI_MEMORY_TARGET_EV74);
}

// The DMA-BUF of a GstSample's storage: its one memory, when it is a standard DMA-BUF. Such a
// tensor came from a GStreamer object the application made (this backend makes none).
[[gnu::cold, gnu::noinline]] bool gst_device_memory(const TensorBuffer& storage,
                                                    DeviceMemory& out) {
  auto* sample = static_cast<GstSample*>(storage.holder.get());
  GstBuffer* buffer = sample && GST_IS_SAMPLE(sample) ? gst_sample_get_buffer(sample) : nullptr;
  if (!buffer || gst_buffer_n_memory(buffer) != 1U) {
    return false;
  }
  GstMemory* memory = gst_buffer_peek_memory(buffer, 0U);
  if (!memory || !gst_is_dmabuf_memory(memory)) {
    return false;
  }
  gsize offset = 0;
  const gsize size = gst_memory_get_sizes(memory, &offset, nullptr);
  out.fd = gst_dmabuf_memory_get_fd(memory);
  out.fd_offset = static_cast<std::size_t>(offset);
  out.size = static_cast<std::size_t>(size);
  return out.fd >= 0;
}

// ---- Core's own device memory (make_device_storage) ------------------------------------------

// One allocation of the runtime's source. The storage made of it holds a lease of it
// (DeviceAllocationCache::lease): when the last holder of the lease (the storage, a Mapping of it,
// a Block that backs a slot with the storage) drops it, the allocation goes back to the cache, for
// the next storage. It ends when the cache and every operator that admitted it let it go; one whose
// write epoch did not end goes to the source's quarantine.
struct DeviceAllocation : std::enable_shared_from_this<DeviceAllocation> {
  df::Block block;
  std::atomic<bool> lost{false};
  // The holders of this memory's wraps that are alive (wrap_own), one per storage and offset: a
  // wrap of the same tensor again carries the same holder, as the runtime's operators know a
  // wrapped buffer they admitted by it. Weak: only the wraps keep them.
  std::mutex wraps_mu;
  std::vector<std::weak_ptr<WrapHold>> wraps;
  DeviceAllocation() = default;
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
  ~DeviceAllocation();
};

// The map_fn of Core's own device storage. A write map is the Runner's write epoch, ended (the
// cache clean) by the Mapping's end; a second writer at once is refused (an empty Mapping), as a
// GStreamer memory refuses a second exclusive map. A read map is the CPU's own view: only the CPU
// writes this memory (a device reads it), so the view is current. One type, so that device_memory
// finds the Block by it.
struct BlockMapper {
  std::shared_ptr<DeviceAllocation> allocation;
  std::size_t size = 0; ///< the storage's bytes, from the Block's first
  Mapping operator()(MapMode mode) const;
};

#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)

// The memory Core's device storages gave back, for the next storage of the same memory and size
// class: a transfer per frame takes the memory the last frame's released instead of asking the heap
// again (an ioctl, a mapping, the first touch of every page). As the GStreamer backend's transfer
// cache: a capacity is the size rounded up to a page, or to 64 KiB above 64 KiB; at most 128
// allocations and 256 MiB are kept, the most recently given back first; memory past either bound
// is freed at once. Never destroyed: storages may outlive every static.
class DeviceAllocationCache {
public:
  static constexpr std::size_t kMaxBytes = 256U * 1024U * 1024U;
  static constexpr std::size_t kMaxBlocks = 128U;
  static constexpr std::size_t kClassQuantum = 64U * 1024U;

  static DeviceAllocationCache& instance() {
    static auto* const cache = new DeviceAllocationCache;
    return *cache;
  }

  static std::size_t capacity_of(std::size_t bytes) {
    static const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t quantum = bytes <= kClassQuantum ? page : std::max(page, kClassQuantum);
    return ((bytes + quantum - 1U) / quantum) * quantum;
  }

  using Kept = std::shared_ptr<DeviceAllocation>;

  // A kept allocation of `kind` and `capacity`, or null.
  Kept take(df::MemoryKind kind, std::size_t capacity) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = kept_.begin(); it != kept_.end(); ++it) {
      if ((*it)->block.kind == kind && (*it)->block.size == capacity) {
        Kept allocation = std::move(*it);
        kept_.erase(it);
        bytes_ -= capacity;
        return allocation;
      }
    }
    return {};
  }

  // `allocation` for one storage: it comes back here with the last copy of what this returns.
  static Kept lease(Kept allocation) {
    DeviceAllocation* const memory = allocation.get();
    return {memory, [allocation = std::move(allocation)](DeviceAllocation*) mutable {
              instance().give(std::move(allocation));
            }};
  }

  void give(Kept allocation) {
    if (allocation->lost.load(std::memory_order_acquire)) {
      return;
    }
    std::vector<Kept> freed; // ends after the lock
    std::lock_guard<std::mutex> lock(mu_);
    bytes_ += allocation->block.size;
    kept_.insert(kept_.begin(), std::move(allocation));
    while (bytes_ > kMaxBytes || kept_.size() > kMaxBlocks) {
      bytes_ -= kept_.back()->block.size;
      freed.push_back(std::move(kept_.back()));
      kept_.pop_back();
    }
  }

  // Every kept allocation back to the runtime's source: memory is short (an allocation failed).
  // Whether there was any.
  bool release_all() {
    std::vector<Kept> freed;
    std::lock_guard<std::mutex> lock(mu_);
    freed.swap(kept_);
    bytes_ = 0;
    return !freed.empty();
  }

private:
  std::mutex mu_;
  std::vector<Kept> kept_; ///< the most recently given back first
  std::size_t bytes_ = 0;
};

DeviceAllocation::~DeviceAllocation() {
  if (block.holder) {
    if (lost.load(std::memory_order_acquire)) {
      df::runner::block_source().quarantine(std::move(block));
    } else {
      df::runner::block_source().release(std::move(block));
    }
  }
}

Mapping BlockMapper::operator()(MapMode mode) const {
  Mapping mapping;
  const df::Block& block = allocation->block;
  if (mode != MapMode::Read) {
    if (df::runner::block_source().begin_write(block)) {
      return mapping;
    }
    mapping.unmap = [allocation = allocation] {
      if (df::runner::block_source().end_write(allocation->block)) {
        allocation->lost.store(true, std::memory_order_release);
      }
    };
  }
  mapping.data = block.data;
  mapping.size_bytes = size;
  mapping.keepalive = allocation;
  return mapping;
}

#else

DeviceAllocation::~DeviceAllocation() = default;

Mapping BlockMapper::operator()(MapMode /*mode*/) const {
  return {};
}

#endif

// A slot of a device pool as a TensorMemory::DSP (MLA) tensor's storage: one segment, named as a
// GStreamer buffer of one plain memory names it.
std::shared_ptr<TensorBuffer> slot_storage(const df::Message& message, const df::Block& block) {
  const std::span<const std::byte> bytes = message.bytes();
  auto storage = std::make_shared<TensorBuffer>();
  storage->kind = StorageKind::DeviceHandle;
  storage->device = device_of(block.kind);
  storage->size_bytes = bytes.size();
  storage->holder = std::make_shared<df::Message>(message);
  storage->sima_mem_target_flags = target_flags_of(block.kind);
  storage->sima_segments = {Segment{"memory0", bytes.size()}};
  // The CPU reads the slot through the pool's own mapping. The slot was written by the CPU and
  // cleaned at its push, or (a model stage's output) by the device, and the Worker invalidated
  // the CPU's view of it before it published the message: either way the view is current and a
  // read needs no epoch and no second mmap.
  storage->map_fn = SlotMapper{storage->holder, const_cast<std::byte*>(bytes.data()), bytes.size()};
  return storage;
}

} // namespace

bool device_memory(const TensorBuffer& storage, DeviceMemory& out) {
  if (storage.kind == StorageKind::DeviceHandle) {
    const BlockMapper* const own = storage.map_fn.target<BlockMapper>();
    if (!own || !own->allocation || own->allocation->block.fd < 0) {
      return false;
    }
    out.fd = own->allocation->block.fd;
    out.fd_offset = own->allocation->block.fd_offset;
    out.size = own->size;
    return true;
  }
  return storage.kind == StorageKind::GstSample && storage.holder &&
         gst_device_memory(storage, out);
}

std::shared_ptr<TensorBuffer> copy_of_slot(const TensorBuffer& slot, bool plain) {
  const SlotMapper* const lease = slot.map_fn.target<SlotMapper>();
  if (!lease) {
    return nullptr;
  }
  const std::span<const std::byte> bytes{static_cast<const std::byte*>(lease->data), lease->size};
  const df::MemoryKind kind = static_cast<const df::Message*>(slot.holder.get())->block().kind;
  if (plain || kind == df::MemoryKind::Host) {
    return codec::owned_copy(bytes);
  }
  auto own = make_device_storage(device_of(kind), bytes.size(), [&bytes](std::byte* to, auto) {
    std::memcpy(to, bytes.data(), bytes.size());
  });
  own->device = slot.device;
  own->sima_mem_target_flags = slot.sima_mem_target_flags;
  own->sima_segments = slot.sima_segments;
  return own;
}

void prewarm_device_memory() noexcept {
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
  static const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  df::Result<df::Block> allocated = df::runner::block_source().allocate(df::MemoryKind::Ev74, page);
  if (df::Block* block = std::get_if<df::Block>(&allocated)) {
    df::runner::block_source().release(std::move(*block));
  }
#endif
}

std::shared_ptr<TensorBuffer>
make_device_storage(const Device& target, std::size_t bytes,
                    const std::function<void(std::byte* data, std::size_t size)>& fill) {
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
  const df::MemoryKind kind =
      target.type == DeviceType::MLA ? df::MemoryKind::Dms0 : df::MemoryKind::Ev74;
  const df::BlockSource& source = df::runner::block_source();
  const std::size_t capacity = DeviceAllocationCache::capacity_of(std::max<std::size_t>(bytes, 1U));
  std::shared_ptr<DeviceAllocation> allocation =
      DeviceAllocationCache::instance().take(kind, capacity);
  if (!allocation) {
    df::Result<df::Block> allocated = source.allocate(kind, capacity);
    if (df::failure(allocated)) {
      // Memory is short. As the GStreamer backend's transfer cache: an allocation another tensor
      // gave back meanwhile serves; otherwise, when memory was kept for later tensors, it goes back
      // to the source and the allocation is asked once more.
      allocation = DeviceAllocationCache::instance().take(kind, capacity);
      if (!allocation && DeviceAllocationCache::instance().release_all()) {
        allocated = source.allocate(kind, capacity);
      }
    }
    if (!allocation) {
      if (const df::Error* error = df::failure(allocated)) {
        pipeline_internal::error_util::throw_session_error(
            error_codes::kMemoryAllocationFailed,
            "transfer: no device memory for a tensor of " + std::to_string(bytes) +
                " bytes (Dataflow backend): " + std::string(error->message));
      }
      allocation = std::make_shared<DeviceAllocation>();
      allocation->block = std::get<df::Block>(std::move(allocated));
    }
  }
  allocation = DeviceAllocationCache::lease(std::move(allocation));
  if (const df::Status refused = source.begin_write(allocation->block)) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kMemoryAllocationFailed,
        "transfer: the device memory's write epoch did not begin (Dataflow backend): " +
            std::string(refused->message));
  }
  try {
    fill(allocation->block.data, bytes);
  } catch (...) {
    if (source.end_write(allocation->block)) {
      allocation->lost.store(true, std::memory_order_release);
    }
    throw;
  }
  if (const df::Status unclean = source.end_write(allocation->block)) {
    allocation->lost.store(true, std::memory_order_release);
    pipeline_internal::error_util::throw_session_error(
        error_codes::kMemoryAllocationFailed,
        "transfer: the device memory's write epoch did not end (Dataflow backend): " +
            std::string(unclean->message));
  }
  auto storage = std::make_shared<TensorBuffer>();
  storage->kind = StorageKind::DeviceHandle;
  storage->device = target;
  storage->size_bytes = bytes;
  storage->holder = allocation;
  storage->sima_mem_target_flags = target_flags_of(kind);
  storage->map_fn = BlockMapper{std::move(allocation), bytes};
  return storage;
#else
  (void)target;
  (void)fill;
  pipeline_internal::error_util::throw_session_error(
      error_codes::kMemoryAllocationFailed,
      "transfer: a tensor of " + std::to_string(bytes) +
          " bytes in device memory: this build of the Dataflow backend was configured without "
          "the Runner's memory package");
#endif
}

// One read-only mapping per pushed tensor (DataflowDeviceMemory.h), found again by the tensor's
// storage, byte offset and bytes.
class MappedWraps {
public:
  // The mapping of `slot_bytes` at `fd_offset` of the DMA-BUF `fd`, which is `storage`'s, with
  // the tensor's first byte in `data`; null when the kernel gives none.
  [[gnu::noinline]] std::shared_ptr<WrapHold> get(const std::shared_ptr<TensorBuffer>& storage,
                                                  std::int64_t byte_offset, int fd,
                                                  std::size_t fd_offset, std::size_t slot_bytes,
                                                  std::byte*& data) {
    static const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t lead = fd_offset % page;
    std::lock_guard<std::mutex> lock(mu_);
    for (Entry& entry : entries_) {
      if (entry.storage == storage.get() && entry.byte_offset == byte_offset &&
          entry.bytes == slot_bytes) {
        if (std::shared_ptr<WrapHold> hold = entry.hold.lock()) {
          data = static_cast<std::byte*>(hold->mapping.data) + lead;
          return hold;
        }
      }
    }
    const std::size_t length = lead + slot_bytes;
    void* const base =
        ::mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(fd_offset - lead));
    if (base == MAP_FAILED) {
      return nullptr;
    }
    auto hold = std::make_shared<WrapHold>();
    hold->storage = storage;
    hold->byte_offset = byte_offset;
    hold->mapping.data = base;
    hold->mapping.size_bytes = length;
    hold->mapping.unmap = [base, length] { ::munmap(base, length); };
    Entry& entry = entries_[next_++ % entries_.size()];
    entry.storage = storage.get();
    entry.byte_offset = byte_offset;
    entry.bytes = slot_bytes;
    entry.hold = hold;
    data = static_cast<std::byte*>(base) + lead;
    return hold;
  }

private:
  struct Entry {
    const TensorBuffer* storage = nullptr; ///< compared only while `hold` lives, which keeps it
    std::int64_t byte_offset = 0;
    std::size_t bytes = 0;
    std::weak_ptr<WrapHold> hold;
  };
  std::mutex mu_;
  std::array<Entry, 16> entries_;
  std::size_t next_ = 0;
};

std::shared_ptr<MappedWraps> make_mapped_wraps() {
  return std::make_shared<MappedWraps>();
}

namespace {

// A wrap of Core's own device memory: the CPU address is the allocation's own (no second mapping,
// no MappedWraps entry), and the holder a WrapHold without a mapping, so that the pull finds the
// pushed storage as it finds it behind every wrap with an address (pulled_storage). The holder is
// the one a live wrap of the same storage and offset has: an operator of the runtime knows a
// wrapped buffer again by its holder (an A65 or EV74 kernel's AdmissionCache, the MLA's
// BufferOwner), so a new one per push would be admitted again on every frame. A lent wrap's holder
// is the memory's: the next tensor in the same memory has it too, once the last one is gone.
bool wrap_own(const Tensor& t, DeviceAllocation& allocation, std::size_t offset,
              std::uintptr_t align_mask, bool lent, df::Block& out) {
  std::byte* const data = allocation.block.data + offset;
  if ((reinterpret_cast<std::uintptr_t>(data) & align_mask) != 0U) {
    return false;
  }
  std::shared_ptr<WrapHold> hold;
  {
    std::lock_guard<std::mutex> lock(allocation.wraps_mu);
    std::erase_if(allocation.wraps, [](const std::weak_ptr<WrapHold>& w) { return w.expired(); });
    for (const std::weak_ptr<WrapHold>& w : allocation.wraps) {
      std::shared_ptr<WrapHold> live = w.lock();
      if (live && live->byte_offset == t.byte_offset &&
          (lent ? !live->storage && (live->lent.expired() || live->lent.lock() == t.storage)
                : live->storage == t.storage)) {
        hold = std::move(live);
        break;
      }
    }
    if (!hold) {
      hold = std::make_shared<WrapHold>();
      hold->storage = lent ? nullptr : t.storage;
      hold->memory = lent ? allocation.shared_from_this() : nullptr;
      hold->byte_offset = t.byte_offset;
      allocation.wraps.push_back(hold);
    }
    if (lent && hold->lent.expired()) {
      hold->lent = t.storage;
    }
  }
  out.data = data;
  out.holder = std::move(hold);
  return true;
}

} // namespace

bool wrap_tensor(const Tensor& t, const df::PortSpec& port_spec, std::size_t slot_bytes,
                 std::uintptr_t align_mask, df::Block& out, bool any_device_memory,
                 MappedWraps* mapped, bool lent) {
  const df::MemoryKind port = port_spec.memory;
  if (port == df::MemoryKind::Host || !t.storage || !device_storage_kind(t.storage->kind) ||
      !t.storage->holder || t.byte_offset < 0) {
    return false;
  }
  const TensorBuffer& storage = *t.storage;
  const bool kind_fits = storage.device.type == device_of(port).type ||
                         (any_device_memory && (storage.device.type == DeviceType::DSP ||
                                                storage.device.type == DeviceType::MLA));
  if (!kind_fits || storage.map_fn.target_type() == typeid(SlotMapper) ||
      pipeline_internal::tensor_has_device_gstsample_producer_lifetime(t)) {
    return false;
  }
  DeviceMemory memory;
  if (!device_memory(storage, memory)) {
    return false;
  }
  const int fd = memory.fd;
  const auto offset = static_cast<std::size_t>(t.byte_offset);
  if (offset > memory.size || memory.size - offset < slot_bytes) {
    return false;
  }
  out.size = slot_bytes;
  out.fd = fd;
  out.fd_offset = memory.fd_offset + offset;
  out.kind = port;
  if (mapped || lent) {
    if ((out.fd_offset & align_mask) != 0U) {
      return false;
    }
    if (const BlockMapper* const own = storage.map_fn.target<BlockMapper>();
        own && own->allocation && own->allocation->block.data) {
      // Core's own device memory: its allocation's CPU address, through which the tensor was
      // written (make_device_storage's fill, or a write map), inside the source's write epoch,
      // whose end cleaned the bytes for a device. A kernel on the A65 reads them through that same
      // mapping, so nothing is mapped again and no epoch is begun or ended for the wrap.
      return wrap_own(t, *own->allocation, offset, align_mask, lent, out);
    }
  }
  if (mapped) {
    // Other device memory (a GStreamer object's DMA-BUF): the CPU's address of the tensor's first
    // byte, from Core's own mapping of it (MappedWraps). A DMA-BUF maps at a page, so the address
    // is aligned as the offset is.
    std::byte* data = nullptr;
    std::shared_ptr<WrapHold> hold =
        mapped->get(t.storage, t.byte_offset, fd, out.fd_offset, slot_bytes, data);
    if (!hold) {
      return false;
    }
    out.data = data;
    out.holder = std::move(hold);
    return true;
  }
  const df::TensorSpec* const spec = std::get_if<df::TensorSpec>(&port_spec.payload);
  if (spec && spec->shape.fixed()) {
    // By the descriptor alone: nothing is mapped. The alignment asked of the CPU address is asked
    // of the offset in the DMA-BUF, which is where that address would be in any map of it.
    if ((out.fd_offset & align_mask) != 0U) {
      return false;
    }
    out.data = nullptr;
    out.holder = t.storage;
    return true;
  }
  // A port of bounded shape takes a wrap only with its CPU address (the runtime's rule): one read
  // map of the tensor's storage, kept for the message's life. A refusal ends it here.
  auto hold = std::make_shared<WrapHold>();
  hold->mapping = storage.map(MapMode::Read);
  if (!hold->mapping.data || hold->mapping.size_bytes < offset ||
      hold->mapping.size_bytes - offset < slot_bytes) {
    return false;
  }
  auto* data = static_cast<std::byte*>(hold->mapping.data) + offset;
  if ((reinterpret_cast<std::uintptr_t>(data) & align_mask) != 0U) {
    return false;
  }
  hold->storage = t.storage;
  hold->byte_offset = t.byte_offset;
  out.data = data;
  out.holder = std::move(hold);
  return true;
}

std::shared_ptr<TensorBuffer> pulled_storage(const df::Message& message, const df::Block& block,
                                             std::int64_t& byte_offset) {
  if (block.holder && !block.data) {
    // Wrapped by its descriptor (wrap_tensor): the holder is the pushed tensor's TensorBuffer, and
    // the tensor's first byte is where the Block's offset says, past the memory's own.
    auto storage = std::static_pointer_cast<TensorBuffer>(block.holder);
    DeviceMemory memory;
    const bool known = device_memory(*storage, memory);
    if (!known || block.fd_offset < memory.fd_offset) {
      // The application replaced the storage's memory while the Run held it, which a pushed
      // tensor's contract forbids.
      pipeline_internal::error_util::throw_session_error(
          error_codes::kMemoryAllocationFailed,
          "Run::pull: the storage of a pushed device tensor changed while the Run held it "
          "(Dataflow backend)");
    }
    byte_offset = static_cast<std::int64_t>(block.fd_offset - memory.fd_offset);
    return storage;
  }
  if (block.holder) {
    // Every wrap of a Feed is Core's own (DataflowInputPort), and every device wrap with a
    // descriptor and a CPU address holds a WrapHold (wrap_tensor, wrap_frame).
    const auto* hold = static_cast<const WrapHold*>(block.holder.get());
    byte_offset = hold->byte_offset;
    return hold->memory ? hold->lent.lock() : hold->storage;
  }
  byte_offset = 0;
  return slot_storage(message, block);
}

namespace {

// On a model route whose first stage is a kernel, a tensor without some unit axes of
// the stage's tensor is pushed as that tensor (GStreamer takes both), and in front of an MLA a
// tiled one as its packed bytes and a byte stream as the MLA's buffer: a view of the same storage,
// pushed in its place. nullopt when `item` is not such a tensor (the push goes on with it and
// refuses it). Out of line and cold, so that a push of the stage's own shape, and every push on
// every other route, neither builds nor destroys a Tensor for it.
[[gnu::noinline, gnu::cold]] std::optional<DataflowPushOutcome>
push_as_stage_tensor(DataflowInputPort& port, const DataflowModelRoute& route,
                     const DataflowPushItem& item) {
  if (route.frames) {
    return push_frame(port, route, item);
  }
  Tensor view;
  if (&dataflow_model_input_view(route, item.tensors.front(), view) != &view) {
    return std::nullopt;
  }
  DataflowPushItem as_view = item;
  as_view.tensors = std::span<const Tensor>(&view, 1);
  return push(port, as_view);
}

} // namespace

DataflowPushOutcome push(DataflowInputPort& port, const DataflowPushItem& pushed) {
  const std::span<const Tensor> item = pushed.tensors;
  if (const DataflowModelRoute* const route = port.config().model.get();
      route && (route->kernel_input
                    ? !route->inputs.empty() || (item.size() == 1U && item.front().shape.size() !=
                                                                          route->input_shape.size())
                    : item.size() == 1U && (item.front().has_tiled_storage() ||
                                            item.front().semantic.byte_stream))) [[unlikely]] {
    if (!route->inputs.empty()) {
      // A model of several inputs: every push is one frame's tensors into one slot.
      return port.device_push_packed(pushed);
    }
    if (std::optional<DataflowPushOutcome> outcome = push_as_stage_tensor(port, *route, pushed)) {
      return *outcome;
    }
  }
  if (!pushed.block) {
    if (const df::Status refusal = port.device_still_full(item, pushed.pushed_seq)) {
      return {DataflowPushOutcome::Stage::Alloc, *refusal};
    }
  }
  // GStreamer's guard of a device-visible route, by its own function: a CPU-backed tensor is
  // refused unless SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY allows the copy into the slot. Not
  // asked for a Tensor from this Run's alloc() that the push publishes as its slot (the funnel's
  // own condition), a cv::Mat (`may_wrap` false) or a video sender's: GStreamer copies unasked.
  if (pushed.may_wrap && port.config().senders.empty() &&
      !(pushed.commit_allocation && item.size() == 1U &&
        allocation_of(item.front(), port.core()))) {
    enforce_device_visible_tensors_or_throw(item, pushed.where);
  }
  const DataflowPushOutcome outcome = port.push(pushed, /*device_port=*/true);
  port.device_remember(item, outcome);
  return outcome;
}

void enforce_transferable(std::span<const Tensor> item, const char* where) {
  for (const Tensor& tensor : item) {
    // One lookup of the storage's producer mark. The Sample that the rule reads is built only for
    // a tensor that has one: a frame of another graph, not Core's own TensorMemory::DSP tensor.
    if (pipeline_internal::tensor_has_device_gstsample_producer_lifetime(tensor)) {
      DataflowInputPort::enforce_transferable(sample_from_tensors(TensorList{tensor}), where);
    }
  }
}

namespace {

// The storage of a pulled leaf: device memory, or with `owned` an independent CPU copy (the slot
// returns to the pool as the message goes).
std::shared_ptr<TensorBuffer> leaf_storage(bool owned, const df::Message& message,
                                           std::int64_t& byte_offset) {
  if (!owned) {
    return pulled_storage(message, message.block(), byte_offset);
  }
  const std::span<const std::byte> bytes = message.bytes();
  if (!bytes.empty()) {
    return codec::owned_copy(bytes);
  }
  // A tensor wrapped by its descriptor has no bytes mapped (the runtime's bytes() is empty): the
  // copy reads them through one read map of the pushed storage, which ends here. This is the map
  // a push took before; only an Owned pull pays it now.
  std::int64_t offset = 0;
  const std::shared_ptr<TensorBuffer> pushed = pulled_storage(message, message.block(), offset);
  const std::size_t size = df::used_bytes(*message.spec(), message.extent());
  const Mapping mapping = pushed->map(MapMode::Read);
  const auto first = static_cast<std::size_t>(offset);
  if (!mapping.data || mapping.size_bytes < first || mapping.size_bytes - first < size) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kMemoryAllocationFailed,
        "Run::pull: a pushed device tensor could not be mapped for the Owned copy (Dataflow "
        "backend)");
  }
  return codec::owned_copy({static_cast<const std::byte*>(mapping.data) + first, size});
}

} // namespace

void pulled_camera_frame(const DataflowDecodedFrame& frame, bool owned, const df::Message& message,
                         Tensor& out) {
  std::int64_t offset = 0;
  out.storage = leaf_storage(owned, message, offset);
  out.byte_offset = offset;
  out.dtype = TensorDType::UInt8;
  out.layout = TensorLayout::HW;
  out.device = {DeviceType::CPU, 0};
  out.read_only = true;
  const auto h = static_cast<std::int64_t>(frame.height);
  const auto w = static_cast<std::int64_t>(frame.width);
  const auto pitch = static_cast<std::int64_t>(frame.pitch);
  if (frame.format == DataflowDecodedFrame::Format::YUYV) {
    // A YUYV frame as GStreamer's pull gives it: packed HWC, two bytes a pixel, no planes.
    out.layout = TensorLayout::HWC;
    out.shape = {h, w, 2};
    out.strides_bytes = {pitch, 2, 1};
    out.semantic.image = ImageSpec{ImageSpec::PixelFormat::YUYV, ""};
    out.planes.clear();
    return;
  }
  out.shape = {h, w};
  out.strides_bytes = {pitch, 1};
  out.semantic.image =
      ImageSpec{frame.format == DataflowDecodedFrame::Format::NV16 ? ImageSpec::PixelFormat::NV16
                                                                   : ImageSpec::PixelFormat::NV12,
                ""};
  out.planes.clear();
  out.planes.reserve(2U);
  const auto plane = [&](PlaneRole role, std::int64_t rows, std::uint64_t at) {
    Plane& p = out.planes.emplace_back();
    p.role = role;
    p.shape = {rows, w};
    p.strides_bytes = {pitch, 1};
    p.byte_offset = static_cast<std::int64_t>(at);
  };
  plane(PlaneRole::Y, h, frame.y_offset);
  plane(PlaneRole::UV, frame.format == DataflowDecodedFrame::Format::NV16 ? h : h / 2,
        frame.uv_offset);
}

void pulled_encoded_unit(bool owned, const df::Message& message, EncodedSpec::Codec codec,
                         Tensor& out) {
  std::int64_t offset = 0;
  out.storage = leaf_storage(owned, message, offset);
  out.byte_offset = offset;
  out.dtype = TensorDType::UInt8;
  out.layout = TensorLayout::Unknown;
  out.device = {DeviceType::CPU, 0};
  out.read_only = true;
  out.shape = {static_cast<std::int64_t>(df::used_bytes(*message.spec(), message.extent()))};
  out.strides_bytes = {1};
  out.semantic.encoded = EncodedSpec{};
  out.semantic.encoded->codec = codec;
}

void fill_stage_leaf(Tensor& tensor, const DataflowPulledTensor& pulled,
                     std::shared_ptr<TensorBuffer> storage, std::int64_t byte_offset) {
  if (storage->map_fn.target_type() == typeid(SlotMapper)) {
    // The output buffer as a GStreamer Run's appsink hands it out: a DMA-BUF carrier without a
    // device placement, its one segment named as the stage's publication names the allocation.
    storage->device = {DeviceType::CPU, 0};
    storage->sima_mem_target_flags = 0U;
    if (storage->sima_segments.size() == 1U) {
      storage->sima_segments.front().name = pulled.route.segment_name;
    }
  }
  tensor.storage = std::move(storage);
  tensor.dtype = pulled.dtype;
  tensor.layout = pulled.layout;
  tensor.shape = pulled.shape;
  tensor.strides_bytes = pulled.strides_bytes;
  tensor.byte_offset = byte_offset + pulled.byte_offset;
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  tensor.route = pulled.route;
  tensor.semantic.quant = pulled.quant;
  tensor.semantic.tess.emplace().format = pulled.format;
}

namespace {

// The tensors of a pulled message into `out`, each carrying `envelope` (the stamp and the media
// row, Tensor::metadata()): one function for the Sample form and the list form alike.
void fill_pulled(const DataflowInputBinding& binding, bool owned, const df::Message& message,
                 const std::shared_ptr<const TensorEnvelope>& envelope, TensorList& out) {
  std::int64_t offset = 0;
  std::shared_ptr<TensorBuffer> storage = leaf_storage(owned, message, offset);
  if (const DataflowPulledTensor* const pulled = binding.pulled) {
    if (pulled->beyond_leaf) [[unlikely]] {
      // Behind an image preproc, or several tensors in the stage's one buffer
      // (DataflowModelRoute.cpp, so that this unit's code for every other route is as it was).
      fill_dataflow_stage_tensors(*pulled, storage, message, envelope, out);
      return;
    }
    fill_stage_leaf(out.emplace_back(), *pulled, std::move(storage), offset);
  } else {
    const df::Extent extent =
        binding.at_bound
            ? df::Extent::at_bound(std::get<df::TensorSpec>(binding.spec.payload).shape)
            : message.extent();
    codec::fill_leaf(out.emplace_back(), binding, extent, std::move(storage), offset);
  }
  out.back().envelope = envelope;
}

} // namespace

Sample pulled_sample(const DataflowInputBinding& binding,
                     const pipeline_internal::StreamNames& streams, bool owned, df::Message message,
                     TensorList tensors, std::int64_t frame_duration_ns) {
  const std::shared_ptr<const TensorEnvelope> envelope = codec::pulled_envelope(
      message.stamp(), message.media(), streams, frame_duration_ns, binding.frame_id_in_user);
  Sample out;
  out.kind = SampleKind::TensorSet;
  out.owned = owned;
  out.tensors = std::move(tensors);
  if (const DataflowPulledTensor* const pulled = binding.pulled) {
    out.media_type = "application/vnd.simaai.tensor";
    out.payload_type = PayloadType::Tensor;
    out.payload_tag = pulled->format;
    out.format = pulled->format;
    out.caps_string = pulled->caps;
    out.stream_label = pulled->sample_label;
    out.segment_name = pulled->sample_label;
    out.output_index = pulled->route.logical_index;
    out.logical_output_index = pulled->route.logical_index;
    out.route_slot = pulled->route.route_slot;
  } else {
    codec::say_media(binding.semantic, out);
  }
  fill_pulled(binding, owned, message, envelope, out.tensors);
  if (binding.pulled && binding.pulled->image) {
    codec::say_media(out.tensors.front().semantic, out);
  }
  pipeline_internal::apply_pulled_stamp(envelope->stamp, out);
  return out;
}

void pulled_tensors(const DataflowInputBinding& binding,
                    const pipeline_internal::StreamNames& streams, bool owned, df::Message message,
                    TensorList& out, std::int64_t frame_duration_ns) {
  const std::shared_ptr<const TensorEnvelope> envelope = codec::pulled_envelope(
      message.stamp(), message.media(), streams, frame_duration_ns, binding.frame_id_in_user);
  out.clear();
  fill_pulled(binding, owned, message, envelope, out);
}

} // namespace simaai::neat::runtime::dataflow_device

namespace simaai::neat::runtime {

// A device input's validated geometries: of the first device tensor (device_storage_kind) that
// passed the checks, kept by device_remember, and of the first CPU tensor (pushed with the
// compatibility copy allowed), kept by the push itself. The geometry of a device tensor is not who
// produced its memory: Core's cross-Run rule is asked of every push that repeats it.
const DataflowLeafGeometry* DataflowInputPort::device_known(std::span<const Tensor> item,
                                                            const char* where) const {
  const DataflowLeafGeometry* const known = validated_device_.find_device(item);
  if (!known) {
    if (config_.model && config_.model->frame_input && item.size() == 1U) {
      // In front of the image preproc, a tensor that is not the validated frame: another
      // size or ROI metadata is refused here, with what to do instead.
      refuse_dataflow_frame(*config_.model, item.front(), where);
    }
    return validated_.find(item);
  }
  dataflow_device::enforce_transferable(item, where);
  return known;
}

void DataflowInputPort::device_remember(std::span<const Tensor> item,
                                        const DataflowPushOutcome& outcome) {
  // The push reached the slot, so the item passed every check.
  Bound* const b = bound();
  if (b && outcome.stage != DataflowPushOutcome::Stage::Unbound && validated_device_.empty() &&
      item.size() == 1U && !b->binding.is_record() &&
      DataflowLeafGeometry::keepable_device(item.front())) {
    std::lock_guard<std::mutex> lock(mu_);
    validated_device_.remember(
        item.front(), b->wraps && dataflow_wrap_layout(b->binding, b->slot_bytes, item.front()));
  }
}

// A try_push that wraps a device tensor prepares the wrap (wrap_tensor: its checks, and on a port
// of bounded shape a map) before Session::alloc can refuse it, and a refused call must not pay
// that. The question a host input asks once it was refused
// (still_full: a slot taken and given back) would begin and end a write epoch on a device slot
// whenever there is room. So a device input asks with a Block that alloc cannot take: full links
// refuse it first, before any slot (FR14, counted as the refusal of this try_push, which it is);
// with room the slot is taken, the wrap refused (FR15: an empty Block has neither a CPU address
// nor a descriptor) and the slot returned,
// with no write epoch and nothing kept (block.h: a wrap is checked after the slot is taken, and a
// device port begins no epoch around a wrap). Any other refusal (FR7, a closed input, a stopped
// Session) is the one the slot's own alloc would give, and is the push's.
// full_at keeps what was learnt, as on a host input: a refusal by full links, until a pull.
df::Status DataflowInputPort::device_full(Bound& b) noexcept {
  const std::uint64_t pulled = run_.core.outputs_pulled.load(std::memory_order_relaxed);
  const df::Block none;
  const df::Result<df::WriteLoan> asked =
      b.session.alloc(b.feed, df::Acquire::Fail, df::kNoDeadline, &none);
  const df::Error* const refusal = df::failure(asked);
  if (!refusal || refusal->code == df::ErrorCode::InvalidArgument) {
    // Room: still_full, whose question takes a slot, is not asked after this.
    if (b.full_at.load(std::memory_order_relaxed) != Bound::kNoRefusal) {
      b.full_at.store(Bound::kNoRefusal, std::memory_order_relaxed);
    }
    return std::nullopt;
  }
  if (refusal->code == df::ErrorCode::Backpressure) {
    b.full_at.store(pulled, std::memory_order_relaxed);
  }
  return *refusal;
}

// The refusal of a try_push while the links are known to be full (full_at: alloc refused the last
// one and no pull was counted since), asked before the per-push checks of the tensor's memory
// (the device-visible guard, the cross-Run rule): a refused call does nothing with the tensor, so
// it needs none of them, and costs what a CPU tensor's refusal costs. Only for a device tensor of
// the validated geometry, whose other checks are skipped anyway: every other item is checked
// first and throws what the checks throw. None when the links are not known to be full, or
// have room after all: the push then runs in full.
df::Status DataflowInputPort::device_still_full(std::span<const Tensor> item,
                                                std::int64_t pushed_seq) noexcept {
  Bound* const b = bound();
  if (!b ||
      b->full_at.load(std::memory_order_relaxed) !=
          run_.core.outputs_pulled.load(std::memory_order_relaxed) ||
      !validated_device_.find_device(item)) {
    return std::nullopt;
  }
  const df::Status refusal = device_full(*b);
  if (refusal && run_.run_seq && pushed_seq < 0) {
    // A Run of several inputs: a refused push consumes a number of the Run's counter (push()).
    run_.run_seq->fetch_add(1, std::memory_order_relaxed);
  }
  return refusal;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
