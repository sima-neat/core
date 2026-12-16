#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/Run.h"
#include "pipeline/internal/InputDropReport.h"
#include "test_main.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
// While nonzero, allocations of at least this many bytes fail.
std::atomic<std::size_t> fail_from_bytes{0};
} // namespace

void* operator new(std::size_t bytes) {
  const std::size_t limit = fail_from_bytes.load(std::memory_order_relaxed);
  if (limit != 0 && bytes >= limit)
    throw std::bad_alloc();
  if (void* memory = std::malloc(bytes == 0 ? 1 : bytes))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace {

using namespace simaai::neat;

// Describing a drop never throws; the fields it cannot fill stay unknown. The first record of a
// call needs no reserved room; a later one without reserved room is skipped, not thrown.
void records_are_best_effort() {
  Sample undescribable;
  undescribable.kind = SampleKind::Tensor;
  undescribable.frame_id = 41;
  const InputDropInfo info =
      pipeline_internal::describe_dropped_input(undescribable, "overflow_drop_incoming", "default");
  require(info.kind == SampleKind::Tensor && info.frame_id == 41 &&
              info.reason == "overflow_drop_incoming" && info.stream_id == "default" &&
              info.port_name == "default",
          "a record keeps the dropped Sample's kind and identity");
  require(info.media_type.empty() && info.format.empty() && info.width == -1 && info.height == -1 &&
              info.depth == -1,
          "a payload that cannot be described must leave the media fields unknown");

  pipeline_internal::InputDropRecords records;
  records.add(InputDropInfo(info));
  records.add(InputDropInfo(info));
  records.reserve_one();
  InputDropInfo third = info;
  third.frame_id = 43;
  records.add(std::move(third));
  std::vector<std::int64_t> reported;
  records.report([&](const InputDropInfo& dropped) {
    reported.push_back(dropped.frame_id);
    throw std::runtime_error("on_input_drop test exception");
  });
  require(reported == std::vector<std::int64_t>{41, 43} && records.empty(),
          "report must call the callback once per kept record, in order, and clear");
}

// Out of memory while copying the Sample's own stream_id, the record leaves stream_id unknown
// rather than naming the default ingress, and still fills port_name.
void identity_is_never_attributed_to_the_wrong_ingress() {
  Sample dropped;
  dropped.kind = SampleKind::TensorSet;
  dropped.frame_id = 7;
  dropped.stream_id = std::string(4096, 's');
  fail_from_bytes = 4096;
  const InputDropInfo info =
      pipeline_internal::describe_dropped_input(dropped, "overflow_keep_latest", "default");
  fail_from_bytes = 0;
  require(info.stream_id.empty(), "a stream_id that cannot be copied must stay unknown");
  require(info.port_name == "default" && info.frame_id == 7 &&
              info.reason == "overflow_keep_latest" && info.kind == SampleKind::TensorSet,
          "the other fields must still be filled");

  // A format-change record copies the identity with no default; the port_name still survives.
  dropped.port_name = "port";
  InputDropInfo pending;
  fail_from_bytes = 4096;
  pipeline_internal::copy_dropped_identity(pending, dropped, {});
  fail_from_bytes = 0;
  require(pending.stream_id.empty() && pending.port_name == "port" && pending.frame_id == 7 &&
              pending.kind == SampleKind::TensorSet,
          "a pending record must keep the identity fields that can be copied");
}

} // namespace

RUN_TEST("unit_input_drop_report_test", [] {
  records_are_best_effort();
  identity_is_never_attributed_to_the_wrong_ingress();
});
