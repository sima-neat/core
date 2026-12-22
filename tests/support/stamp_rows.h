#pragma once

// The stamps a program proposes with a pushed Tensor (Tensor::with_stamp), one per clock, and what
// the Dataflow backend must give back on the result: the same frame_id, stream_name, source_time
// (the nanoseconds and the clock) and flags.

#include "pipeline/TensorCore.h"
#include "test_utils.h"

#include <string>
#include <vector>

namespace sima_test {

struct StampRow {
  std::string name;
  simaai::neat::Stamp stamp;
};

inline std::vector<StampRow> stamp_rows() {
  using namespace simaai::neat;
  const auto row = [](const char* name, std::int64_t frame_id, TimePoint time, StampFlags flags) {
    StampRow out;
    out.name = name;
    out.stamp.frame_id = frame_id;
    out.stamp.stream_name = std::string("sensor-") + name;
    out.stamp.source_time = time;
    out.stamp.flags = flags;
    return out;
  };
  // A TAI time is above 2^60 ns: every bit of the time must come back.
  return {
      row("monotonic", 7, {123, ClockId::Monotonic}, StampFlags::None),
      row("tai", 8, {1'797'890'123'456'789'011, ClockId::Tai}, StampFlags::None),
      row("sensor", 9, {4'000'000'001, ClockId::SensorLocal}, StampFlags::None),
      row("no-time", 10, {}, StampFlags::None),
      row("flags", 11, {5'000'000'007, ClockId::Monotonic}, StampFlags::Gap | StampFlags::Degraded),
      row("flags-no-time", 12, {}, StampFlags::Discontinuity),
  };
}

inline std::string stamp_text(const simaai::neat::Stamp& s) {
  return "frame_id " + std::to_string(s.frame_id) + ", stream '" + s.stream_name + "', time " +
         std::to_string(s.source_time.ns) + " on clock " +
         std::to_string(static_cast<int>(s.source_time.clock)) + ", flags " +
         std::to_string(static_cast<int>(s.flags));
}

inline void require_stamp(const simaai::neat::Stamp& pulled, const simaai::neat::Stamp& pushed,
                          const std::string& what) {
  require(pulled.frame_id == pushed.frame_id && pulled.stream_name == pushed.stream_name &&
              pulled.source_time == pushed.source_time && pulled.flags == pushed.flags,
          what + ": pushed " + stamp_text(pushed) + "; pulled " + stamp_text(pulled));
}

} // namespace sima_test
