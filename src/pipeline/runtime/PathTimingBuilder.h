#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "LttngMetricsCollector.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"

namespace simaai::neat::runtime {

MeasurePathTiming build_path_timing(const ExecutionGraphPlan& plan,
                                    const pipeline_internal::LttngParseResult& parsed);

} // namespace simaai::neat::runtime
