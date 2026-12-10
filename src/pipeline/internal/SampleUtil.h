#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/GraphOptions.h"
#include "nodes/io/Input.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <functional>
#include <string>

typedef struct _GstBuffer GstBuffer;

namespace simaai::neat::pipeline_internal {

class HolderLoanGate;
using HolderLoanGatePtr = std::shared_ptr<HolderLoanGate>;

std::shared_ptr<void> make_sample_holder_from_bundle(const Sample& bundle, std::string* err,
                                                     bool allow_zero_copy = true);
Sample canonicalize_tensor_transport_sample(const Sample& sample);
Sample sample_from_tensors_for_input(const TensorList& tensors, const InputOptions& opt);
Sample collapse_single_tensor_sample(Sample sample);
bool attach_tensor_set_meta_from_tensors(GstBuffer* buffer, const TensorList& tensors,
                                         std::string* error = nullptr);

bool sample_has_device_gstsample_producer_lifetime(const Sample& sample,
                                                   bool require_expired = false);
std::string cross_run_zero_copy_sample_error(const char* where);
// Inspect retained standard DMA-BUF storage, independently of legacy device-placement flags.
bool buffer_has_dmabuf_memory(GstBuffer* buffer);
bool buffer_has_only_dmabuf_memory(GstBuffer* buffer);
bool holder_has_dmabuf_memory(const std::shared_ptr<void>& holder);
bool tensor_has_dmabuf_memory(const Tensor& tensor);
bool sample_has_dmabuf_memory(const Sample& sample);
// The dma-buf region holding a dense tensor's bytes: its fd stays open while the tensor's
// storage is held. Nothing when the selected memory is not a dma-buf.
struct DmaBufRegion {
  int fd = -1;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
};
std::optional<DmaBufRegion> tensor_dmabuf_region(const Tensor& tensor);
// True when a dense tensor's dma-buf is memory the EV74 reaches: tagged for the EV74, or
// allocated from the CMA heap and not tagged for an MLA memory. A dma-buf of unknown origin
// (a system heap, a foreign exporter) is false.
bool tensor_dmabuf_reaches_ev74(const Tensor& tensor);
// Selected payload authority; never reclassifies host storage as DMA.
bool tensor_has_certified_terminal_host_memory(const Tensor& tensor);
bool tensor_has_framework_output_memory(const Tensor& tensor);
bool sample_has_only_framework_output_memory(const Sample& sample);
bool sample_has_certified_terminal_host_memory(const Sample& sample);
bool sample_has_device_gstsample_holder(const Sample& sample);
void attach_holder_release_to_sample(const Sample& sample, std::function<void()> on_release);
void mark_sample_producer_stream_lifetime(Sample& sample, std::shared_ptr<void> lifetime_token);
bool attach_zero_copy_loan_to_sample(const Sample& sample, const HolderLoanGatePtr& gate,
                                     std::string* err = nullptr);
bool sample_has_transferable_zero_copy_loan(const Sample& sample, std::string* reason = nullptr);
void attach_zero_copy_loans_to_gst_buffer(GstBuffer* buffer, const Sample& sample);
bool sample_has_zero_copy_loans(const Sample& sample);
bool holder_has_zero_copy_loans(const std::shared_ptr<void>& holder);
bool attach_zero_copy_loans_from_holder_to_gst_buffer(GstBuffer* buffer,
                                                      const std::shared_ptr<void>& holder);
int count_distinct_device_gstsample_holders(const Sample& sample);

} // namespace simaai::neat::pipeline_internal
