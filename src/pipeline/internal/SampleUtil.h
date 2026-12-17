#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/GraphOptions.h"
#include "nodes/io/Input.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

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
// Selected payload authority; never reclassifies host storage as DMA.
bool tensor_has_certified_terminal_host_memory(const Tensor& tensor);
bool tensor_has_framework_output_memory(const Tensor& tensor);
bool sample_has_only_framework_output_memory(const Sample& sample);
bool sample_has_certified_terminal_host_memory(const Sample& sample);
bool sample_has_device_gstsample_holder(const Sample& sample);
void mark_sample_producer_stream_lifetime(Sample& sample, std::shared_ptr<void> lifetime_token);

// Owner of an exported tensor's storage pointer. A fan-out shares one TensorBuffer between branches
// that read it without a lock, so an export never writes it: each exported Sample gets an aliasing
// pointer (same address, so sidecar, DMA exclusion and storage equality are unchanged) whose
// control block also holds the output loan. A credit therefore counts frames the application holds
// through an exported Sample or anything derived from its tensors.
struct ExportedStorage {
  std::shared_ptr<TensorBuffer> storage;
  std::shared_ptr<void> loan;
  // Runs at the alias's last strong reference: the storage goes before the credit.
  void operator()(TensorBuffer* /*alias*/) noexcept {
    storage.reset();
    loan.reset();
  }
};
// The shared TensorBuffer behind `storage`, which is either that buffer or an export alias of it.
const std::shared_ptr<TensorBuffer>&
shared_storage_of(const std::shared_ptr<TensorBuffer>& storage);
// Exports `sample`: every device GstSample tensor gets an alias that holds the frame's loan,
// shared with any other branch already exported. On refusal the sample is unchanged.
bool attach_zero_copy_loan_to_sample(Sample& sample, const HolderLoanGatePtr& gate,
                                     std::string* err = nullptr);
bool sample_has_transferable_zero_copy_loan(const Sample& sample, std::string* reason = nullptr);
void attach_zero_copy_loans_to_gst_buffer(GstBuffer* buffer, const Sample& sample);
bool sample_has_zero_copy_loans(const Sample& sample);
bool holder_has_zero_copy_loans(const std::shared_ptr<void>& holder);
// Every live loan of the frame behind `holder`, held strongly (a whole-holder transfer).
std::vector<std::shared_ptr<void>> zero_copy_loans_from_holder(const std::shared_ptr<void>& holder);
bool attach_zero_copy_loans_from_holder_to_gst_buffer(GstBuffer* buffer,
                                                      const std::shared_ptr<void>& holder);
int count_distinct_device_gstsample_holders(const Sample& sample);

} // namespace simaai::neat::pipeline_internal
