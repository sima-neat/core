#pragma once

// A CameraInput (either transport; USB below) as the backend-neutral code reads it: the Dataflow
// planner (which carries it), Graph::save/load and Graph::describe.

#include "nodes/io/CameraInput.h"

#include <cstdint>
#include <string>

namespace simaai::neat::internal::camera {

/// The options of a CameraInput node of either transport (made by any CameraInput factory);
/// nullptr for any other node.
const CameraInputOptions* camera_input_options(const Node& node);
/// The capture_buffer_count given to nodes::CameraInput(opt, count) for `node`; 0 for any other
/// CameraInput (the camera's own count) and any other node.
std::uint32_t camera_input_capture_buffer_count(const Node& node);
/// The options of a USB CameraInput node (made by any CameraInput factory); nullptr for any
/// other node, a MIPI CameraInput included.
const CameraInputOptions* usb_camera_input_options(const Node& node);

/// The CameraInfo given to nodes::CameraInput(opt, info) for `node`; nullptr when the node was
/// made without one (or is not a USB CameraInput).
const CameraInfo* usb_camera_input_info(const Node& node);

/// What a Graph build of a USB CameraInput resolves: the camera of `opt`, from `info` when the node
/// has one (confirmed from sysfs only), else found and checked as camera_info(opt) does. A decoded
/// `format` ("NV12"/"NV16") other than the layout the camera's JPEGs decode to is refused here.
/// @throws std::invalid_argument and std::runtime_error with the "CameraInput: " texts.
CameraInfo resolve_usb_camera_input(const CameraInputOptions& opt, const CameraInfo* info);

/// The line that describes a USB CameraInput where its GStreamer text would stand (Graph::describe,
/// and describe_backend() on the Dataflow backend).
std::string usb_camera_input_description(const CameraInputOptions& opt);

} // namespace simaai::neat::internal::camera
