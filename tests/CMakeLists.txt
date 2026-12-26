cmake_minimum_required(VERSION 3.16)

# ------------------------------------------------------------------------------
# Graph API tests
# ------------------------------------------------------------------------------
message(STATUS "Configuring Graph API tests")

enable_testing()
include(CMakeParseArguments)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/NeatGuardedTests.cmake")

# Package the bootstrap test with its actual Python subject, just like the CLI
# tests below. Installed tests cannot resolve the producer's source checkout.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tools")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/test_python_runtime_bootstrap.py"
  "${CMAKE_CURRENT_BINARY_DIR}/tools/test_python_runtime_bootstrap.py"
  COPYONLY
)
configure_file(
  "${PROJECT_SOURCE_DIR}/python/pyneat/__init__.py"
  "${CMAKE_CURRENT_BINARY_DIR}/tools/pyneat_init.py"
  COPYONLY
)
simaneat_add_test(NAME unit_python_runtime_bootstrap
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_BINARY_DIR}/tools/test_python_runtime_bootstrap.py"
    --bootstrap "${CMAKE_CURRENT_BINARY_DIR}/tools/pyneat_init.py")
set_tests_properties(unit_python_runtime_bootstrap PROPERTIES
  TIMEOUT 10 LABELS "strict;unit;python;host")

foreach(host_contract test_hardware_test_supervisor test_ci_dependency_materialization test_guarded_ctest_configuration test_boxrender_dependency)
  simaneat_add_test(NAME ${host_contract}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/${host_contract}.py")
  set_tests_properties(${host_contract} PROPERTIES LABELS "unit;host;qualification-safety")
endforeach()

if (NOT TARGET SimaScheduler::frontend)
  message(FATAL_ERROR "Kernel integration tests require SimaScheduler::frontend")
endif()
# A separate executable owns an immutable reduced catalogue provider. It must not
# link sima_neat: the test checks production planning/policy sources against that
# provider without mutating the installed SDK or adding a runtime test hook.
add_executable(unit_missing_fused_operation_test
  unit_testing/unit_missing_fused_operation_test.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/static_contract/ModelExecutionPlan.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/static_contract/PhysicalExecutionPlan.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/ProcessCvuRunTargetPolicy.cpp)
target_link_libraries(unit_missing_fused_operation_test PRIVATE sima_neat_internal_headers)
simaneat_add_test(NAME unit_missing_fused_operation_test COMMAND unit_missing_fused_operation_test)
set_tests_properties(unit_missing_fused_operation_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_boxdecode_publication_test
  unit_testing/unit_boxdecode_publication_test.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/BoxDecodePublication.cpp)
target_link_libraries(unit_boxdecode_publication_test PRIVATE
  sima_neat_internal_headers SimaScheduler::frontend)
target_include_directories(unit_boxdecode_publication_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
simaneat_add_test(NAME unit_boxdecode_publication_test COMMAND unit_boxdecode_publication_test)
set_tests_properties(unit_boxdecode_publication_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_boxdecode_kernel_recipe_test
  unit_testing/unit_boxdecode_kernel_recipe_test.cpp
  unit_testing/boxdecode_ssd_mpk_contract.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/BoxDecodeGeometry.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/BoxDecodeKernelRecipe.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/BoxDecodePublication.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/StaticSpecBuilders.cpp)
target_link_libraries(unit_boxdecode_kernel_recipe_test PRIVATE
  sima_neat sima_neat_internal_headers SimaScheduler::frontend
  SimaScheduler::ClientTestSupport)
target_include_directories(unit_boxdecode_kernel_recipe_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
simaneat_add_test(NAME unit_boxdecode_kernel_recipe_test COMMAND unit_boxdecode_kernel_recipe_test)
set_tests_properties(unit_boxdecode_kernel_recipe_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")
simaneat_add_test(NAME unit_ssd_artifact_completion_guard_test
  COMMAND unit_boxdecode_kernel_recipe_test --ssd-completion-guard-test)
set_tests_properties(unit_ssd_artifact_completion_guard_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_boxdecode_public_input_binding_test
  unit_testing/unit_boxdecode_public_input_binding_test.cpp)
target_link_libraries(unit_boxdecode_public_input_binding_test PRIVATE
  sima_neat sima_neat_internal_headers SimaScheduler::frontend)
simaneat_add_test(NAME unit_boxdecode_public_input_binding_test COMMAND unit_boxdecode_public_input_binding_test)
set_tests_properties(unit_boxdecode_public_input_binding_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_boxdecode_geometry_test
  unit_testing/unit_boxdecode_geometry_test.cpp)
target_link_libraries(unit_boxdecode_geometry_test PRIVATE
  sima_neat sima_neat_internal_headers SimaScheduler::frontend
    SimaScheduler::ClientTestSupport)
simaneat_add_test(NAME unit_boxdecode_geometry_test COMMAND unit_boxdecode_geometry_test)
set_tests_properties(unit_boxdecode_geometry_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_boxdecode_frame_geometry_test
  unit_testing/unit_boxdecode_frame_geometry_test.cpp)
target_link_libraries(unit_boxdecode_frame_geometry_test PRIVATE
  sima_neat sima_neat_internal_headers SimaScheduler::frontend
    SimaScheduler::ClientTestSupport)
simaneat_add_test(NAME unit_boxdecode_frame_geometry_test
  COMMAND unit_boxdecode_frame_geometry_test)
set_tests_properties(unit_boxdecode_frame_geometry_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")

add_executable(unit_kernel_runner_integration_test
  unit_testing/unit_kernel_runner_integration_test.cpp
  ${PROJECT_SOURCE_DIR}/src/pipeline/internal/sima/SchedulerStageIntegration.cpp)
target_link_libraries(unit_kernel_runner_integration_test PRIVATE
  sima_neat sima_neat_internal_headers SimaScheduler::frontend
  SimaScheduler::ClientTestSupport)
target_include_directories(unit_kernel_runner_integration_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
simaneat_add_test(NAME unit_kernel_runner_integration_test COMMAND unit_kernel_runner_integration_test)
set_tests_properties(unit_kernel_runner_integration_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;runtime;gstreamer")
simaneat_add_test(NAME unit_kernel_runner_capacity_policy_test
  COMMAND unit_kernel_runner_integration_test --capacity-policy-only)
set_tests_properties(unit_kernel_runner_capacity_policy_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")


simaneat_add_test(
  NAME unit_afe_publication_ledger_generated
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_SOURCE_DIR}/tools/generate_afe_publication_ledger.py
    ${CMAKE_SOURCE_DIR}/src/pipeline/internal/sima/static_contract/data/afe_publication_ledger.json
    ${CMAKE_SOURCE_DIR}/src/pipeline/internal/sima/static_contract/generated/AfePublicationLedger.inc
    --check)

option(SIMANEAT_CTEST_FOR_DEVKIT
  "Emit CTestTestfile with absolute DevKit /usr/lib paths (skip configure-time EXISTS checks)"
  OFF)

if (SIMANEAT_CTEST_FOR_DEVKIT)
  set(SIMA_TEST_NEAT_PLUGIN_DIR "/usr/lib/aarch64-linux-gnu/neat/gst-plugins")
  set(SIMA_TEST_NEAT_LD_LIBRARY_PATH
    "/usr/lib/aarch64-linux-gnu/neat/gst-plugins:/usr/lib/aarch64-linux-gnu/neat/runtime:/lib/aarch64-linux-gnu/neat/runtime")
  message(STATUS "  [tests] SIMANEAT_CTEST_FOR_DEVKIT=ON; SIMA_TEST_NEAT_PLUGIN_DIR=${SIMA_TEST_NEAT_PLUGIN_DIR}")
  message(STATUS "  [tests] SIMA_TEST_NEAT_LD_LIBRARY_PATH=${SIMA_TEST_NEAT_LD_LIBRARY_PATH}")
else()
set(SIMA_TEST_NEAT_PLUGIN_DIR "${SIMANEAT_CTEST_NEAT_PLUGIN_DIR}" CACHE PATH
    "NEAT GStreamer plugin directory used by tests")
if (NOT SIMA_TEST_NEAT_PLUGIN_DIR)
  set(_SIMA_DEFAULT_NEAT_PLUGIN_DIRS
    "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/neat/gst-plugins"
    "/lib/${CMAKE_LIBRARY_ARCHITECTURE}/neat/gst-plugins"
    "/usr/lib/neat/gst-plugins"
    "/lib/neat/gst-plugins"
  )
  foreach(_sima_candidate IN LISTS _SIMA_DEFAULT_NEAT_PLUGIN_DIRS)
    if (EXISTS "${_sima_candidate}")
      set(SIMA_TEST_NEAT_PLUGIN_DIR "${_sima_candidate}")
      break()
    endif()
  endforeach()
endif()
message(STATUS "  [tests] SIMA_TEST_NEAT_PLUGIN_DIR=${SIMA_TEST_NEAT_PLUGIN_DIR}")

set(_SIMA_TEST_NEAT_RUNTIME_DIR_CANDIDATES
  "${SIMA_TEST_NEAT_PLUGIN_DIR}"
  ${SIMANEAT_EXPORTED_NEAT_RUNTIME_DIR_CANDIDATES}
  ${SIMANEAT_REPO_NEAT_RUNTIME_DIR_CANDIDATES}
  "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/neat/runtime"
  "/lib/${CMAKE_LIBRARY_ARCHITECTURE}/neat/runtime"
  "/usr/lib/neat/runtime"
  "/lib/neat/runtime")
set(_SIMA_TEST_NEAT_RUNTIME_DIRS "")
foreach(_sima_runtime_dir IN LISTS _SIMA_TEST_NEAT_RUNTIME_DIR_CANDIDATES)
  if (EXISTS "${_sima_runtime_dir}")
    list(APPEND _SIMA_TEST_NEAT_RUNTIME_DIRS "${_sima_runtime_dir}")
  endif()
endforeach()
if (DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
  list(APPEND _SIMA_TEST_NEAT_RUNTIME_DIRS "$ENV{LD_LIBRARY_PATH}")
endif()
list(REMOVE_DUPLICATES _SIMA_TEST_NEAT_RUNTIME_DIRS)
string(JOIN ":" SIMA_TEST_NEAT_LD_LIBRARY_PATH ${_SIMA_TEST_NEAT_RUNTIME_DIRS})
message(STATUS "  [tests] SIMA_TEST_NEAT_LD_LIBRARY_PATH=${SIMA_TEST_NEAT_LD_LIBRARY_PATH}")
endif()

set(PIPELINESESSION_TEST_TARGETS
  unit_boxdecode_publication_test
  unit_boxdecode_kernel_recipe_test
  unit_boxdecode_public_input_binding_test
  unit_boxdecode_geometry_test
  unit_boxdecode_frame_geometry_test
  unit_kernel_runner_integration_test)
foreach(_target IN LISTS PIPELINESESSION_TEST_TARGETS)
  simaneat_append_ctest_env(${_target})
endforeach()
simaneat_append_ctest_env(unit_kernel_runner_capacity_policy_test)
simaneat_append_ctest_env(unit_ssd_artifact_completion_guard_test)
# ------------------------------------------------------------------------------
# Test blacklist (by executable name)
# ------------------------------------------------------------------------------
set(PIPELINESESSION_TEST_BLACKLIST
)

# ------------------------------------------------------------------------------
# Helper: fixture preparation
# ------------------------------------------------------------------------------
set(SIMA_TEST_MODEL_ARCHIVE_FIXTURE_ROOT "${CMAKE_BINARY_DIR}/test-assets/model-archive")
set(SIMA_TEST_MODEL_ARCHIVE_FIXTURE_MANIFEST "${CMAKE_BINARY_DIR}/test-assets/model-archive/fixtures_manifest.json")
set(SIMA_TEST_DECODER_FIXTURE "${CMAKE_SOURCE_DIR}/tests/assets/decoder/dynamic_caps.h264")
set(SIMA_TEST_CODEC_PERF_FIXTURE_ROOT "${CMAKE_BINARY_DIR}/test-assets/codec-perf")

add_custom_target(prepare_test_fixtures ALL
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/make_model_archive_fixtures.py
    --root ${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_ROOT}
    --manifest ${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_MANIFEST}
  COMMAND ${CMAKE_COMMAND} -E make_directory
    ${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_ROOT}/strict-seeds
  COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_CURRENT_SOURCE_DIR}/assets/model-archive/strict-seeds
    ${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_ROOT}/strict-seeds
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/make_decoder_dynamic_fixture.py
    --output ${SIMA_TEST_DECODER_FIXTURE}
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  COMMENT "Preparing deterministic test fixtures"
  VERBATIM
)

add_custom_target(prepare_perf_codec_fixtures
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/perf/tools/prepare_codec_perf_fixtures.py
    --output-dir ${SIMA_TEST_CODEC_PERF_FIXTURE_ROOT}
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  COMMENT "Verifying accepted codec performance fixtures"
  VERBATIM
)

# Bundle the installers beside their test so installed extras can run them.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tools")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/test_install_neat_framework_native_restore.py"
  "${CMAKE_CURRENT_BINARY_DIR}/tools/test_install_neat_framework_native_restore.py"
  COPYONLY
)
foreach(_installer install_neat_framework.sh install_sentinel.sh scheduler_platform_admission.py)
  configure_file("${CMAKE_SOURCE_DIR}/tools/${_installer}"
    "${CMAKE_CURRENT_BINARY_DIR}/tools/${_installer}" COPYONLY)
endforeach()
simaneat_add_test(
  NAME unit_install_neat_framework_native_restore_test
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_BINARY_DIR}/tools/test_install_neat_framework_native_restore.py"
          --installer "${CMAKE_CURRENT_BINARY_DIR}/tools/install_neat_framework.sh"
)
set_tests_properties(
  unit_install_neat_framework_native_restore_test
  PROPERTIES LABELS "unit;installer;regression"
)

# Keep `neat status` Model Compiler discovery in the normal CTest gate: the
# extension directory can exist as a bare venv, which used to be reported as an
# install. Copy the test and the `neat` script below the build tests root and
# pass the script path explicitly, as the test cannot derive it from its own
# location once it runs from the build tree.
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/test_neat_model_compiler_discovery.py"
  "${CMAKE_CURRENT_BINARY_DIR}/tools/test_neat_model_compiler_discovery.py"
  COPYONLY
)
configure_file(
  "${CMAKE_SOURCE_DIR}/scripts/neat"
  "${CMAKE_CURRENT_BINARY_DIR}/tools/neat"
  COPYONLY
)
simaneat_add_test(
  NAME unit_neat_model_compiler_discovery_test
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_BINARY_DIR}/tools/test_neat_model_compiler_discovery.py"
          --neat "${CMAKE_CURRENT_BINARY_DIR}/tools/neat"
)
set_tests_properties(
  unit_neat_model_compiler_discovery_test
  PROPERTIES LABELS "unit;cli;regression"
)

# ------------------------------------------------------------------------------
# Python test source compilation
# ------------------------------------------------------------------------------
#
# Core test coverage is not limited to CTest-registered C++ executables: keep the
# Python-side test/tutorial sources syntax-checked during a normal test build too.
file(GLOB_RECURSE SIMANEAT_PYTHON_TEST_SOURCES
  CONFIGURE_DEPENDS
  "${CMAKE_SOURCE_DIR}/python/*.py"
  "${CMAKE_SOURCE_DIR}/tests/*.py"
  "${CMAKE_SOURCE_DIR}/tutorials/*.py"
)

set(SIMANEAT_PYTHON_TEST_COMPILE_DIRS
  "${CMAKE_SOURCE_DIR}/python"
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tutorials"
)

set(SIMANEAT_PYTHON_TEST_PYCACHE_DIR "${CMAKE_CURRENT_BINARY_DIR}/pycache")
set(SIMANEAT_PYTHON_TEST_COMPILE_STAMP
  "${CMAKE_CURRENT_BINARY_DIR}/python_tests_compiled.stamp")

add_custom_command(
  OUTPUT "${SIMANEAT_PYTHON_TEST_COMPILE_STAMP}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${SIMANEAT_PYTHON_TEST_PYCACHE_DIR}"
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONPYCACHEPREFIX=${SIMANEAT_PYTHON_TEST_PYCACHE_DIR}"
    ${Python3_EXECUTABLE} -m compileall -q ${SIMANEAT_PYTHON_TEST_COMPILE_DIRS}
  COMMAND ${CMAKE_COMMAND} -E touch "${SIMANEAT_PYTHON_TEST_COMPILE_STAMP}"
  DEPENDS ${SIMANEAT_PYTHON_TEST_SOURCES}
  COMMENT "Compiling core Python test and tutorial sources"
  VERBATIM
)

add_custom_target(compile_core_python_tests ALL
  DEPENDS "${SIMANEAT_PYTHON_TEST_COMPILE_STAMP}"
)

if (TARGET _pyneat_core)
  add_dependencies(compile_core_python_tests _pyneat_core)
endif()

# These tests are about the internal graph API (graph/GraphBuild.h, not installed) and the segments
# GStreamer cuts a Graph into. Both exist on the GStreamer backend only, so each is one GStreamer row.
set(SIMANEAT_GSTREAMER_ONLY_TESTS
  stress_graph_execution_test
  stress_graph_strict_sync_join_race_test
  unit_graph_backpressure_timeout_test
  unit_graph_internal_boundary_pts_test
  unit_graph_run_option_validation_test
  unit_graph_stop_sequencing_test
)
foreach(test
    graph_deterministic_routing_regression_test
    hybrid_graph_basic_test
    hybrid_graph_bundle_test
    hybrid_graph_fanout_test
    hybrid_graph_multistream_scheduler_test
    hybrid_graph_stage_model_test
    stage_routing_regression_test)
  list(APPEND SIMANEAT_GSTREAMER_ONLY_TESTS ${test} graph_migration_legacy_${test})
endforeach()
# These are about GStreamer itself, so each is one GStreamer row too. What a customer uses of the same
# paths has its own rows on Dataflow, named here where that is not evident.
list(APPEND SIMANEAT_GSTREAMER_ONLY_TESTS
  # The graph is made of GStreamer elements (custom(), VideoConvert), and the elements are the subject.
  open_input_caps_error_regression_test       # a caps failure inside a custom fragment
  stress_graph_lifecycle_test                 # videotestsrc and videoconvert, built and stopped
  unit_graph_sink_segment_error_test          # a fragment that ends in its own sink element
  unit_framestream_test                       # a source fragment read through set_tensor_callback
  file_read_test                              # filesrc, jpegdec and imagefreeze fragments
  mjpeg_422_decode_e2e_test                   # a jpegenc fragment; the GstVideoMeta of its output
  decoder_quality_compare_test                # neatdecoder against GStreamer's software decoder
  h265_decode_resnet50_e2e_test               # a parser fragment, read through pad probes
  # The launch string and the properties of the elements in it.
  graph_naming_pipeline_integration_test
  output_appsink_policy_test
  unit_gst_parse_launch_audit_test
  unit_launch_validation_integration_test
  unit_realtime_source_queue_test
  # The errors, objects and threads behind a GStreamer Run.
  graph_rtsp_lifecycle_regression_test        # the RTSP server's signals and pad probes
  stress_run_try_push_holder_race_test        # push_holder() takes a GstBuffer
  unit_graph_build_ownership_test             # who unrefs elements, pads and buses
  unit_graph_stage_emitter_test               # the stage runtime of the internal graph API
  unit_inputappsrc_stop_race_test             # the appsrc input worker
  unit_plugin_failure_messages_test           # the texts of failing elements
  hybrid_graph_rtsp_resnet50_tput_test        # the internal graph API behind an RTSP server
  # What a measurement says of GStreamer's elements (VideoConvert); unit_node_metrics_test compares
  # the rows per node of both backends.
  graph_migration_phase3_metrics_report_test
  unit_measurement_consistency_test
)

# ------------------------------------------------------------------------------
# Helper: add strict test executable + ctest entry
# ------------------------------------------------------------------------------
function(add_pipeline_test_strict name)
  if (name IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    message(STATUS "  [tests] Skipping blacklisted test: ${name}")
    return()
  endif()

  set(options LOCK_ACCELERATOR)
  set(oneValueArgs)
  set(multiValueArgs SOURCES ARGS)
  cmake_parse_arguments(APT "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if (APT_SOURCES)
    set(test_sources ${APT_SOURCES})
  else()
    set(test_sources ${APT_UNPARSED_ARGUMENTS})
  endif()

  add_executable(${name} ${test_sources})
  add_dependencies(${name} prepare_test_fixtures)

  target_link_libraries(${name}
    PRIVATE sima_neat sima_neat_internal_headers
  )

  # 🔑 CRITICAL: test include paths
  target_include_directories(${name}
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}                 # tests/test_utils.h
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines   # e2e_utils.h
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
  )

  # Base test (optional arguments)
  if (APT_ARGS)
    simaneat_add_test(NAME ${name} COMMAND ${name} ${APT_ARGS})
  else()
    simaneat_add_test(NAME ${name} COMMAND ${name})
  endif()

  simaneat_append_ctest_env(${name})

  if (APT_LOCK_ACCELERATOR)
    set_tests_properties(${name} PROPERTIES
      RESOURCE_LOCK "accelerator-device"
    )
  endif()

  set_property(TEST ${name} APPEND PROPERTY LABELS "strict")

  if (name IN_LIST SIMANEAT_GSTREAMER_ONLY_TESTS)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT "SIMA_TEST_BACKEND=gstreamer")
  endif()

  message(STATUS "  [tests] Added strict test executable: ${name}")

  list(APPEND PIPELINESESSION_TEST_TARGETS ${name})
  set(PIPELINESESSION_TEST_TARGETS "${PIPELINESESSION_TEST_TARGETS}" PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------
# Helper: add long test executable + ctest entry
# ------------------------------------------------------------------------------
function(add_pipeline_test_long name)
  add_pipeline_test_strict(${name} ${ARGN})
  set(PIPELINESESSION_TEST_TARGETS "${PIPELINESESSION_TEST_TARGETS}" PARENT_SCOPE)
  if (name IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    return()
  endif()

  set_property(TEST ${name} APPEND PROPERTY LABELS "long")
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT "SIMA_TEST_IS_LONG=1")
endfunction()

# Backward-compatible alias: default all tests to strict unless explicitly long.
function(add_pipeline_test name)
  add_pipeline_test_strict(${name} ${ARGN})
  set(PIPELINESESSION_TEST_TARGETS "${PIPELINESESSION_TEST_TARGETS}" PARENT_SCOPE)
endfunction()

function(append_pipeline_test_env name)
  simaneat_append_ctest_env(${name})
endfunction()

# ------------------------------------------------------------------------------
# Unit tests (1:1 cpp mapping)
# ------------------------------------------------------------------------------
add_executable(
  unit_000_devkit_package_inventory_test
  ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_000_devkit_package_inventory_test.cpp
)
target_link_libraries(unit_000_devkit_package_inventory_test
  PRIVATE sima_neat sima_neat_internal_headers
)
target_include_directories(unit_000_devkit_package_inventory_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
)
simaneat_add_test(NAME unit_000_devkit_package_inventory_test COMMAND unit_000_devkit_package_inventory_test)
simaneat_append_ctest_env(unit_000_devkit_package_inventory_test)
set_tests_properties(unit_000_devkit_package_inventory_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(TEST unit_000_devkit_package_inventory_test APPEND PROPERTY
  LABELS "unit;devkit-package-inventory")

# Real startup uses a fresh process and isolated installed provider/registry paths.
# No manual gst_init override, device submission, or legacy numerical plugin.
foreach(_consumer unit_core_startup_contract_test unit_core_startup_missing_runner_test)
  add_executable(${_consumer} installed_startup/startup_consumer.cpp)
  target_link_libraries(${_consumer} PRIVATE sima_neat SimaScheduler::frontend)
endforeach()
target_sources(unit_core_startup_missing_runner_test PRIVATE installed_startup/missing_runner.cpp)
target_link_options(unit_core_startup_missing_runner_test PRIVATE -Wl,--export-dynamic)
simaneat_add_test(NAME unit_core_startup_contract_test COMMAND unit_core_startup_contract_test positive)
simaneat_add_test(NAME unit_core_startup_missing_mla_test COMMAND unit_core_startup_contract_test missing-mla)
simaneat_add_test(NAME unit_core_startup_missing_runner_test COMMAND unit_core_startup_missing_runner_test missing-runner)
foreach(_startup unit_core_startup_contract_test unit_core_startup_missing_mla_test unit_core_startup_missing_runner_test)
  simaneat_append_ctest_env(${_startup})
  set_tests_properties(${_startup} PROPERTIES TIMEOUT 30 LABELS "strict;unit;startup")
endforeach()

set(UNIT_TESTS
  unit_builder_test
  unit_caps_bridge_test
  unit_codec_fixture_diagnostics_test
  unit_gst_stdio_filter_app_output_regression_test
  unit_contract_compiler_boxdecode_test
  unit_contract_compiler_mla_test
  unit_contract_compiler_processcvu_test
  unit_contract_input_only_rules_test
  unit_contract_render_manifest_equivalence_test
  unit_contracts_test
  unit_boxdecode_render_manifest_from_model_test
  unit_boxdecode_yolo_layout_matrix_test
  unit_boxdecode_ssd_layout_matrix_test
  unit_ssd300_class_selection_admission_test
  unit_boxdecode_yolox_seg_pose_class_inference_test
  unit_boxdecode_yolox_seg_pose_standalone_contract_test
  unit_boxdecode_pose_class_gate_test
  unit_boxdecode_yolox_seg_pose_contract_matrix_test
  unit_boxdecode_seg_pose_determinism_test
  unit_model_route_retarget_helper_test
  unit_processcvu_family_fragment_test
  unit_dequant_processcvu_contract_equivalence_test
  unit_dequant_node_fragment_test
  unit_detection_types_bbox_test
  unit_detection_types_boxdecode_payloads_test
  unit_superpoint_feature_types_test
  unit_detessdequant_output_info_test
  unit_route_capability_mpk_static_contract_test
  unit_route_plan_detess_adapter_test
  unit_video_sender_kind_contract_test
  unit_error_code_taxonomy_test
  unit_gst_error_normalizer_test
  unit_encoded_sample_test
  unit_gst_sample_concurrent_map_test
  unit_encoded_egress_copy_test
  unit_edge_router_fanout_test
  unit_edge_router_kernel_bundle_test
  unit_genai_prompt_builder_test
  unit_genai_model_operations_test
  unit_genai_image_types_test
  unit_genai_audio_types_test
  unit_genai_header_compile_surface_test
  unit_genai_text_tensor_test
  unit_node_metadata_sender_test
  unit_video_sender_test
  unit_video_sender_adaptive_ingress_test
  unit_video_sender_passthrough_drain_test
  unit_graph_sink_segment_error_test
  unit_env_util_profile_test
  unit_deferred_pool_buffer_releaser_test
  unit_framestream_test
  unit_move_semantics_proof_test
  unit_graph_compiler_determinism_test
  unit_graph_compiler_spec_validation_test
  unit_graph_compiler_topology_test
  unit_graph_join_bundle_test
  unit_graph_join_encoded_with_meta_test
  unit_graph_join_nodes_test
  unit_graph_stage_emitter_test
  unit_graph_transport_lifecycle_test
  unit_graph_stamp_frame_id_test
  unit_graph_backpressure_timeout_test
  unit_graph_run_option_validation_test
  unit_graph_rtsp_port_range_test
  unit_fused_realtime_fast_path_options_test
  unit_owned_output_storage_test
  unit_public_output_appsink_contract_test
  unit_decoder_queue_lowering_test
  unit_graph_stop_sequencing_test
  unit_graph_strict_sync_store_test
  unit_graph_strict_sync_test
  unit_header_neat_compile_surface_test
  unit_realtime_link_options_test
  unit_realtime_source_queue_test
  unit_verbose_options_surface_test
  unit_gst_data_adapter_edge_test
  unit_groups_test
  unit_gst_helpers_test
  unit_gst_init_guard_test
  unit_gst_launch_bindings_test
  unit_gst_parse_launch_audit_test
  unit_gst_stdio_filter_long_line_test
  unit_gst_video_meta_test
  unit_latest_mux_credit_test
  unit_launch_validation_integration_test
  unit_inputstream_dynamic_policy_matrix_test
  unit_inputstream_batched_raw_video_spec_test
  unit_inputstream_cpu_gst_copy_test
  unit_http_mjpeg_decoded_group_test
  unit_rtsp_encoded_input_group_test
  unit_input_policy_test
  unit_input_metadata_geometry_test
  unit_ordered_public_input_contract_test
  unit_input_metadata_admission_test
  unit_input_planner_semantics_test
  unit_crop_geometry_test
  unit_preprocess_meta_validation_test
  unit_preprocess_roi_meta_test
  unit_preprocess_roi_api_test
  unit_preprocess_roi_batch_pack_test
  unit_preprocess_roi_split_test
  unit_preprocess_meta_template_dynamic_test
  unit_compact_core_decode_test
  unit_element_timing_metadata_test
  unit_preproc_contract_rules_test
  unit_inputstream_stop_flush_test
  unit_inputstream_idle_resume_test
  unit_core_render_retirement_contract_test
  unit_inputstream_stop_timeout_detach_test
  unit_inputappsrc_stop_race_test
  unit_neatdecoder_keepalive_test
  unit_neatencoder_keepalive_test
  unit_neatmodel_async_api_test
  unit_neattensor_core_test
  unit_neattensor_cvmat_test
  unit_asset_utils_readable_model_tar_test
  unit_benchmark_measurement_contract_test
  unit_telemetry_monitor_test
  unit_benchmark_report_test
  unit_benchmark_mla_layer_stats_test
  unit_benchmark_mla_stage_stats_test
  unit_measurement_consistency_test
  unit_lttng_plugin_percentiles_test
  unit_lttng_trace_identity_test
  unit_linear_input_measurement_test
  unit_model_infer_output_name_test
  unit_model_input_spec_contract_test
  unit_model_input_wire_contract_test
  unit_model_ingress_tail_padding_test
  unit_model_output_spec_contract_test
  unit_post_region_materialization_test
  unit_model_semantic_segmentation_test
  unit_model_metadata_test
  unit_model_route_planner_test
  unit_model_preproc_normalize_off_quantize_regression_test
  unit_resnet50_mla_handoff_segment_test
  unit_cast_fanout_contract_test
  unit_mla_boundary_output_contract_test
  unit_detess_rank2_contract_test
  unit_processcvu_v2_mpk_encoding_test
  unit_canonical_graph_stage_contract_test
  unit_canonical_graph_stage_admission_test
  unit_canonical_transform_lowering_test
  unit_canonical_visual_lowering_test
  unit_metoak_depth_test
  unit_preproc_frame_adapter_test
  unit_route_graph_slice_kernel_test
  unit_modelpack_mla_handoff_segment_test
  unit_modelpack_mount_selection_test
  unit_model_stage_fragments_test
  unit_modalix_contract_preflight_test
  unit_mpk_graph_dump_test
  unit_mpk_fuse_sibling_pre_mla_test
  unit_pre_mla_ingress_order_input_offset_test
  unit_mpk_contract_legacy_ingress_test
  unit_mpk_typed_tensor_object_contract_test
  unit_mla_elf_io_topology_test
  unit_dmabuf_eligibility_test
  unit_mpk_decoder_test
  unit_physical_execution_plan_test
  unit_tvm_host_module_graph_test
  unit_modelpack_multi_mla_plan_test
  unit_carrier_packing_test
  unit_ingress_carrier_view_test
  unit_caps_media_type_test
  unit_stage_memory_policy_test
  unit_frame_layout_policy_test
  unit_dmabuf_plan_contract_projection_test
  unit_model_archive_loader_test
  unit_modelpack_compact_extraction_path_test
  unit_modelpack_process_root_test
  unit_outputspec_test
  unit_pcie_nodes_test
  unit_pcie_output_capacity_test
  unit_jpeg_framing_nodes_test
  unit_rtp_jpeg_end_marker_test
  unit_multipart_header_capture_test
  pull_timeout_regression_test
  property_config_json_test
  property_pipeline_string_test
  unit_pipeline_internal_build_test
  unit_power_telemetry_test
  unit_policy_defaults_test
  unit_run_api_matrix_test
  unit_run_lifecycle_teardown_test
  unit_run_overflow_policy_parity_test
  unit_samplespec_test
  unit_sample_bundle_holder_test
  unit_graph_api_surface_test
  unit_graph_build_input_strategy_test
  unit_graph_internal_boundary_pts_test
  unit_graph_internal_zero_copy_fallback_test
  unit_graph_io_contract_test
  unit_graph_naming_transform_test
  unit_stage_contract_equivalence_test
  unit_stage_source_segment_name_test
  unit_stage_tensor_wire_test
  unit_graph_compile_diagnostic_preservation_test
  unit_stage_metadata_query_test
  unit_stage_cache_identity_test
  unit_simaai_guard_test
  unit_static_spec_builders_dtype_token_test
  unit_kernel_input_contract_builders_test
  unit_boxdecode_obb_per_port_contract_test
  unit_sima_boxdecode_static_contract_extractor_test
  unit_boxdecode_uses_upstream_cast_contract_test
  unit_sima_boxdecode_node_fragment_test
  unit_sima_decode_test
  unit_usb_camera_input_test
  unit_yuyv_copy_test
  unit_yuyv_transport_test
  unit_decoder_admission_test
  unit_kernel200_envelope_guard_test
  unit_processcvu_binding_table_uses_runtime_outputs_test
  unit_processcvu_preproc_runtime_vs_exposed_outputs_test
  unit_stage_transform_rule_registry_test
  unit_sima_plugin_static_manifest_parse_test
  unit_graph_build_ownership_test
  unit_sima_plugins_test
  unit_bevfusion_kernel_requests_test
  unit_bevfusion_kernel_nodes_test
  unit_internal_edge_contract_resolver_test
  unit_terminal_output_contract_query_test
  unit_tensor_set_meta_route_contract_test
  unit_output_metadata_cache_contract_test
  unit_output_ownership_policy_contract_test
  unit_output_explicit_cpu_contract_test
  unit_output_transport_ownership_contract_test
  unit_output_selected_carrier_contract_test
  unit_sample_tensor_set_materialized_parent_offsets_test
  unit_sample_packed_parent_alignment_padding_test
  unit_yolov8_contract_subset_test
  unit_tensor_list_api_test
  unit_tensor_metadata_test
  unit_tensor_tiled_storage_test
  unit_tensor_conversion_policy_test
  unit_tensor_image_mapping_test
  unit_transport_shared_parent_input_test
  unit_transport_output_nodes_test
  unit_nodes_test
  unit_visual_frontend_node_api_test
  unit_image_transform_frontends_test
  unit_image_transform_render_test
  unit_plugin_failure_messages_test
  unit_graph_last_pipeline_regression_test
)

if (SimaLMM_FOUND)
  list(APPEND UNIT_TESTS
    unit_genai_model_directory_test
    unit_genai_tool_call_parser_test
  )
endif()

if (SIMA_WITH_OPENCV AND OPENCV_FOUND)
  list(APPEND UNIT_TESTS unit_tensor_from_cv_mat_exactness_test)
endif()
if (SimaLMM_FOUND)
  list(APPEND UNIT_TESTS
    unit_genai_server_linkage_test
    unit_genai_server_port_in_use_regression_test
  )
endif()

foreach(test ${UNIT_TESTS})
  add_pipeline_test(
    ${test}
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/${test}.cpp
  )

  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "unit")
  endif()
endforeach()

# The Dataflow backend behind Core's Run, on the public API only, in a process on the Dataflow
# backend (--backend=dataflow): the test links libsima_neat.so alone and names no runtime type.
# Registered a second time on GStreamer for its rows that hold on both backends.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_backend_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_backend_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_backend_test.cpp
    ARGS --backend=dataflow
  )
  set_property(TEST unit_dataflow_backend_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_test(NAME unit_dataflow_backend_test_gstreamer
    COMMAND unit_dataflow_backend_test --backend=gstreamer)
  simaneat_append_ctest_env(unit_dataflow_backend_test_gstreamer)
  set_property(TEST unit_dataflow_backend_test_gstreamer APPEND PROPERTY LABELS "strict;unit")
endif()

# CameraInput with CameraTransport::USB, with no camera connected: its options, probe refusals,
# save/load and describe on both backends; GStreamer's build refusal (--backend=gstreamer) and, on
# Dataflow (--backend=dataflow), the describe_backend() line and the not-carried text.
if (NOT unit_camera_input_usb_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_camera_input_usb_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_camera_input_usb_test.cpp
    ARGS --backend=gstreamer
  )
  set_property(TEST unit_camera_input_usb_test APPEND PROPERTY LABELS "unit;camera")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_camera_input_usb_test_dataflow
      COMMAND unit_camera_input_usb_test --backend=dataflow)
    simaneat_append_ctest_env(unit_camera_input_usb_test_dataflow)
    set_property(TEST unit_camera_input_usb_test_dataflow APPEND PROPERTY LABELS "strict;unit;dataflow;camera")
  endif()
endif()

# No RTSP credentials in what the Dataflow backend says about a graph it refuses (no server needed).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_credentials_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_credentials_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_credentials_test.cpp
    ARGS --backend=dataflow
  )
  set_property(TEST unit_dataflow_credentials_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_test(NAME unit_dataflow_credentials_test_gstreamer
    COMMAND unit_dataflow_credentials_test --backend=gstreamer)
  simaneat_append_ctest_env(unit_dataflow_credentials_test_gstreamer)
  set_property(TEST unit_dataflow_credentials_test_gstreamer APPEND PROPERTY LABELS "strict;unit")
endif()

# A camera graph on the Dataflow backend: the chains of camera nodes it recognises, each option's
# fate and every refusal's text (DataflowMediaSource.h), with no connection to the camera. Its model
# rows run where a YOLOv8 package is given (--model-package, SIMA_TEST_PREPROC_MODEL_PACKAGE).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_camera_plan_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_camera_plan_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_camera_plan_test.cpp
    ARGS --backend=dataflow
  )
  set_property(TEST unit_dataflow_camera_plan_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# The layout table of a merge of cameras on the Dataflow backend (DataflowRoutePlan.h): a pure
# function of the cameras' frames; no camera, no device.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_merge_layouts_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_merge_layouts_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_merge_layouts_test.cpp
  )
  set_property(TEST unit_dataflow_merge_layouts_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# A local camera (CameraInput, MIPI or USB) on the Dataflow backend: the shapes the planner carries
# and every refusal's text, with no camera (nothing is opened).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_local_camera_plan_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_local_camera_plan_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_local_camera_plan_test.cpp
    ARGS --backend=dataflow
  )
  set_property(TEST unit_dataflow_local_camera_plan_test APPEND PROPERTY LABELS "unit;dataflow;camera")
endif()

# The camera's session opened at a Dataflow build (DataflowMediaSource.cpp, compiled in, with the
# runtime's media classes from libsimaai_dataflow) against the runtime's scripted RTSP server on 127.0.0.1: each way a
# camera cannot be opened as the build's error, and a camera that opens. No device.
# The scripted server is the runtime's test support: NeatDataflow's optional component test_support
# (the neat-dataflow-test-dev package).
if (SIMANEAT_DATAFLOW_LINKED AND NOT TARGET NeatDataflow::test_support)
  message(STATUS "unit_dataflow_camera_open_test: not built: the NeatDataflow package has no test_support "
    "component (neat-dataflow-test-dev, the runtime's scripted RTSP server)")
endif()
if (SIMANEAT_DATAFLOW_LINKED AND TARGET NeatDataflow::test_support AND
    NOT unit_dataflow_camera_open_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_camera_open_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_camera_open_test.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/runtime/DataflowMediaSource.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/internal/DataflowErrorMap.cpp
  )
  target_compile_definitions(unit_dataflow_camera_open_test PRIVATE
    SIMANEAT_WITH_DATAFLOW=1 SIMANEAT_WITH_DATAFLOW_MEDIA=1)
  target_link_libraries(unit_dataflow_camera_open_test PRIVATE
    NeatDataflow::test_support $<TARGET_FILE:NeatDataflow::dataflow>)
  target_include_directories(unit_dataflow_camera_open_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(unit_dataflow_camera_open_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  set_property(TEST unit_dataflow_camera_open_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# Matching by capture time with a camera as a branch: the scripted RTSP server's camera, decoded, so
# it runs where the decoder is.
if (SIMANEAT_DATAFLOW_LINKED AND TARGET NeatDataflow::test_support AND
    NOT unit_dataflow_camera_match_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_camera_match_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_camera_match_test.cpp
    ARGS --backend=dataflow
    LOCK_ACCELERATOR)
  target_link_libraries(unit_dataflow_camera_match_test PRIVATE NeatDataflow::test_support)
  set_tests_properties(unit_dataflow_camera_match_test PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_camera_match_test APPEND PROPERTY LABELS
    "unit;dataflow;modalix-only;codec")
  # The same program with a Model behind the camera; CI prepares its YOLOv8 package
  # (tools/ci/partition_devkit_e2e.py).
  simaneat_add_test(NAME dataflow_camera_model_match_test
    COMMAND unit_dataflow_camera_match_test --backend=dataflow --model)
  simaneat_append_ctest_env(dataflow_camera_model_match_test)
  set_tests_properties(dataflow_camera_model_match_test PROPERTIES TIMEOUT 180)
  set_property(TEST dataflow_camera_model_match_test APPEND PROPERTY LABELS
    "strict;e2e;dataflow;modalix-only;codec")
endif()

# A camera's frames sent as H.264 over RTP: the scripted RTSP server's camera, decoded and encoded,
# so it runs where the decoder and the encoder are.
if (SIMANEAT_DATAFLOW_LINKED AND TARGET NeatDataflow::test_support AND
    NOT unit_dataflow_video_sender_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_video_sender_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_video_sender_test.cpp
    ARGS --backend=dataflow
    LOCK_ACCELERATOR)
  target_link_libraries(unit_dataflow_video_sender_test PRIVATE NeatDataflow::test_support)
  set_tests_properties(unit_dataflow_video_sender_test PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_video_sender_test APPEND PROPERTY LABELS
    "unit;dataflow;modalix-only;codec")
endif()

# A camera's own H.264 or H.265 stream sent over RTP as it is, from the scripted RTSP server's camera
# to a socket, once on each backend; beside a decoder where that is.
if (SIMANEAT_DATAFLOW_LINKED AND TARGET NeatDataflow::test_support AND
    NOT unit_dataflow_camera_forward_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_camera_forward_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_camera_forward_test.cpp
    ARGS --backend=dataflow)
  target_link_libraries(unit_dataflow_camera_forward_test PRIVATE NeatDataflow::test_support)
  set_tests_properties(unit_dataflow_camera_forward_test PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_camera_forward_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_test(NAME unit_dataflow_camera_forward_test_gstreamer
    COMMAND unit_dataflow_camera_forward_test --backend=gstreamer)
  simaneat_append_ctest_env(unit_dataflow_camera_forward_test_gstreamer)
  set_tests_properties(unit_dataflow_camera_forward_test_gstreamer PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_camera_forward_test_gstreamer APPEND PROPERTY LABELS
    "strict;unit;dataflow")
  foreach(_backend dataflow gstreamer)
    set(_name unit_dataflow_camera_forward_test_decoder_${_backend})
    simaneat_add_test(NAME ${_name}
      COMMAND unit_dataflow_camera_forward_test --backend=${_backend} --decoder)
    simaneat_append_ctest_env(${_name})
    set_tests_properties(${_name} PROPERTIES TIMEOUT 300 RESOURCE_LOCK "accelerator-device")
    set_property(TEST ${_name} APPEND PROPERTY LABELS "strict;unit;dataflow;modalix-only;codec")
  endforeach()
endif()

# Matching by capture time with a Model behind a pushed Input, public API only. An end-to-end test:
# CI prepares its YOLOv8 package (tools/ci/partition_devkit_e2e.py), and it fails without one.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_pushed_model_match_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_pushed_model_match_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_pushed_model_match_test.cpp
    ARGS --backend=dataflow)
  set_tests_properties(unit_dataflow_pushed_model_match_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_pushed_model_match_test APPEND PROPERTY LABELS "e2e;dataflow")
endif()

# unit_tensor_metadata_test's Dataflow row (the pull helper's media duration) needs the runtime's
# headers; the test links nothing more.
if (SIMANEAT_DATAFLOW_LINKED AND TARGET unit_tensor_metadata_test)
  target_compile_definitions(unit_tensor_metadata_test PRIVATE SIMANEAT_WITH_DATAFLOW=1
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  target_include_directories(unit_tensor_metadata_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
endif()

# A process on the Dataflow backend never starts GStreamer and makes no GStreamer object
# (support/gstreamer_footprint.h). Its model scenarios run where --model=<package> is given.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_gstreamer_free_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_gstreamer_free_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_gstreamer_free_test.cpp
    ARGS --backend=dataflow
  )
  set_property(TEST unit_dataflow_gstreamer_free_test APPEND PROPERTY LABELS "unit;dataflow")
  # The same in a program that selects nothing: it runs on Dataflow, the default.
  simaneat_add_test(NAME unit_dataflow_gstreamer_free_test_default
    COMMAND unit_dataflow_gstreamer_free_test)
  simaneat_append_ctest_env(unit_dataflow_gstreamer_free_test_default)
  set_property(TEST unit_dataflow_gstreamer_free_test_default APPEND PROPERTY LABELS
    "strict;unit;dataflow")
endif()

# A test that compares the two backends. A process runs on one backend (set_backend), so it is two
# tests: `name` on GStreamer records what it pulls into a reference record, and `name`_dataflow on
# Dataflow runs the same and compares with the record (a ctest fixture runs the first before the
# second). `name` is registered by the caller with ARGS from simaneat_backend_pair_args; this adds
# the second test, with the first one's properties.
function(simaneat_backend_pair_args name out)
  set(${out} --backend=gstreamer --reference=${CMAKE_CURRENT_BINARY_DIR}/${name}.reference
    PARENT_SCOPE)
endfunction()

function(simaneat_add_backend_pair name)
  if (NOT TEST ${name})
    return()
  endif()
  simaneat_add_test(NAME ${name}_dataflow COMMAND ${name} --backend=dataflow
    --reference=${CMAKE_CURRENT_BINARY_DIR}/${name}.reference)
  foreach(_pair_prop LABELS ENVIRONMENT TIMEOUT SKIP_RETURN_CODE RESOURCE_LOCK)
    get_test_property(${name} ${_pair_prop} _pair_value)
    if (_pair_value)
      set_property(TEST ${name}_dataflow PROPERTY ${_pair_prop} "${_pair_value}")
    endif()
  endforeach()
  set_property(TEST ${name} APPEND PROPERTY FIXTURES_SETUP ${name}_reference)
  set_property(TEST ${name}_dataflow APPEND PROPERTY FIXTURES_REQUIRED ${name}_reference)
endfunction()

# The process's backend (neat/runtime.h: set_backend, backend). The first Model constructed or
# Graph built fixes it, so each case runs as a process of its own (--case=<name>). With the
# runtime in the build the default is Dataflow (case default: a program that selects nothing).
if (NOT unit_backend_setting_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  if (SIMANEAT_DATAFLOW_LINKED)
    add_pipeline_test(unit_backend_setting_test
      SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_backend_setting_test.cpp
      ARGS --case=default)
    set_property(TEST unit_backend_setting_test APPEND PROPERTY LABELS "unit;dataflow")
    foreach(_setting_case dataflow gstreamer race)
      simaneat_add_test(NAME unit_backend_setting_test_${_setting_case}
        COMMAND unit_backend_setting_test --case=${_setting_case})
      simaneat_append_ctest_env(unit_backend_setting_test_${_setting_case})
      set_property(TEST unit_backend_setting_test_${_setting_case} APPEND PROPERTY LABELS
        "strict;unit;dataflow")
    endforeach()
  else()
    add_pipeline_test(unit_backend_setting_test
      SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_backend_setting_test.cpp
      ARGS --case=without_dataflow)
    set_property(TEST unit_backend_setting_test APPEND PROPERTY LABELS "unit")
  endif()
endif()

# graphs of several public Inputs and Outputs on the Dataflow backend (named endpoints, fan-out
# by handle reuse, each Output's own link), on the public API only (--backend=dataflow).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_endpoints_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_endpoints_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_endpoints_test.cpp
    ARGS --backend=dataflow
  )
  set_tests_properties(unit_dataflow_endpoints_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_endpoints_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# Sample::attributes on the Dataflow backend: each frame's own, whatever is dropped, matched or
# pulled late, and a bounded number of them kept.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_attributes_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_attributes_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_attributes_test.cpp
    ARGS --backend=dataflow
  )
  set_tests_properties(unit_dataflow_attributes_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_attributes_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# The H.264 video of an MP4 or MOV file on the Dataflow backend. Its reader, and that of an HTTP
# camera, alone, with no decoder and no device; then nodes::groups::VideoInputGroup through the hardware decoder, against GStreamer's
# record.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_media_reader_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_media_reader_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_media_reader_test.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/runtime/DataflowMediaReader.cpp)
  target_compile_definitions(unit_dataflow_media_reader_test PRIVATE
    SIMANEAT_WITH_DATAFLOW=1 SIMANEAT_WITH_DATAFLOW_MEDIA=1
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  target_include_directories(unit_dataflow_media_reader_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(unit_dataflow_media_reader_test PRIVATE
    PkgConfig::AVFORMAT $<TARGET_FILE:NeatDataflow::dataflow>)
  set_property(TEST unit_dataflow_media_reader_test APPEND PROPERTY LABELS "unit;dataflow")
endif()
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_video_file_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_video_file_test _pair_args)
  add_pipeline_test(unit_dataflow_video_file_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_video_file_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_video_file_test PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_video_file_test APPEND PROPERTY LABELS
    "unit;dataflow;modalix-only;codec")
  simaneat_add_backend_pair(unit_dataflow_video_file_test)
  # The same program with a Model behind the file; CI prepares its YOLOv8 package
  # (tools/ci/partition_devkit_e2e.py).
  simaneat_add_test(NAME dataflow_video_file_model_test
    COMMAND unit_dataflow_video_file_test --backend=dataflow --model)
  simaneat_append_ctest_env(dataflow_video_file_model_test)
  set_tests_properties(dataflow_video_file_model_test PROPERTIES
    TIMEOUT 180 RESOURCE_LOCK "accelerator-device")
  set_property(TEST dataflow_video_file_model_test APPEND PROPERTY LABELS
    "strict;e2e;dataflow;modalix-only;codec")
endif()

# The Motion JPEG of an HTTP camera (nodes::groups::HttpMjpegDecodedInput), a server inside the test,
# through the hardware decoder, against GStreamer's record.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_http_camera_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_http_camera_test _pair_args)
  add_pipeline_test(unit_dataflow_http_camera_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_http_camera_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_http_camera_test PROPERTIES TIMEOUT 180)
  set_property(TEST unit_dataflow_http_camera_test APPEND PROPERTY LABELS
    "unit;dataflow;modalix-only;codec")
  simaneat_add_backend_pair(unit_dataflow_http_camera_test)
endif()

# The GenAI Graph fragments with a model of the test's own, which defines the members of the model
# classes that the fragments call: their sources are therefore compiled into the test.
if (SIMA_WITH_OPENCV AND OPENCV_FOUND AND
    NOT unit_genai_graph_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set(_genai_args --backend=gstreamer)
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_backend_pair_args(unit_genai_graph_test _genai_args)
  endif()
  add_pipeline_test(unit_genai_graph_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_genai_graph_test.cpp
      ${PROJECT_SOURCE_DIR}/src/genai/GraphFragments.cpp
      ${PROJECT_SOURCE_DIR}/src/genai/nodes/SpeechTranscriberNode.cpp
      ${PROJECT_SOURCE_DIR}/src/genai/nodes/VisionLanguageNode.cpp
    ARGS ${_genai_args})
  set_tests_properties(unit_genai_graph_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_genai_graph_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    set_property(TEST unit_genai_graph_test APPEND PROPERTY LABELS "dataflow")
    simaneat_add_backend_pair(unit_genai_graph_test)
  endif()
endif()

# CombinePolicy::ByFrame and ByPts of pushed Inputs: the same bundles on both backends, what the
# Dataflow backend adds (limits, counts, texts), and its frames that wait, against the runtime alone.
if (SIMANEAT_DATAFLOW_LINKED AND NOT unit_combine_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_combine_test _pair_args)
  add_pipeline_test(unit_combine_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_combine_test.cpp
    ARGS ${_pair_args})
  set_property(TEST unit_combine_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_backend_pair(unit_combine_test)
endif()

# GraphLinkPolicy::RealtimeLatestByStream between an Input and Outputs, on both backends.
if (SIMANEAT_DATAFLOW_LINKED AND NOT unit_realtime_links_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_realtime_links_test _pair_args)
  add_pipeline_test(unit_realtime_links_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_realtime_links_test.cpp
    ARGS ${_pair_args})
  set_property(TEST unit_realtime_links_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_backend_pair(unit_realtime_links_test)
endif()
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_combine_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_combine_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_combine_test.cpp
    ARGS --backend=dataflow)
  set_tests_properties(unit_dataflow_combine_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_combine_test APPEND PROPERTY LABELS "unit;dataflow")
endif()
# What a Combine gives into a processing Node, on both backends: the kernels on the A65, and the
# same program with them on the EV74.
foreach(_target a65 ev74)
  set(_combine_node unit_dataflow_combine_node_test)
  if (_target STREQUAL "ev74")
    set(_combine_node unit_dataflow_combine_node_ev_test)
  endif()
  if (SIMANEAT_DATAFLOW_LINKED AND NOT _combine_node IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    simaneat_backend_pair_args(${_combine_node} _pair_args)
    add_pipeline_test(${_combine_node} LOCK_ACCELERATOR
      SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_combine_node_test.cpp
      ARGS ${_pair_args})
    string(TOUPPER "${_target}" _define)
    target_compile_definitions(${_combine_node} PRIVATE SIMA_BEVFUSION_TARGET_${_define}=1)
    set_tests_properties(${_combine_node} PROPERTIES TIMEOUT 300)
    set_property(TEST ${_combine_node} APPEND PROPERTY LABELS
      "e2e;dataflow;${_target};kernel-runner;modalix-only")
    simaneat_add_backend_pair(${_combine_node})
    # The same program with a Model behind the Node; CI prepares its YOLOv8 package
    # (tools/ci/partition_devkit_e2e.py).
    foreach(_backend gstreamer dataflow)
      set(_model_test ${_combine_node}_model_${_backend})
      simaneat_add_test(NAME ${_model_test} COMMAND ${_combine_node} --backend=${_backend} --model)
      simaneat_append_ctest_env(${_model_test})
      set_tests_properties(${_model_test} PROPERTIES
        TIMEOUT 300 RESOURCE_LOCK "accelerator-device")
      set_property(TEST ${_model_test} APPEND PROPERTY LABELS
        "strict;e2e;dataflow;${_target};kernel-runner;modalix-only")
    endforeach()
  endif()
endforeach()
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_combine_frames_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_combine_frames_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_combine_frames_test.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/runtime/DataflowCombine.cpp)
  target_compile_definitions(unit_dataflow_combine_frames_test PRIVATE SIMANEAT_WITH_DATAFLOW=1
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  target_include_directories(unit_dataflow_combine_frames_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(unit_dataflow_combine_frames_test PRIVATE
    $<TARGET_FILE:NeatDataflow::dataflow>)
  set_property(TEST unit_dataflow_combine_frames_test APPEND PROPERTY LABELS "unit;dataflow")
endif()
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_decode_geometry_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_decode_geometry_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_decode_geometry_test.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/runtime/DataflowDecodeGeometry.cpp)
  target_compile_definitions(unit_dataflow_decode_geometry_test PRIVATE SIMANEAT_WITH_DATAFLOW=1)
  set_property(TEST unit_dataflow_decode_geometry_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# Matching by capture time (OutputOptions::match_within, reuse_last): what the options and the
# branches may be, on both backends; what the graph compiler plans; and matches of pushed items.
if (NOT unit_match_options_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_match_options_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_match_options_test.cpp
    ARGS --backend=gstreamer
  )
  set_property(TEST unit_match_options_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_match_options_test_dataflow
      COMMAND unit_match_options_test --backend=dataflow)
    simaneat_append_ctest_env(unit_match_options_test_dataflow)
    set_property(TEST unit_match_options_test_dataflow APPEND PROPERTY LABELS "strict;unit;dataflow")
  endif()
endif()
if (SIMANEAT_DATAFLOW_LINKED)
  foreach(match_test IN ITEMS unit_dataflow_match_plan_test unit_dataflow_match_test
          unit_dataflow_match_examples_test)
    if (NOT ${match_test} IN_LIST PIPELINESESSION_TEST_BLACKLIST)
      add_pipeline_test(${match_test}
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/${match_test}.cpp
        ARGS --backend=dataflow
      )
      set_property(TEST ${match_test} APPEND PROPERTY LABELS "unit;dataflow")
    endif()
  endforeach()
  if (TARGET unit_dataflow_match_plan_test)
    # It reads the planned graph (DataflowGraphCompiler.h, the runtime's types).
    target_compile_definitions(unit_dataflow_match_plan_test PRIVATE SIMANEAT_WITH_DATAFLOW=1
      $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
    target_include_directories(unit_dataflow_match_plan_test SYSTEM PRIVATE
      $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  endif()
endif()

# The Dataflow backend's error table (DataflowErrorMap.cpp, compiled into the test because
# libsima_neat.so hides it): Core's code and whether its action is the GStreamer backend, for each
# runtime Error. No
# device is opened.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_error_map_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_error_map_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_error_map_test.cpp
    ${PROJECT_SOURCE_DIR}/src/pipeline/internal/DataflowErrorMap.cpp
  )
  target_compile_definitions(unit_dataflow_error_map_test PRIVATE SIMANEAT_WITH_DATAFLOW=1)
  target_include_directories(unit_dataflow_error_map_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(unit_dataflow_error_map_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  set_property(TEST unit_dataflow_error_map_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# Run's Tensor verbs, Graph::input/output and records, on both backends. One executable per
# test, registered once with --backend=gstreamer and, with the runtime in the build, once more with
# --backend=dataflow (label `dataflow`): the process runs on that backend (set_backend), so a Run
# the Dataflow backend does not carry fails.
foreach(_c2_test unit_run_verb_resolution_test unit_run_tensor_surface_test)
  if (NOT _c2_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    add_pipeline_test(${_c2_test}
      SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/${_c2_test}.cpp
      ARGS --backend=gstreamer)
    set_property(TEST ${_c2_test} APPEND PROPERTY LABELS "unit")
    if (SIMANEAT_DATAFLOW_LINKED)
      simaneat_add_test(NAME ${_c2_test}_dataflow COMMAND ${_c2_test} --backend=dataflow)
      simaneat_append_ctest_env(${_c2_test}_dataflow)
      set_property(TEST ${_c2_test}_dataflow APPEND PROPERTY LABELS "strict;unit;dataflow")
    endif()
  endif()
endforeach()
# A Run's statistics (RunStats, MeasureReport, Model::benchmark) on both backends, against the test's
# own clock reads: the Input -> Output rows anywhere, the model rows (registered on their own,
# --model-rows) with a YOLOv8 detection package (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE
# or SIMA_YOLO_TAR) and the EV74 on the Kernels firmware.
if (NOT unit_run_statistics_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_run_statistics_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_statistics_test.cpp
    ARGS --backend=gstreamer)
  set_tests_properties(unit_run_statistics_test PROPERTIES TIMEOUT 600)
  set_property(TEST unit_run_statistics_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_run_statistics_test_dataflow
      COMMAND unit_run_statistics_test --backend=dataflow)
    simaneat_append_ctest_env(unit_run_statistics_test_dataflow)
    set_tests_properties(unit_run_statistics_test_dataflow PROPERTIES TIMEOUT 600)
    set_property(TEST unit_run_statistics_test_dataflow APPEND PROPERTY LABELS "strict;unit;dataflow")
    simaneat_add_test(NAME run_statistics_model_rows_test_dataflow
      COMMAND unit_run_statistics_test --backend=dataflow --model-rows)
    simaneat_append_ctest_env(run_statistics_model_rows_test_dataflow)
    set_tests_properties(run_statistics_model_rows_test_dataflow PROPERTIES TIMEOUT 600
      RESOURCE_LOCK "accelerator-device")
    set_property(TEST run_statistics_model_rows_test_dataflow APPEND PROPERTY LABELS
      "strict;e2e;dataflow")
  endif()
  simaneat_add_test(NAME run_statistics_model_rows_test
    COMMAND unit_run_statistics_test --backend=gstreamer --model-rows)
  simaneat_append_ctest_env(run_statistics_model_rows_test)
  set_tests_properties(run_statistics_model_rows_test PROPERTIES TIMEOUT 600
    RESOURCE_LOCK "accelerator-device")
  set_property(TEST run_statistics_model_rows_test APPEND PROPERTY LABELS "strict;e2e")
endif()
# How many pulled outputs an application may hold while it pushes, and what the next pull says once
# it holds them all, on both backends through Model::build + Model::Runner of a YOLOv8 detection
# package (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR), with the EV74 on
# the Kernels firmware.
if (NOT unit_run_held_outputs_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_run_held_outputs_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_held_outputs_test.cpp
    ARGS --backend=gstreamer)
  set_tests_properties(unit_run_held_outputs_test PROPERTIES TIMEOUT 600)
  set_property(TEST unit_run_held_outputs_test APPEND PROPERTY LABELS "e2e")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_run_held_outputs_test_dataflow
      COMMAND unit_run_held_outputs_test --backend=dataflow)
    simaneat_append_ctest_env(unit_run_held_outputs_test_dataflow)
    set_tests_properties(unit_run_held_outputs_test_dataflow PROPERTIES TIMEOUT 600
      RESOURCE_LOCK "accelerator-device")
    set_property(TEST unit_run_held_outputs_test_dataflow APPEND PROPERTY LABELS "strict;e2e;dataflow")
  endif()
endif()
# The public Graph header without GStreamer's headers: no Run is built, so no backend is involved.
if (NOT unit_graph_header_no_gstreamer_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_graph_header_no_gstreamer_test
    ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_graph_header_no_gstreamer_test.cpp)
  set_property(TEST unit_graph_header_no_gstreamer_test APPEND PROPERTY LABELS "unit")
endif()

# The torture list on the public API (stop during a blocked push, stop during a pending
# pull, close_input with queued messages, two pushers, a lease outliving the Run), registered per
# backend as the tensor-surface tests are. Subject of the sanitizer runs.
if (NOT unit_run_torture_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_run_torture_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_torture_test.cpp
    ARGS --backend=gstreamer)
  set_tests_properties(unit_run_torture_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_run_torture_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_run_torture_test_dataflow
      COMMAND unit_run_torture_test --backend=dataflow)
    simaneat_append_ctest_env(unit_run_torture_test_dataflow)
    set_tests_properties(unit_run_torture_test_dataflow PROPERTIES TIMEOUT 300)
    set_property(TEST unit_run_torture_test_dataflow APPEND PROPERTY LABELS "strict;unit;dataflow")
  endif()
endif()

# What ends a blocked push or a waiting pull when the thread it waits for goes away: close_input,
# and a deprecated form called by that thread (it works on GStreamer; on Dataflow it fails and ends
# the Run). Registered per backend as the torture test is.
if (NOT unit_run_push_release_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_run_push_release_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_push_release_test.cpp
    ARGS --backend=gstreamer)
  set_tests_properties(unit_run_push_release_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_run_push_release_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_run_push_release_test_dataflow
      COMMAND unit_run_push_release_test --backend=dataflow)
    simaneat_append_ctest_env(unit_run_push_release_test_dataflow)
    set_tests_properties(unit_run_push_release_test_dataflow PROPERTIES TIMEOUT 300)
    set_property(TEST unit_run_push_release_test_dataflow APPEND PROPERTY LABELS
      "strict;unit;dataflow")
  endif()
endif()

# what a push keeps of the pushed tensor and when it lets go, registered per
# backend as the torture test is. On Dataflow also which tensors are wrapped and which copied.
if (NOT unit_run_push_wrap_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_run_push_wrap_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_push_wrap_test.cpp
    ARGS --backend=gstreamer)
  set_tests_properties(unit_run_push_wrap_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_run_push_wrap_test APPEND PROPERTY LABELS "unit")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME unit_run_push_wrap_test_dataflow
      COMMAND unit_run_push_wrap_test --backend=dataflow)
    simaneat_append_ctest_env(unit_run_push_wrap_test_dataflow)
    set_tests_properties(unit_run_push_wrap_test_dataflow PROPERTIES TIMEOUT 300)
    set_property(TEST unit_run_push_wrap_test_dataflow APPEND PROPERTY LABELS
      "strict;unit;dataflow")
  endif()
endif()

# With the runtime in the build: the differential test, the same graph and input sequence on
# each backend, GStreamer's record compared by the Dataflow run (simaneat_add_backend_pair).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_run_backend_differential_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_run_backend_differential_test _pair_args)
  add_pipeline_test(unit_run_backend_differential_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_backend_differential_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_run_backend_differential_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_run_backend_differential_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_backend_pair(unit_run_backend_differential_test)
endif()

# SSD and SuperPoint decodes of heads that the test makes, on both backends; on the A65 alone.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_decode_families_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_decode_families_test _pair_args)
  add_pipeline_test(unit_dataflow_decode_families_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_decode_families_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_decode_families_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_decode_families_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_backend_pair(unit_dataflow_decode_families_test)
endif()

# Processing Nodes that a program adds itself, without a Model (Dequant, Cast), on both backends:
# GStreamer's record compared by the Dataflow run (simaneat_add_backend_pair). Their kernels run on
# the A65.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_nodes_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_nodes_test _pair_args)
  add_pipeline_test(unit_dataflow_nodes_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_nodes_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_nodes_test PROPERTIES TIMEOUT 300)
  # In which memory a result lies, only the runtime's message says.
  target_compile_definitions(unit_dataflow_nodes_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  target_include_directories(unit_dataflow_nodes_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(unit_dataflow_nodes_test PRIVATE $<TARGET_FILE:NeatDataflow::dataflow>)
  set_property(TEST unit_dataflow_nodes_test APPEND PROPERTY LABELS "unit;dataflow")
  simaneat_add_backend_pair(unit_dataflow_nodes_test)
endif()

if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_image_nodes_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_image_nodes_test _pair_args)
  add_pipeline_test(unit_dataflow_image_nodes_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_image_nodes_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_image_nodes_test PROPERTIES TIMEOUT 300)
  target_compile_definitions(unit_dataflow_image_nodes_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  target_include_directories(unit_dataflow_image_nodes_test SYSTEM PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(unit_dataflow_image_nodes_test PRIVATE $<TARGET_FILE:NeatDataflow::dataflow>)
  set_property(TEST unit_dataflow_image_nodes_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_image_nodes_test)
endif()

# the MLA-only model route on the Dataflow backend (Feed -> MlaOp -> Fetch), against GStreamer's
# record (simaneat_add_backend_pair), on the public API only. It needs the MLA and a compiled model
# (--mla-model, SIMA_RESNET50_TAR or SIMA_TEST_MLA_ONLY_MODEL). The row `padding` runs once more,
# with a model whose input buffer is longer than its tensor (SIMA_TEST_PADDED_MODEL_PACKAGE).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_mla_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_mla_route_test _pair_args)
  add_pipeline_test(unit_dataflow_mla_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_mla_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_mla_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_mla_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_mla_route_test)
  simaneat_add_test(NAME unit_dataflow_mla_route_padding_test
    COMMAND unit_dataflow_mla_route_test --backend=dataflow --row padding)
  simaneat_append_ctest_env(unit_dataflow_mla_route_padding_test)
  set_tests_properties(unit_dataflow_mla_route_padding_test PROPERTIES TIMEOUT 300
    RESOURCE_LOCK "accelerator-device")
  set_property(TEST unit_dataflow_mla_route_padding_test APPEND PROPERTY LABELS
    "strict;e2e;dataflow")
endif()

# A model package's whole route: Input -> Model::preprocess() -> inference() -> postprocess()
# -> Output with the kernel stages on the A65, on both backends (simaneat_add_backend_pair), public
# API only.
# It needs the MLA and a compiled model package (--model-package, SIMA_TEST_MODEL_PACKAGE or
# SIMA_RESNET50_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_model_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_model_route_test _pair_args)
  add_pipeline_test(unit_dataflow_model_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_model_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_model_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_model_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_model_route_test)
endif()

# The stage key of a model route's output and the Sample label drawn from the stage's name, with
# GraphOptions' element-name prefix and suffix set or not, on both backends
# (simaneat_add_backend_pair), public API only. It needs the MLA and a compiled model package
# (--model-package, SIMA_TEST_MODEL_PACKAGE or SIMA_RESNET50_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_run_stage_key_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_run_stage_key_test _pair_args)
  add_pipeline_test(unit_run_stage_key_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_run_stage_key_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_run_stage_key_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_run_stage_key_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_run_stage_key_test)
endif()

# The image preproc stage: Input -> Model::preprocess() -> Output of a detection model
# on both backends (simaneat_add_backend_pair), public API only. It needs the EV74 on the Kernels
# firmware and a model package with an image input (--model-package, SIMA_TEST_PREPROC_MODEL_PACKAGE
# or SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_preproc_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_preproc_route_test _pair_args)
  add_pipeline_test(unit_dataflow_preproc_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_preproc_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_preproc_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_preproc_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_preproc_route_test)
endif()

# An MLA stage that publishes several tensors, in one output buffer or several: Input ->
# Model::inference() -> Output, and Input -> Model::preprocess() -> Model::inference() -> Output,
# of a detection model on both backends (simaneat_add_backend_pair), public API only. It needs the
# MLA and a
# model package whose MLA stage publishes several tensors (--model-package,
# SIMA_TEST_PACKED_MODEL_PACKAGE or SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_packed_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_packed_route_test _pair_args)
  add_pipeline_test(unit_dataflow_packed_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_packed_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_packed_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_packed_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_packed_route_test)
endif()

# A model of several inputs: Model::build with the model's tensors and its Runner, on both
# backends (simaneat_add_backend_pair), public API only. It needs the MLA, the EV74 on the Kernels
# firmware and a model package of a model of several inputs (--model-package or
# SIMA_TEST_INPUTS_MODEL_PACKAGE).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_inputs_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_inputs_route_test _pair_args)
  add_pipeline_test(unit_dataflow_inputs_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_inputs_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_inputs_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_inputs_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_inputs_route_test)
endif()

# BoxDecode behind the MLA: Input -> Model::preprocess() -> Model::inference() ->
# Model::postprocess() -> Output of a detection model on both backends (simaneat_add_backend_pair),
# public API only. It needs the MLA, the EV74 on the Kernels firmware and a YOLOv8 detection model
# package (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_boxdecode_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_boxdecode_route_test _pair_args)
  add_pipeline_test(unit_dataflow_boxdecode_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_boxdecode_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_boxdecode_route_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_boxdecode_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_boxdecode_route_test)
endif()

# simaai::neat::stages:: on both backends; it needs what unit_dataflow_boxdecode_route_test does.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_stages_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_stages_test _pair_args)
  add_pipeline_test(unit_dataflow_stages_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_stages_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_stages_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_stages_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_stages_test)
endif()

# Frames of a size that changes between pushes, and NV12 frames, on the Dataflow backend:
# the routes of a detection model with the image preproc in front, against GStreamer's record
# for the same pushes (simaneat_add_backend_pair). Needs the EV74 on the Kernels firmware and a
# compiled YOLOv8 detection package (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or
# SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_frame_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_frame_route_test _pair_args)
  add_pipeline_test(unit_dataflow_frame_route_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_frame_route_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_frame_route_test PROPERTIES TIMEOUT 600)
  set_property(TEST unit_dataflow_frame_route_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_frame_route_test)
endif()

# A Model's own entry points on the Dataflow backend: Model::build (with a seed and without), the
# Runner's verbs, Model::run and Model::execution_plan of a YOLOv8 detection model, against
# GStreamer's record for the same calls (simaneat_add_backend_pair), public API only. Needs the
# EV74 on the Kernels firmware and a compiled YOLOv8 detection package (--model-package,
# SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_model_entry_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_dataflow_model_entry_test _pair_args)
  add_pipeline_test(unit_dataflow_model_entry_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_model_entry_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_dataflow_model_entry_test PROPERTIES TIMEOUT 600)
  set_property(TEST unit_dataflow_model_entry_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_dataflow_model_entry_test)
endif()

# A Graph that holds a Model, saved and loaded, gives the bytes of the Graph that was saved, on both
# backends (simaneat_add_backend_pair), public API only. Needs the MLA and a compiled YOLOv8s
# (SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND NOT graph_save_load_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(graph_save_load_test _pair_args)
  add_pipeline_test(graph_save_load_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/graph_save_load_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(graph_save_load_test PROPERTIES TIMEOUT 300)
  set_property(TEST graph_save_load_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(graph_save_load_test)
endif()

# The time per node of a measurement: the same rows as GStreamer's, from its record
# (simaneat_add_backend_pair). Needs the EV74 on the Kernels firmware and a compiled YOLOv8
# detection package (--model-package, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR).
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_node_metrics_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_backend_pair_args(unit_node_metrics_test _pair_args)
  add_pipeline_test(unit_node_metrics_test LOCK_ACCELERATOR
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_node_metrics_test.cpp
    ARGS ${_pair_args})
  set_tests_properties(unit_node_metrics_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_node_metrics_test APPEND PROPERTY LABELS "e2e;dataflow")
  simaneat_add_backend_pair(unit_node_metrics_test)
endif()

# The Dataflow backend's model-route planner as a pure function: every decline it can return,
# on manifests Core renders for real models and on copies of them changed in one field. No device
# is opened. It needs a YOLOv8 detection package (--model-package,
# SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR) and, for some rows, five other packages, which
# --all-packages makes it require.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_route_plan_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_route_plan_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_route_plan_test.cpp
    ARGS --all-packages)
  # The row `decoded` reads the planned route's ports (DataflowModelRoute.h, the runtime's types).
  target_compile_definitions(unit_dataflow_route_plan_test PRIVATE SIMANEAT_WITH_DATAFLOW=1)
  target_include_directories(unit_dataflow_route_plan_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(unit_dataflow_route_plan_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  set_tests_properties(unit_dataflow_route_plan_test PROPERTIES TIMEOUT 300)
  set_property(TEST unit_dataflow_route_plan_test APPEND PROPERTY LABELS "e2e;dataflow")
endif()

# The Dataflow plan of every kernel Node of a program's own: no device and no package.
if (SIMANEAT_DATAFLOW_LINKED AND
    NOT unit_dataflow_node_plan_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(unit_dataflow_node_plan_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_dataflow_node_plan_test.cpp)
  target_compile_definitions(unit_dataflow_node_plan_test PRIVATE SIMANEAT_WITH_DATAFLOW=1)
  target_include_directories(unit_dataflow_node_plan_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(unit_dataflow_node_plan_test PRIVATE
    $<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>)
  set_tests_properties(unit_dataflow_node_plan_test PROPERTIES TIMEOUT 60)
  set_property(TEST unit_dataflow_node_plan_test APPEND PROPERTY LABELS "unit;dataflow")
endif()

# The delivery-mode flag is cached; exercise the same contract in separate processes. It chooses how
# an appsink delivers, so the second row is the GStreamer backend's.
if (TARGET unit_inputstream_idle_resume_test)
  set_tests_properties(unit_inputstream_idle_resume_test PROPERTIES
    TIMEOUT 30)
  set_property(TEST unit_inputstream_idle_resume_test APPEND PROPERTY ENVIRONMENT
    "SIMA_INPUTSTREAM_USE_APPSINK_CALLBACKS=0" "SIMA_INPUTSTREAM_PREFLIGHT_RUN=")
  simaneat_add_test(NAME unit_inputstream_idle_resume_callbacks_test
    COMMAND unit_inputstream_idle_resume_test)
  simaneat_append_ctest_env(unit_inputstream_idle_resume_callbacks_test)
  set_tests_properties(unit_inputstream_idle_resume_callbacks_test PROPERTIES
    TIMEOUT 30 LABELS "strict;unit;gstreamer")
  set_property(TEST unit_inputstream_idle_resume_callbacks_test APPEND PROPERTY ENVIRONMENT
    "SIMA_INPUTSTREAM_USE_APPSINK_CALLBACKS=1" "SIMA_INPUTSTREAM_PREFLIGHT_RUN="
    "SIMA_TEST_BACKEND=gstreamer")
endif()

if (TARGET unit_genai_server_port_in_use_regression_test)
  set_tests_properties(unit_genai_server_port_in_use_regression_test PROPERTIES TIMEOUT 60)
endif()

# Keep host dispatch evidence separate from the real DMA allocation requirement.
if (TARGET unit_inputstream_cpu_gst_copy_test)
  target_link_libraries(unit_inputstream_cpu_gst_copy_test PRIVATE SimaScheduler::frontend)
  set_tests_properties(unit_inputstream_cpu_gst_copy_test PROPERTIES TIMEOUT 30)
  simaneat_add_test(NAME unit_inputstream_cpu_gst_copy_dma_test
    COMMAND unit_inputstream_cpu_gst_copy_test --device)
  simaneat_append_ctest_env(unit_inputstream_cpu_gst_copy_dma_test)
  set_tests_properties(unit_inputstream_cpu_gst_copy_dma_test PROPERTIES
    TIMEOUT 30 LABELS "strict;unit;gstreamer;dma")
endif()

# This metadata fixture uses assert for its runtime checks, including publication setup.
target_compile_options(unit_terminal_output_contract_query_test PRIVATE -UNDEBUG)

# Exercise cold instance isolation without requiring a target-only A65 catalogue.
simaneat_add_test(NAME unit_kernel_runner_instances_test
  COMMAND unit_kernel_runner_integration_test --instance-only)
simaneat_append_ctest_env(unit_kernel_runner_instances_test)
set_tests_properties(unit_kernel_runner_instances_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")
target_link_libraries(unit_graph_build_ownership_test PRIVATE SimaScheduler::frontend)
target_link_libraries(unit_model_archive_loader_test PRIVATE ${CMAKE_DL_LIBS})

# The MPK-derived publication regression directly invokes Scheduler's public
# storage/admission API; do not rely on transitive Core DSO symbol leakage.
target_link_libraries(unit_mpk_decoder_test PRIVATE
  SimaScheduler::frontend )

# BEVFusion/PointPillars kernel Nodes. The references are exact only without FMA
# contraction. Node admission needs the Scheduler set that bundles the pinned Kernels.
foreach(_target unit_bevfusion_kernel_requests_test unit_bevfusion_kernel_nodes_test)
  if (TARGET ${_target})
    target_compile_options(${_target} PRIVATE -ffp-contract=off)
    set_property(TEST ${_target} APPEND PROPERTY LABELS "contracts")
  endif()
endforeach()
if (TARGET unit_bevfusion_kernel_nodes_test)
  target_link_libraries(unit_bevfusion_kernel_nodes_test PRIVATE SimaScheduler::frontend)
endif()

target_sources(unit_output_metadata_cache_contract_test
  PRIVATE runtime_segment_allocator_fixture.cpp)

# Failures in one metadata or policy case must not hide the other contracts.
foreach(change RANGE 1 5)
  set(case_name "unit_output_metadata_cache_contract_change_${change}_test")
  simaneat_add_test(NAME ${case_name} COMMAND unit_output_metadata_cache_contract_test ${change})
  simaneat_append_ctest_env(${case_name})
  set_tests_properties(${case_name} PROPERTIES LABELS "strict;unit;contracts" TIMEOUT 30)
endforeach()
simaneat_add_test(NAME unit_output_metadata_cache_contract_bounds_test
  COMMAND unit_output_metadata_cache_contract_test bounds)
simaneat_append_ctest_env(unit_output_metadata_cache_contract_bounds_test)
set_tests_properties(unit_output_metadata_cache_contract_bounds_test PROPERTIES
  LABELS "strict;unit;contracts" TIMEOUT 30)
foreach(metadata table named-children shared-span nested-negative publication)
  set(case_name "unit_output_metadata_cache_contract_${metadata}_test")
  simaneat_add_test(NAME ${case_name} COMMAND unit_output_metadata_cache_contract_test ${metadata})
  simaneat_append_ctest_env(${case_name})
  set_tests_properties(${case_name} PROPERTIES LABELS "strict;unit;contracts" TIMEOUT 30)
endforeach()
foreach(policy RANGE 0 15)
  if (policy EQUAL 11)
    continue() # The base executable case is mixed Auto, the original overcopy regression.
  endif()
  set(case_name "unit_output_ownership_policy_contract_case_${policy}_test")
  simaneat_add_test(NAME ${case_name} COMMAND unit_output_ownership_policy_contract_test ${policy})
  simaneat_append_ctest_env(${case_name})
  set_tests_properties(${case_name} PROPERTIES LABELS "strict;unit;contracts" TIMEOUT 30)
endforeach()

foreach(binding loan alias different-span broadcast whole-retain whole-mixed whole-planes helper-negative binding-negative authority compact-authority route-authority name-precedence)
  set(case_name "unit_output_selected_carrier_${binding}_test")
  simaneat_add_test(NAME ${case_name} COMMAND unit_output_selected_carrier_contract_test ${binding})
  simaneat_append_ctest_env(${case_name})
  set_tests_properties(${case_name} PROPERTIES LABELS "strict;unit;contracts" TIMEOUT 30)
endforeach()

# This fixture uses Scheduler-owned test references; it must not rely on
# factory symbols incidentally exported by the Core shared library.
if (TARGET unit_fused_realtime_fast_path_options_test)
  target_link_libraries(unit_fused_realtime_fast_path_options_test PRIVATE SimaScheduler::ClientTestSupport)
endif()

foreach(canonical_test unit_metoak_depth_test unit_image_transform_render_test unit_image_transform_frontends_test unit_canonical_transform_lowering_test unit_canonical_visual_lowering_test unit_preproc_frame_adapter_test)
  target_link_libraries(${canonical_test} PRIVATE
    SimaScheduler::frontend  SimaScheduler::ClientTestSupport)
endforeach()

# Validate compiler carrier coordinates through real generic admission/binding.
# No numerical submission, but production allocation still uses the device DMA heap.
target_link_libraries(unit_canonical_graph_stage_admission_test PRIVATE
  SimaScheduler::frontend  )
set_tests_properties(unit_canonical_graph_stage_admission_test PROPERTIES
  LABELS "strict;unit;contracts;modalix" RESOURCE_LOCK "accelerator-device")

# Check Core-authored canonical requests against the installed generic Scheduler.
target_link_libraries(unit_processcvu_v2_mpk_encoding_test PRIVATE
  SimaScheduler::frontend
  )
# Execute those requests on each backend against the test's own reference,
# including the wide CBlock16 tile that once produced no EV74 output.
foreach(backend ev74 a65)
  simaneat_add_test(NAME processcvu_v2_mpk_encoding_${backend}_test
    COMMAND unit_processcvu_v2_mpk_encoding_test --${backend})
  simaneat_append_ctest_env(processcvu_v2_mpk_encoding_${backend}_test)
  set_tests_properties(processcvu_v2_mpk_encoding_${backend}_test PROPERTIES
    TIMEOUT 60 LABELS "strict;e2e;runtime;kernel-runner;modalix-only"
    RESOURCE_LOCK "accelerator-device")
endforeach()

# Exercise mutable current-frame facts with both the default reader policy and
# the explicit legacy static-preprocess shortcut. Compact facts always refresh.
if (TARGET unit_compact_core_decode_test)
  set_property(TEST unit_compact_core_decode_test APPEND PROPERTY ENVIRONMENT
    "SIMA_INPUTSTREAM_FAST_STATIC_PREPROC_META=0")
  simaneat_add_test(NAME unit_compact_core_decode_static_preproc_test
    COMMAND unit_compact_core_decode_test)
  simaneat_append_ctest_env(unit_compact_core_decode_static_preproc_test)
  set_tests_properties(unit_compact_core_decode_static_preproc_test PROPERTIES LABELS "strict;unit")
  set_property(TEST unit_compact_core_decode_static_preproc_test APPEND PROPERTY ENVIRONMENT
    "SIMA_INPUTSTREAM_FAST_STATIC_PREPROC_META=1")
endif()
if (TARGET unit_benchmark_report_test AND TARGET PkgConfig::YAML)
  target_link_libraries(unit_benchmark_report_test PRIVATE PkgConfig::YAML)
endif()

if (TARGET unit_telemetry_monitor_test AND TARGET PkgConfig::YAML)
  target_link_libraries(unit_telemetry_monitor_test PRIVATE PkgConfig::YAML)
endif()

# Optional frozen-corpus gate. The normal unit target uses synthetic JSON/ELF
# fixtures and is always available; this integration test is registered only
# when a developer/CI job explicitly supplies the external official corpus.
set(SIMANEAT_EVO_MPK_CORPUS_DIR "$ENV{SIMANEAT_EVO_MPK_CORPUS_DIR}" CACHE PATH
    "Directory containing the 12 frozen official EVO MPK archives")
if (SIMANEAT_EVO_MPK_CORPUS_DIR)
  simaneat_add_test(
    NAME integration_legacy_afe_evo_corpus_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tools/run_legacy_afe_evo_corpus_test.py
      --validator $<TARGET_FILE:unit_mpk_decoder_test>
      --corpus "${SIMANEAT_EVO_MPK_CORPUS_DIR}"
  )
  simaneat_append_ctest_env(integration_legacy_afe_evo_corpus_test)
  set_tests_properties(integration_legacy_afe_evo_corpus_test PROPERTIES
    LABELS "integration;model-contract;evo-corpus")
endif()

if (TARGET unit_power_telemetry_test)
  target_include_directories(unit_power_telemetry_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()

if (TARGET unit_lttng_plugin_percentiles_test)
  target_include_directories(unit_lttng_plugin_percentiles_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()
if (TARGET unit_linear_input_measurement_test)
  target_include_directories(unit_linear_input_measurement_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()
if (TARGET unit_lttng_trace_identity_test)
  target_include_directories(unit_lttng_trace_identity_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()

if (TARGET unit_plugin_failure_messages_test)
  set_property(TEST unit_plugin_failure_messages_test APPEND PROPERTY
    ENVIRONMENT "GST_REGISTRY_1_0=${CMAKE_BINARY_DIR}/sima_gst_registry_unit_plugin_failure_messages_test_v2.bin")
endif()

if (TARGET unit_gst_error_normalizer_test)
  # Keep GStreamer initialization and message construction serialized with the
  # broader test suite, whose tests may update the shared registry cache.
  target_include_directories(unit_gst_error_normalizer_test
    PRIVATE ${CMAKE_SOURCE_DIR}/src/pipeline/internal)
  set_tests_properties(unit_gst_error_normalizer_test PROPERTIES RUN_SERIAL TRUE)
endif()

if (TARGET unit_simaai_allocator_share_test)
  target_link_libraries(unit_simaai_allocator_share_test PRIVATE ${CMAKE_DL_LIBS})
endif()

if (TARGET unit_samplespec_test)
  target_include_directories(unit_samplespec_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()

add_pipeline_test(
  unit_appsrcimage_test
  ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_appsrcimage_test.cpp
  ARGS ${CMAKE_SOURCE_DIR}/test.jpg
)

add_pipeline_test(
  unit_image_group_runtime_test
  ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_image_group_runtime_test.cpp
  ARGS ${CMAKE_SOURCE_DIR}/test.jpg
)

if (NOT unit_image_group_runtime_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_add_test(NAME image_group_encoder_runtime_test
    COMMAND unit_image_group_runtime_test ${CMAKE_SOURCE_DIR}/test.jpg --encoder)
  simaneat_append_ctest_env(image_group_encoder_runtime_test)
  set_tests_properties(image_group_encoder_runtime_test PROPERTIES
    LABELS "strict;e2e;codec;encoder"
    RESOURCE_LOCK "accelerator-device"
    TIMEOUT 60)
  simaneat_add_test(NAME image_group_force_png_runtime_test
    COMMAND unit_image_group_runtime_test ${CMAKE_SOURCE_DIR}/test.jpg --force-png)
  simaneat_append_ctest_env(image_group_force_png_runtime_test)
  set_tests_properties(image_group_force_png_runtime_test PROPERTIES
    LABELS "strict;unit;codec;regression"
    TIMEOUT 60)
endif()

add_pipeline_test(
  unit_pipeline_io_test
  ${CMAKE_CURRENT_SOURCE_DIR}/unit_testing/unit_pipeline_io_test.cpp
  ARGS ${CMAKE_SOURCE_DIR}/test.jpg
)

add_pipeline_test(
  neat_tensor_device_placement_test
  ${CMAKE_CURRENT_SOURCE_DIR}/neat_tensor_device_placement_test.cpp
)
if(TEST neat_tensor_device_placement_test)
  set_tests_properties(neat_tensor_device_placement_test PROPERTIES TIMEOUT 30)
  target_link_libraries(neat_tensor_device_placement_test PRIVATE ${CMAKE_DL_LIBS})
  target_link_options(neat_tensor_device_placement_test PRIVATE -Wl,--export-dynamic-symbol=ioctl)
endif()

add_pipeline_test_strict(unit_tensor_transfer_exception_test
  SOURCES unit_testing/unit_tensor_transfer_exception_test.cpp
  LOCK_ACCELERATOR)
if(TARGET unit_tensor_transfer_exception_test)
  target_link_libraries(unit_tensor_transfer_exception_test PRIVATE ${CMAKE_DL_LIBS})
  target_link_options(unit_tensor_transfer_exception_test PRIVATE
    -Wl,--export-dynamic-symbol=gst_sample_new
    -Wl,--export-dynamic-symbol=gst_buffer_pool_acquire_buffer
    -Wl,--export-dynamic-symbol=gst_buffer_pool_set_active
    -Wl,--export-dynamic-symbol=_Znwm)
  set_tests_properties(unit_tensor_transfer_exception_test PROPERTIES
    LABELS "strict;unit;tensor;dmabuf;memory;regression"
    TIMEOUT 30)
endif()

foreach(heap cma dms mixed)
  set(test tensor_transfer_memory_lifecycle_${heap}_test)
  add_pipeline_test_strict(${test}
    SOURCES e2e_testing/tensor_transfer_memory_lifecycle_test.cpp
    ARGS ${heap}
    LOCK_ACCELERATOR)
  if (TEST ${test})
    target_link_libraries(${test} PRIVATE ${CMAKE_DL_LIBS})
    target_link_options(${test} PRIVATE -Wl,--export-dynamic-symbol=ioctl)
    set_tests_properties(${test} PROPERTIES
      LABELS "strict;e2e;tensor;dmabuf;memory;regression"
      TIMEOUT 60)
  endif()
endforeach()

foreach(test unit_appsrcimage_test unit_image_group_runtime_test unit_pipeline_io_test neat_tensor_device_placement_test)
  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "unit")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# Simple E2E tests
# ------------------------------------------------------------------------------
set(E2E_TESTS
  appsrc_videoconvert_fakesink_test
  appsrc_videoscale_fakesink_test
  async_stream_test
  caps_negotiation_matrix_regression_test
  decoder_download_test
  decoder_drop_on_resolution_change_test
  decoder_dynamic_caps_test
  decoder_visible_caps_test
  detessdequant_output_pool_test
  hybrid_graph_basic_test
  hybrid_graph_bundle_test
  graph_deterministic_routing_regression_test
  hybrid_graph_fanout_test
  hybrid_graph_multistream_scheduler_test
  hybrid_graph_stage_model_test
  open_input_caps_error_regression_test
  output_appsink_policy_test
  gst_data_adapter_runtime_regression_test
  preproc_standalone_test
  graph_naming_pipeline_integration_test
  graph_rtsp_lifecycle_regression_test
  graph_validate_report_regression_test
  stage_routing_regression_test
  stage_chain_cache_admission_test
  model_preproc_normalize_off_quantize_regression_test
  udp_output_loopback_integration_test
  multipart_header_capture_http_e2e_test
  multipart_header_capture_decode_e2e_test
)

foreach(test ${E2E_TESTS})
  add_pipeline_test(
    ${test}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/${test}.cpp
  )

  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "e2e")
  endif()
endforeach()

# Public EV correctness: one complete scenario matrix per affected kernel.
foreach(visual_kernel grider_fast track_descriptor track_klt)
  set(visual_test "${visual_kernel}_ev_test")
  add_pipeline_test(${visual_test}
    SOURCES e2e_testing/${visual_test}.cpp LOCK_ACCELERATOR)
  if (NOT visual_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${visual_test} APPEND PROPERTY LABELS
      "e2e;visual_frontend;ev74;customer_api;issue-regression")
    set_tests_properties(${visual_test} PROPERTIES TIMEOUT 180)
  endif()
endforeach()

add_pipeline_test(canonical_visual_stage_test
  SOURCES e2e_testing/canonical_visual_stage_test.cpp LOCK_ACCELERATOR)
target_link_libraries(canonical_visual_stage_test PRIVATE
  SimaScheduler::frontend
    SimaScheduler::ClientTestSupport)
set_tests_properties(canonical_visual_stage_test PROPERTIES
  TIMEOUT 90 LABELS "strict;e2e;runtime;kernel-runner;modalix-only")

# 4:2:2 MJPEG decodes to NV16 with pixels matching the same frame as 4:2:0 (NV12).
add_pipeline_test(mjpeg_422_decode_e2e_test
  SOURCES e2e_testing/mjpeg_422_decode_e2e_test.cpp LOCK_ACCELERATOR)
set_tests_properties(mjpeg_422_decode_e2e_test PROPERTIES
  TIMEOUT 90 LABELS "strict;e2e;runtime;kernel-runner;modalix-only;codec")

# Camera-free Metoak public Graph numerical/ownership regression.
add_pipeline_test(metoak_depth_ev_test
  SOURCES e2e_testing/metoak_depth_ev_test.cpp LOCK_ACCELERATOR)
target_compile_options(metoak_depth_ev_test PRIVATE -ffp-contract=off)
set_tests_properties(metoak_depth_ev_test PROPERTIES
  TIMEOUT 180 LABELS "strict;e2e;runtime;kernel-runner;modalix-only")

# Actual EV74 image frontends; no provider skips or CPU numerical fallback.
add_pipeline_test(image_transform_ev_test
  SOURCES e2e_testing/image_transform_ev_test.cpp LOCK_ACCELERATOR)
target_link_libraries(image_transform_ev_test PRIVATE
  SimaScheduler::frontend  )
target_compile_options(image_transform_ev_test PRIVATE -ffp-contract=off)
set_tests_properties(image_transform_ev_test PROPERTIES
  TIMEOUT 300 LABELS "strict;e2e;runtime;kernel-runner;modalix-only")
simaneat_add_test(NAME image_transform_encoder_ev_test COMMAND image_transform_ev_test --encoder)
simaneat_append_ctest_env(image_transform_encoder_ev_test)
set_tests_properties(image_transform_encoder_ev_test PROPERTIES
  TIMEOUT 90 LABELS "strict;e2e;runtime;kernel-runner;modalix-only;codec"
  RESOURCE_LOCK "accelerator-device")

add_pipeline_test(kernel_runner_preproc_retention_test
  SOURCES e2e_testing/kernel_runner_preproc_retention_test.cpp
  ARGS --legacy LOCK_ACCELERATOR)
target_link_libraries(kernel_runner_preproc_retention_test PRIVATE
  sima_neat_internal_headers SimaScheduler::frontend
  )
simaneat_add_test(NAME unit_kernel_runner_preproc_contract_test
  COMMAND kernel_runner_preproc_retention_test --preflight-only)
simaneat_append_ctest_env(unit_kernel_runner_preproc_contract_test)
set_tests_properties(unit_kernel_runner_preproc_contract_test PROPERTIES
  TIMEOUT 30 LABELS "strict;unit;contracts")
set_tests_properties(kernel_runner_preproc_retention_test PROPERTIES
  TIMEOUT 60 LABELS "strict;e2e;runtime;kernel-runner;modalix-only")
foreach(mode compact full)
  simaneat_add_test(NAME kernel_runner_preproc_retention_${mode}_test
    COMMAND kernel_runner_preproc_retention_test --${mode})
  simaneat_append_ctest_env(kernel_runner_preproc_retention_${mode}_test)
  set_tests_properties(kernel_runner_preproc_retention_${mode}_test PROPERTIES
    TIMEOUT 60 LABELS "strict;e2e;runtime;kernel-runner;modalix-only"
    RESOURCE_LOCK "accelerator-device")
endforeach()

# Public BEVFusion/PointPillars kernel correctness: one complete scenario matrix
# per kernel and target. A suite source is built once per target it runs on;
# SimaBEVPoolPlan and SimaCenterHeadDecode exist on A65 only. Byte-exact references need no FMA
# contraction.
foreach(bevfusion_suite sima_voxelize:ev74 sima_voxelize:a65 sima_pillar_scatter:ev74
    sima_pillar_scatter:a65 sima_bev_pool_plan:a65 sima_bev_pool:ev74 sima_bev_pool:a65
    sima_centerhead_decode:a65)
  string(REPLACE ":" ";" bevfusion_parts "${bevfusion_suite}")
  list(GET bevfusion_parts 0 bevfusion_kernel)
  list(GET bevfusion_parts 1 bevfusion_target)
  if (bevfusion_target STREQUAL "ev74")
    set(bevfusion_test "${bevfusion_kernel}_ev_test")
  else()
    set(bevfusion_test "${bevfusion_kernel}_a65_test")
  endif()
  add_pipeline_test(${bevfusion_test}
    SOURCES e2e_testing/${bevfusion_kernel}_test.cpp LOCK_ACCELERATOR)
  if (NOT bevfusion_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    string(TOUPPER "${bevfusion_target}" bevfusion_define)
    target_compile_definitions(${bevfusion_test} PRIVATE
      SIMA_BEVFUSION_TARGET_${bevfusion_define}=1)
    target_compile_options(${bevfusion_test} PRIVATE -ffp-contract=off)
    set_property(TEST ${bevfusion_test} APPEND PROPERTY LABELS
      "e2e;bevfusion;${bevfusion_target};customer_api;kernel-runner;modalix-only")
    set_tests_properties(${bevfusion_test} PROPERTIES TIMEOUT 180)
  endif()
endforeach()

# A kernel Node fed by graphs::Combine: the joined Bundle reaches the kernel
# segment as one tensor set. A65 SimaVoxelize is the smallest such graph.
add_pipeline_test(combine_kernel_input_a65_test
  SOURCES e2e_testing/combine_kernel_input_test.cpp LOCK_ACCELERATOR)
if (NOT combine_kernel_input_a65_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  target_compile_definitions(combine_kernel_input_a65_test PRIVATE SIMA_BEVFUSION_TARGET_A65=1)
  target_compile_options(combine_kernel_input_a65_test PRIVATE -ffp-contract=off)
  set_property(TEST combine_kernel_input_a65_test APPEND PROPERTY LABELS
    "e2e;bevfusion;a65;customer_api;kernel-runner;modalix-only")
  set_tests_properties(combine_kernel_input_a65_test PROPERTIES TIMEOUT 180)
endif()

# Public ResizeArgMax correctness. The operation runs on the EV74 only; the
# byte-exact reference needs no FMA contraction.
add_pipeline_test(resize_argmax_ev_test
  SOURCES e2e_testing/resize_argmax_test.cpp LOCK_ACCELERATOR)
if (NOT resize_argmax_ev_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  target_compile_definitions(resize_argmax_ev_test PRIVATE SIMA_BEVFUSION_TARGET_EV74=1)
  target_compile_options(resize_argmax_ev_test PRIVATE -ffp-contract=off)
  set_property(TEST resize_argmax_ev_test APPEND PROPERTY LABELS
    "e2e;segmentation;ev74;customer_api;kernel-runner;modalix-only")
  set_tests_properties(resize_argmax_ev_test PROPERTIES TIMEOUT 180)
endif()

add_pipeline_test(kernel_runner_public_cast_test
  SOURCES e2e_testing/kernel_runner_public_cast_test.cpp
  ARGS native LOCK_ACCELERATOR)
target_link_libraries(kernel_runner_public_cast_test PRIVATE SimaScheduler::frontend)
set_tests_properties(kernel_runner_public_cast_test PROPERTIES LABELS "strict;e2e;runtime;kernel-runner")
# Compact metadata is published on a GstBuffer, so these two rows are the GStreamer backend's.
foreach(mode compact)
  simaneat_add_test(NAME kernel_runner_public_preproc_${mode}_test COMMAND preproc_standalone_test ${mode})
  simaneat_append_ctest_env(kernel_runner_public_preproc_${mode}_test)
  set_tests_properties(kernel_runner_public_preproc_${mode}_test PROPERTIES
    TIMEOUT 60 LABELS "strict;e2e;runtime;kernel-runner;modalix-only" RESOURCE_LOCK "accelerator-device")
  simaneat_add_test(NAME kernel_runner_public_cast_${mode}_test COMMAND kernel_runner_public_cast_test ${mode})
  simaneat_append_ctest_env(kernel_runner_public_cast_${mode}_test)
  set_tests_properties(kernel_runner_public_cast_${mode}_test PROPERTIES
    TIMEOUT 60 LABELS "strict;e2e;runtime;kernel-runner" RESOURCE_LOCK "accelerator-device")
  set_property(TEST kernel_runner_public_preproc_${mode}_test kernel_runner_public_cast_${mode}_test
    APPEND PROPERTY ENVIRONMENT "SIMA_TEST_BACKEND=gstreamer")
endforeach()

set_tests_properties(detessdequant_output_pool_test PROPERTIES
  TIMEOUT 60
  RESOURCE_LOCK "accelerator-device"
)
set_property(TEST detessdequant_output_pool_test APPEND PROPERTY ENVIRONMENT
  "SIMA_PROCESSCVU_ALLOW_OVERFLOW_ALLOC=0;SIMA_PROCESSCVU_PREPARED_POOL_BUFFERS=0")

add_pipeline_test(
  ev74_four_process_rpmsg_concurrency_test
  SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/ev74_four_process_rpmsg_concurrency_test.cpp
)

if (NOT ev74_four_process_rpmsg_concurrency_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST ev74_four_process_rpmsg_concurrency_test APPEND PROPERTY
    LABELS "e2e;ev74;concurrency;direct-driver")
  set_tests_properties(ev74_four_process_rpmsg_concurrency_test PROPERTIES TIMEOUT 120)
endif()

# Runs when SIMA_NEAT_TEST_USB_CAMERA names a connected USB camera; skips otherwise.
add_pipeline_test_long(
  usb_camera_input_e2e_test
  SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/usb_camera_input_e2e_test.cpp
)

if (NOT usb_camera_input_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST usb_camera_input_e2e_test APPEND PROPERTY LABELS "e2e;camera;long")
  set_property(TEST usb_camera_input_e2e_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

add_pipeline_test_long(
  video_sender_adaptive_ingress_e2e_test
  SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/video_sender_adaptive_ingress_e2e_test.cpp
)

if (NOT video_sender_adaptive_ingress_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST video_sender_adaptive_ingress_e2e_test APPEND PROPERTY
    LABELS "e2e;codec;video_sender;real_media;long")
  set_property(TEST video_sender_adaptive_ingress_e2e_test APPEND PROPERTY
    RESOURCE_LOCK "accelerator-device;udp")
  set_tests_properties(video_sender_adaptive_ingress_e2e_test PROPERTIES TIMEOUT 600)

  foreach(encoder_case IN ITEMS h264 h265 mjpeg concurrent)
    set(encoder_test_name "encoder_${encoder_case}_contract_test")
    simaneat_add_test(NAME ${encoder_test_name}
      COMMAND video_sender_adaptive_ingress_e2e_test --scenario encoder_${encoder_case})
    simaneat_append_ctest_env(${encoder_test_name})
    set_tests_properties(${encoder_test_name} PROPERTIES
      LABELS "strict;e2e;codec;encoder;video_sender;gstreamer"
      RESOURCE_LOCK "accelerator-device;udp"
      TIMEOUT 120)
  endforeach()

  foreach(shape_case IN ITEMS "680;382" "672;384" "642;480")
    list(GET shape_case 0 shape_width)
    list(GET shape_case 1 shape_height)
    set(shape_test_name
      "video_sender_shape_${shape_width}x${shape_height}_e2e_test")
    simaneat_add_test(NAME ${shape_test_name}
      COMMAND video_sender_adaptive_ingress_e2e_test
        --scenario system_nv12_tight
        --width ${shape_width}
        --height ${shape_height})
    simaneat_append_ctest_env(${shape_test_name})
    set_property(TEST ${shape_test_name} APPEND PROPERTY
      LABELS "strict;long;e2e;codec;video_sender;arbitrary_shape;real_media;gstreamer")
    set_property(TEST ${shape_test_name} APPEND PROPERTY
      ENVIRONMENT "SIMA_TEST_IS_LONG=1")
    set_property(TEST ${shape_test_name} APPEND PROPERTY
      RESOURCE_LOCK "accelerator-device;udp")
    set_tests_properties(${shape_test_name} PROPERTIES TIMEOUT 120)
  endforeach()
endif()


add_pipeline_test(
  decoder_quality_compare_test
  SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/decoder_quality_compare_test.cpp
  ARGS --max-frames 40 --timeout-ms 20000
)

if (NOT decoder_quality_compare_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST decoder_quality_compare_test APPEND PROPERTY LABELS "e2e")
endif()

add_pipeline_test_long(
  preproc_build_input_repro_test
  ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/preproc_build_input_repro_test.cpp
)

if (NOT preproc_build_input_repro_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST preproc_build_input_repro_test APPEND PROPERTY LABELS "e2e")
endif()


# Two-thread push/pull must hand each consumer the output of its own input; the synchronous run()
# result for the same image is the reference. CI prepares the Model Browser resnet_18 w8a8 MPK.
add_pipeline_test(
  resnet18_async_consumer_visibility_test
  e2e_testing/resnet18_async_consumer_visibility_test.cpp
)

if (NOT resnet18_async_consumer_visibility_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST resnet18_async_consumer_visibility_test APPEND PROPERTY LABELS "e2e;img_classification")
endif()

# Dense depth on both input routes: output contract and storage, near-versus-far regions on two
# images, image route against tensor route, async against sync and a retained output. CI prepares
# the Model Browser depth_anything_v2_small w8a16 MPK.
add_pipeline_test(
  depth_anything_v2_small_test
  e2e_testing/depth_anything_v2_small_test.cpp
)

if (NOT depth_anything_v2_small_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST depth_anything_v2_small_test APPEND PROPERTY LABELS "e2e;depth_estimation")
endif()

# CLIP ViT-B/16: six images must each rank their own prompt first on both image routes. CI prepares
# the Model Browser clip_vit_b_16 w16a16 MPKs and the package's token embedding table.
add_pipeline_test_long(
  clip_zero_shot_test
  e2e_testing/clip_zero_shot_test.cpp
)

if (NOT clip_zero_shot_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST clip_zero_shot_test APPEND PROPERTY LABELS "e2e;classification")
endif()

# Two-output DETR on a host-preprocessed tensor: output contract, CPU decode, async against sync,
# retained outputs and input rejection. CI prepares the Model Browser detr_resnet_50 w8a8_mixed MPK.
add_pipeline_test(
  detr_resnet50_multi_output_test
  e2e_testing/detr_resnet50_multi_output_test.cpp
)

if (NOT detr_resnet50_multi_output_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST detr_resnet50_multi_output_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

# Two-component RF-DETR: backbone, top 300 proposals on the CPU, decoder, then CPU decode. CI
# prepares the Model Browser rf_detr_small w8a16_w16a16 backbone and decoder MPKs.
add_pipeline_test(
  rf_detr_small_pipeline_test
  e2e_testing/rf_detr_small_pipeline_test.cpp
)

if (NOT rf_detr_small_pipeline_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST rf_detr_small_pipeline_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

# The Stamp pushed into a Model of several inputs, on the RF-DETR Small decoder of the test above,
# registered once per backend. The two share no reference record: CI may run them on different
# DevKit shards. Neither can skip.
if (NOT model_inputs_stamp_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_pipeline_test(model_inputs_stamp_test
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/model_inputs_stamp_test.cpp
    ARGS --backend=gstreamer)
  set_property(TEST model_inputs_stamp_test APPEND PROPERTY LABELS "e2e")
  if (SIMANEAT_DATAFLOW_LINKED)
    simaneat_add_test(NAME model_inputs_stamp_test_dataflow
      COMMAND model_inputs_stamp_test --backend=dataflow)
    simaneat_append_ctest_env(model_inputs_stamp_test_dataflow)
    set_property(TEST model_inputs_stamp_test_dataflow APPEND PROPERTY LABELS
      "strict;e2e;dataflow")
  endif()
endif()

# Supertonic 3: the batch-2 vector estimator on synthetic inputs, then one guided latent update
# through the batch-1 vocoder. CI prepares the Model Browser supertonic_3 w8a16_w16a16
# vector_estimator and vocoder MPKs.
add_pipeline_test(
  supertonic3_batch2_test
  e2e_testing/supertonic3_batch2_test.cpp
)

if (NOT supertonic3_batch2_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST supertonic3_batch2_test APPEND PROPERTY LABELS "e2e;tts")
endif()

# EdgeTAM: four components and the CPU steps between them track a clicked object through shifted
# frames. CI prepares the Model Browser edgetam w16a16_w8a16_w16a16_w8a8 component MPKs.
add_pipeline_test_long(
  edgetam_tracking_test
  e2e_testing/edgetam_tracking_test.cpp
)

if (NOT edgetam_tracking_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST edgetam_tracking_test APPEND PROPERTY LABELS "e2e;segmentation")
endif()

# One executable, one CTest per Model Browser package. CI prepares each package only on the
# DevKit shard that runs its test (tools/ci/partition_devkit_e2e.py).
if (NOT model_browser_contract_suite_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_executable(
    model_browser_contract_suite_test
    e2e_testing/model_browser_contract_suite_test.cpp
  )
  add_dependencies(model_browser_contract_suite_test prepare_test_fixtures)
  target_link_libraries(model_browser_contract_suite_test PRIVATE
    sima_neat sima_neat_internal_headers)
  target_include_directories(model_browser_contract_suite_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
  )
  list(APPEND PIPELINESESSION_TEST_TARGETS model_browser_contract_suite_test)
  foreach(_mb dinov3_vit_s_16:w16a16 inception_v3:w8a8 segformer_b0_ade_512:w8a8 yolo26n_seg:w8a8 yolox_s:w8a8)
    string(REPLACE ":" ";" _mb_parts "${_mb}")
    list(GET _mb_parts 0 _mb_id)
    list(GET _mb_parts 1 _mb_variant)
    simaneat_add_test(
      NAME model_browser_contract_${_mb_id}
      COMMAND model_browser_contract_suite_test --id ${_mb_id} --variant ${_mb_variant}
    )
    simaneat_append_ctest_env(model_browser_contract_${_mb_id})
    set_property(TEST model_browser_contract_${_mb_id} APPEND PROPERTY
      LABELS "strict;e2e;long;modalix-only")
    set_property(TEST model_browser_contract_${_mb_id} APPEND PROPERTY
      RESOURCE_LOCK "accelerator-device")
    set_property(TEST model_browser_contract_${_mb_id} APPEND PROPERTY
      ENVIRONMENT "SIMA_TEST_IS_LONG=1")
  endforeach()
endif()

add_pipeline_test_long(
  model_archive_load_e2e_test
  e2e_testing/model_archive_load_e2e_test.cpp
)

if (NOT model_archive_load_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST model_archive_load_e2e_test APPEND PROPERTY LABELS "e2e;modelzoo;long")
endif()

add_pipeline_test(
  metadata_sender_udp_integration_test
  e2e_testing/metadata_sender_udp_integration_test.cpp
)

if (NOT metadata_sender_udp_integration_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST metadata_sender_udp_integration_test APPEND PROPERTY LABELS "e2e;metadata")
endif()

if (SimaLMM_FOUND)
  add_pipeline_test_long(genai_kv_cache_test e2e_testing/genai/genai_kv_cache_test.cpp)
  target_link_libraries(genai_kv_cache_test PRIVATE ${SIMANEAT_HTTPLIB_LIBRARY})
  if (NOT genai_kv_cache_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_kv_cache_test APPEND PROPERTY LABELS "e2e;genai;llima;server;long")
    set_property(TEST genai_kv_cache_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()
  add_pipeline_test_long(
    genai_llm_run_test
    e2e_testing/genai/genai_llm_run_test.cpp
  )

  if (NOT genai_llm_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_llm_run_test APPEND PROPERTY LABELS "e2e;genai;llima;long")
    set_property(TEST genai_llm_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_vlm_run_test
    SOURCES e2e_testing/genai/genai_vlm_run_test.cpp
    ARGS ${CMAKE_SOURCE_DIR}
  )

  if (NOT genai_vlm_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_vlm_run_test APPEND PROPERTY LABELS "e2e;genai;llima;vlm;long")
    set_property(TEST genai_vlm_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_graph_llm_run_test
    e2e_testing/genai/genai_graph_llm_run_test.cpp
  )

  if (NOT genai_graph_llm_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_graph_llm_run_test APPEND PROPERTY LABELS "e2e;genai;llima;graph;long")
    set_property(TEST genai_graph_llm_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_graph_vlm_run_test
    SOURCES e2e_testing/genai/genai_graph_vlm_run_test.cpp
    ARGS ${CMAKE_SOURCE_DIR}
  )

  if (NOT genai_graph_vlm_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_graph_vlm_run_test APPEND PROPERTY LABELS "e2e;genai;llima;graph;vlm;long")
    set_property(TEST genai_graph_vlm_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_asr_run_test
    SOURCES e2e_testing/genai/genai_asr_run_test.cpp
    ARGS ${CMAKE_SOURCE_DIR}
  )

  if (NOT genai_asr_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_asr_run_test APPEND PROPERTY LABELS "e2e;genai;llima;asr;long")
    set_property(TEST genai_asr_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_graph_asr_run_test
    SOURCES e2e_testing/genai/genai_graph_asr_run_test.cpp
    ARGS ${CMAKE_SOURCE_DIR}
  )

  if (NOT genai_graph_asr_run_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_graph_asr_run_test APPEND PROPERTY LABELS "e2e;genai;llima;graph;asr;long")
    set_property(TEST genai_graph_asr_run_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_server_http_test
    SOURCES e2e_testing/genai/genai_server_http_test.cpp
    ARGS ${CMAKE_SOURCE_DIR}
  )
  target_link_libraries(genai_server_http_test PRIVATE ${SIMANEAT_HTTPLIB_LIBRARY})

  if (NOT genai_server_http_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_server_http_test APPEND PROPERTY LABELS "e2e;genai;llima;server;long")
    set_property(TEST genai_server_http_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_server_reasoning_http_test
    e2e_testing/genai/genai_server_reasoning_http_test.cpp
  )
  target_link_libraries(genai_server_reasoning_http_test PRIVATE ${SIMANEAT_HTTPLIB_LIBRARY})

  if (NOT genai_server_reasoning_http_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_server_reasoning_http_test APPEND PROPERTY
      LABELS "e2e;genai;llima;server;reasoning;long")
    set_property(TEST genai_server_reasoning_http_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_mla_coexist_llm_first_test
    SOURCES e2e_testing/genai/genai_mla_coexist_test.cpp
    ARGS llm-first
  )

  if (NOT genai_mla_coexist_llm_first_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_mla_coexist_llm_first_test APPEND PROPERTY LABELS "e2e;genai;llima;long")
    set_property(TEST genai_mla_coexist_llm_first_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()

  add_pipeline_test_long(
    genai_mla_coexist_model_first_test
    SOURCES e2e_testing/genai/genai_mla_coexist_test.cpp
    ARGS model-first
  )

  if (NOT genai_mla_coexist_model_first_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST genai_mla_coexist_model_first_test APPEND PROPERTY LABELS "e2e;genai;llima;long")
    set_property(TEST genai_mla_coexist_model_first_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endif()
endif()

if (NOT decoder_quality_compare_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST decoder_quality_compare_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST decoder_quality_compare_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  set_property(TEST decoder_quality_compare_test
    APPEND PROPERTY ENVIRONMENT "SIMA_RTSP_PORT=8757"
  )
endif()

add_pipeline_test(
  preproc_dynamic_renegotiate_test
  ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/preproc_dynamic_renegotiate_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/e2e_utils.cpp
)

if (NOT preproc_dynamic_renegotiate_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST preproc_dynamic_renegotiate_test APPEND PROPERTY LABELS "e2e")
endif()

# ------------------------------------------------------------------------------
# Stress tests
# ------------------------------------------------------------------------------
set(STRESS_TESTS
  stress_graph_strict_sync_join_race_test
  stress_udp_metadata_burst_test
  stress_pipeline_build_repeated_test
  stress_model_lifecycle_test
  stress_graph_lifecycle_test
  stress_graph_validate_rtsp_churn_test
  stress_run_async_pressure_test
  stress_run_try_push_holder_race_test
  stress_graph_execution_test
)

foreach(test ${STRESS_TESTS})
  add_pipeline_test_long(
    ${test}
    ${CMAKE_CURRENT_SOURCE_DIR}/stress/${test}.cpp
  )

  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "stress")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# Security tests (model archive / MPK-contract / JSON abuse)
# ------------------------------------------------------------------------------
set(SECURITY_TESTS
  security_modelpack_matrix_test
)

foreach(test ${SECURITY_TESTS})
  add_pipeline_test(
    ${test}
    ${CMAKE_CURRENT_SOURCE_DIR}/security/${test}.cpp
  )

  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "security")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# Performance suites (binary metrics emitters; not default ctest)
# ------------------------------------------------------------------------------
set(PERF_TARGETS
  perf_runtime_encoder_test
  perf_runtime_graph_sync_rgb_test
  perf_runtime_graph_async_rgb_test
  perf_runtime_graph_fanout_test
  perf_runtime_graph_join_bundle_test
  perf_runtime_codec_mjpeg_decode_test
  perf_runtime_codec_h264_decode_test
  perf_runtime_codec_h265_decode_test
  perf_runtime_model_archive_load_test
  perf_yolov8s_boxdecode_test
  perf_yolox_seg_pose_payload_representative_test
  perf_yolox_seg_pose_payload_heavy_test
)

foreach(target ${PERF_TARGETS})
  add_executable(
    ${target}
    ${CMAKE_CURRENT_SOURCE_DIR}/perf/${target}.cpp
  )
  target_link_libraries(${target} PRIVATE sima_neat sima_neat_internal_headers)
  target_include_directories(${target}
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
  )
  if (target MATCHES "^perf_runtime_graph_(fanout|join_bundle)_test$")
    # They measure the runtime graph of GStreamer segments and stage nodes (graph::build), which the
    # Dataflow backend refuses.
    target_sources(${target} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/support/select_gstreamer_backend.cpp)
  endif()
  if (target MATCHES "^perf_runtime_codec_(mjpeg|h264|h265)_decode_test$")
    # They measure the decoder element of GStreamer on pictures that the program pushes. The Dataflow
    # backend decodes the stream of a camera only.
    target_sources(${target} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/support/select_gstreamer_backend.cpp)
  endif()
  if (target STREQUAL "perf_yolov8s_boxdecode_test")
    target_sources(${target}
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/e2e_utils.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection/obj_detection_utils.cpp
    )
  endif()
  if (target STREQUAL "perf_runtime_codec_h264_decode_test" OR
      target STREQUAL "perf_runtime_codec_h265_decode_test" OR
      target STREQUAL "perf_runtime_encoder_test")
    add_dependencies(${target} prepare_perf_codec_fixtures)
  endif()
  list(APPEND PIPELINESESSION_TEST_TARGETS ${target})
endforeach()

if (NOT perf_yolov8s_boxdecode_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  simaneat_add_test(
    NAME yolov8s_boxdecode_perf_smoke
    COMMAND perf_yolov8s_boxdecode_test ${CMAKE_SOURCE_DIR}
  )
  simaneat_append_ctest_env(yolov8s_boxdecode_perf_smoke)
  set_tests_properties(yolov8s_boxdecode_perf_smoke PROPERTIES
    LABELS "perf;yolov8;boxdecode;metrics;long;modalix-only"
    RESOURCE_LOCK "perf-device;accelerator-device"
    SKIP_RETURN_CODE 77
  )
  set_property(TEST yolov8s_boxdecode_perf_smoke
    APPEND PROPERTY ENVIRONMENT "SIMA_TEST_IS_LONG=1")
endif()

# Model-free payload API performance; no optional provider or skip path.
foreach(seg_pose_perf representative heavy)
  set(seg_pose_perf_target "perf_yolox_seg_pose_payload_${seg_pose_perf}_test")
  if (NOT seg_pose_perf_target IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    simaneat_add_test(NAME yolox_seg_pose_payload_${seg_pose_perf}_perf
      COMMAND ${seg_pose_perf_target})
    simaneat_append_ctest_env(yolox_seg_pose_payload_${seg_pose_perf}_perf)
    set_tests_properties(yolox_seg_pose_payload_${seg_pose_perf}_perf PROPERTIES
      LABELS "perf;boxdecode;metrics" TIMEOUT 300)
  endif()
endforeach()

set(PERF_PYTHON_TESTS
  test_codec_fixture_preparation
  test_perf_schema
  test_perf_classifier
  test_perf_comparator
  test_perf_matrix_failfast
  test_perf_encoder_matrix
  test_graph_run_schema
  test_graph_run_visualizer
)

set(PERF_PYTHON_TOOL_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/perf/tools")
file(MAKE_DIRECTORY "${PERF_PYTHON_TOOL_BUILD_DIR}")
file(GLOB PERF_PYTHON_TOOL_SOURCES
  CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/perf/tools/*.py"
)
foreach(perf_tool ${PERF_PYTHON_TOOL_SOURCES})
  get_filename_component(perf_tool_name "${perf_tool}" NAME)
  configure_file(
    "${perf_tool}"
    "${PERF_PYTHON_TOOL_BUILD_DIR}/${perf_tool_name}"
    COPYONLY
  )
endforeach()
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/perf/tools/codec_perf_fixtures.lock.json"
  "${PERF_PYTHON_TOOL_BUILD_DIR}/codec_perf_fixtures.lock.json"
  COPYONLY
)
# The copied fail-stop test resolves its default profile from this build tree.
# Materialize the unchanged required data alongside the copied tools, so it
# reaches the mocked timeout rather than failing baseline admission first.
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/perf/baselines"
  DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/perf")
configure_file(
  "${CMAKE_SOURCE_DIR}/tools/visualize_graph_run.py"
  "${CMAKE_BINARY_DIR}/tools/visualize_graph_run.py"
  COPYONLY
)

foreach(pytest ${PERF_PYTHON_TESTS})
  simaneat_add_test(
    NAME ${pytest}
    COMMAND python3 perf/tools/${pytest}.py
  )
  set_tests_properties(${pytest} PROPERTIES LABELS "perf;unit;host")
endforeach()

# ------------------------------------------------------------------------------
# Fuzz harnesses (opt-in via -DFUZZING=ON)
# ------------------------------------------------------------------------------
if (FUZZING)
  function(add_pipeline_fuzz_target name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE sima_neat sima_neat_internal_headers)
    target_include_directories(${name}
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
        ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
    )
    target_compile_options(${name} PRIVATE
      -fsanitize=fuzzer,address,undefined
      -fno-sanitize-recover=all
      -fno-omit-frame-pointer
      -O1
      -g
    )
    target_link_options(${name} PRIVATE -fsanitize=fuzzer,address,undefined)
    set_target_properties(${name} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests/fuzz
    )
    list(APPEND PIPELINESESSION_TEST_TARGETS ${name})
    set(PIPELINESESSION_TEST_TARGETS "${PIPELINESESSION_TEST_TARGETS}" PARENT_SCOPE)
  endfunction()

  add_pipeline_fuzz_target(
    fuzz_modelpack_json
    ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/fuzz_modelpack_json.cpp
  )
  add_pipeline_fuzz_target(
    fuzz_gst_pipeline_string
    ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/fuzz_gst_pipeline_string.cpp
  )
endif()

# ------------------------------------------------------------------------------
# Graph migration baselines and unified Graph tests
# ------------------------------------------------------------------------------
# Canonical units also cover the retained legacy graph API.
foreach(graph_migration_test
    unit_graph_compiler_determinism_test
    unit_graph_compiler_topology_test
    unit_graph_compiler_spec_validation_test
    unit_graph_join_bundle_test
    unit_graph_join_encoded_with_meta_test
    unit_graph_join_nodes_test
    unit_graph_stamp_frame_id_test
    unit_graph_strict_sync_store_test
    unit_graph_strict_sync_test
    unit_graph_backpressure_timeout_test
    unit_graph_run_option_validation_test
    unit_graph_stop_sequencing_test)
  if (NOT graph_migration_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${graph_migration_test} APPEND PROPERTY LABELS "graph-migration;legacy")
  endif()
endforeach()

set(GRAPH_MIGRATION_LEGACY_E2E_TESTS
  graph_migration_legacy_hybrid_graph_basic_test
  graph_migration_legacy_hybrid_graph_bundle_test
  graph_migration_legacy_hybrid_graph_fanout_test
  graph_migration_legacy_hybrid_graph_multistream_scheduler_test
  graph_migration_legacy_graph_deterministic_routing_regression_test
  graph_migration_legacy_stage_routing_regression_test
  graph_migration_legacy_hybrid_graph_stage_model_test
)

set(GRAPH_MIGRATION_LEGACY_E2E_SOURCES
  hybrid_graph_basic_legacy_runtime_test.cpp
  hybrid_graph_bundle_legacy_runtime_test.cpp
  hybrid_graph_fanout_legacy_runtime_test.cpp
  hybrid_graph_multistream_scheduler_legacy_runtime_test.cpp
  graph_deterministic_routing_legacy_runtime_test.cpp
  stage_routing_legacy_runtime_test.cpp
  hybrid_graph_stage_model_legacy_runtime_test.cpp
)

list(LENGTH GRAPH_MIGRATION_LEGACY_E2E_TESTS graph_migration_legacy_e2e_count)
math(EXPR graph_migration_legacy_e2e_last "${graph_migration_legacy_e2e_count} - 1")
foreach(index RANGE ${graph_migration_legacy_e2e_last})
  list(GET GRAPH_MIGRATION_LEGACY_E2E_TESTS ${index} graph_migration_test)
  list(GET GRAPH_MIGRATION_LEGACY_E2E_SOURCES ${index} graph_migration_source)
  add_pipeline_test(
    ${graph_migration_test}
    ${CMAKE_CURRENT_SOURCE_DIR}/graph_migration/legacy/${graph_migration_source}
  )

  if (NOT graph_migration_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${graph_migration_test} APPEND PROPERTY LABELS "e2e;graph-migration;legacy")
  endif()
endforeach()

add_pipeline_test(
  graph_migration_legacy_yolov8_variant_route_matrix_test
  graph_migration/legacy/yolov8_variant_route_matrix_legacy_graph_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT graph_migration_legacy_yolov8_variant_route_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_legacy_yolov8_variant_route_matrix_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;legacy")
endif()

add_pipeline_test(
  graph_migration_legacy_preproc_yolov8_matrix_test
  graph_migration/legacy/preproc_yolov8_matrix_legacy_graph_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT graph_migration_legacy_preproc_yolov8_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_legacy_preproc_yolov8_matrix_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;legacy")
endif()

add_executable(
  evo_route_matrix_legacy_runner
  ${CMAKE_CURRENT_SOURCE_DIR}/graph_migration/legacy/evo_route_matrix_legacy_runner.cpp
)
add_dependencies(evo_route_matrix_legacy_runner prepare_test_fixtures)
target_link_libraries(evo_route_matrix_legacy_runner PRIVATE sima_neat sima_neat_internal_headers)
target_include_directories(evo_route_matrix_legacy_runner
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
)
list(APPEND PIPELINESESSION_TEST_TARGETS evo_route_matrix_legacy_runner)

add_executable(
  evo_tput_bench
  ${CMAKE_CURRENT_SOURCE_DIR}/graph_migration/legacy/evo_tput_bench.cpp
)
add_dependencies(evo_tput_bench prepare_test_fixtures)
target_link_libraries(evo_tput_bench PRIVATE sima_neat sima_neat_internal_headers)
target_include_directories(evo_tput_bench
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
)
list(APPEND PIPELINESESSION_TEST_TARGETS evo_tput_bench)

add_executable(
  visual_frontend_tput_test
  ${CMAKE_CURRENT_SOURCE_DIR}/e2e_testing/visual_frontend_tput_test.cpp
)
add_dependencies(visual_frontend_tput_test prepare_test_fixtures)
target_link_libraries(visual_frontend_tput_test PRIVATE sima_neat sima_neat_internal_headers)
target_include_directories(visual_frontend_tput_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
)
list(APPEND PIPELINESESSION_TEST_TARGETS visual_frontend_tput_test)

function(add_visual_frontend_tput_preset_test name)
  set(options)
  set(oneValueArgs)
  set(multiValueArgs ENV LABELS)
  cmake_parse_arguments(VFT "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  simaneat_add_test(NAME ${name} COMMAND visual_frontend_tput_test)
  # Do not pin GST_PLUGIN_PATH here: this is the customer-style installed-runtime
  # smoke path, so GStreamer should discover the installed processcvu plugin the
  # same way an application does.  Keep only the library path needed by SDK/DevKit
  # test execution and the normal no-update guard.
  if (NOT "${SIMA_TEST_NEAT_LD_LIBRARY_PATH}" STREQUAL "")
    set_property(TEST ${name} APPEND PROPERTY
      ENVIRONMENT "LD_LIBRARY_PATH=${SIMA_TEST_NEAT_LD_LIBRARY_PATH}")
  endif()
  set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT "SIMA_CLI_CHECK_FOR_UPDATE=0" "SIMA_TEST_IS_LONG=0")
  foreach(_vft_env IN LISTS VFT_ENV)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT "${_vft_env}")
  endforeach()
  set_property(TEST ${name} APPEND PROPERTY LABELS "strict;e2e;visual_frontend;ev74")
  if (VFT_LABELS)
    set_property(TEST ${name} APPEND PROPERTY LABELS "${VFT_LABELS}")
  endif()
  set_tests_properties(${name} PROPERTIES
    RESOURCE_LOCK "accelerator-device"
    TIMEOUT 90
  )
endfunction()

# Small installed-runtime smoke presets: histogram, KLT no-detect tuple, and
# invalid histogram batch rejection. Numerical coverage lives in the three
# per-kernel EV tests above; these presets do not enable CPU golden checks.
add_visual_frontend_tput_preset_test(
  visual_frontend_customer_api_fast_test
  ENV
    "SIMA_VISUAL_TPUT_CASE=feature_histogram"
    "SIMA_VISUAL_TPUT_WIDTH=320"
    "SIMA_VISUAL_TPUT_HEIGHT=240"
    "SIMA_VISUAL_TPUT_BATCH=2"
    "SIMA_VISUAL_TPUT_MAX_FEATURES=64"
    "SIMA_VISUAL_TPUT_NUM_POINTS=32"
    "SIMA_VISUAL_TPUT_WARMUP=0"
    "SIMA_VISUAL_TPUT_ITERS=2"
    "SIMA_VISUAL_TPUT_KLT_DETECT=0"
    "SIMA_VISUAL_TPUT_CONTINUE_ON_FAIL=0"
    "SIMA_VISUAL_TPUT_REQUIRE_DETERMINISTIC=0"
    "SIMA_VISUAL_TPUT_CPU_GOLDEN=0"
    "SIMA_VISUAL_TPUT_REQUIRE_BOOLEAN_KLT_STATUS=0"
    "SIMA_VISUAL_TPUT_REQUIRE_PROCESSCVU_TIMING=1"
  LABELS "customer_api;fast"
)

add_visual_frontend_tput_preset_test(
  visual_frontend_customer_api_klt_no_detect_fast_test
  ENV
    "SIMA_VISUAL_TPUT_CASE=track_klt"
    "SIMA_VISUAL_TPUT_WIDTH=320"
    "SIMA_VISUAL_TPUT_HEIGHT=240"
    "SIMA_VISUAL_TPUT_BATCH=2"
    "SIMA_VISUAL_TPUT_MAX_FEATURES=64"
    "SIMA_VISUAL_TPUT_NUM_POINTS=32"
    "SIMA_VISUAL_TPUT_WARMUP=0"
    "SIMA_VISUAL_TPUT_ITERS=2"
    "SIMA_VISUAL_TPUT_KLT_DETECT=0"
    "SIMA_VISUAL_TPUT_CONTINUE_ON_FAIL=0"
    "SIMA_VISUAL_TPUT_REQUIRE_DETERMINISTIC=0"
    "SIMA_VISUAL_TPUT_CPU_GOLDEN=0"
    "SIMA_VISUAL_TPUT_REQUIRE_BOOLEAN_KLT_STATUS=0"
    "SIMA_VISUAL_TPUT_REQUIRE_PROCESSCVU_TIMING=1"
  LABELS "customer_api;fast;klt"
)

add_visual_frontend_tput_preset_test(
  visual_frontend_predispatch_guard_fast_test
  ENV
    "SIMA_VISUAL_TPUT_CASE=feature_histogram_batch_guard"
    "SIMA_VISUAL_TPUT_WIDTH=160"
    "SIMA_VISUAL_TPUT_HEIGHT=128"
    "SIMA_VISUAL_TPUT_WARMUP=0"
    "SIMA_VISUAL_TPUT_ITERS=1"
    "SIMA_VISUAL_TPUT_CONTINUE_ON_FAIL=0"
  LABELS "customer_api;fast;safety"
)

add_pipeline_test(
  graph_migration_phase1_graph_api_surface_test
  graph_migration/unified/graph_phase1_api_surface_test.cpp
)

if (NOT graph_migration_phase1_graph_api_surface_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase1_graph_api_surface_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified")
endif()

add_pipeline_test(
  graph_migration_phase2_composition_storage_test
  graph_migration/unified/graph_phase2_composition_storage_test.cpp
)

if (NOT graph_migration_phase2_composition_storage_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase2_composition_storage_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified")
endif()

add_pipeline_test(
  graph_migration_phase3_public_source_build_test
  graph_migration/unified/graph_phase3_public_source_build_test.cpp
)

if (NOT graph_migration_phase3_public_source_build_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_public_source_build_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified")
endif()

add_pipeline_test(
  graph_migration_phase3_public_graph_branching_test
  graph_migration/unified/phase3_public_graph_branching_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase3_public_graph_branching_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_public_graph_branching_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phase3;routing")
endif()

add_pipeline_test(
  graph_migration_phase4_named_endpoint_api_test
  graph_migration/unified/phase4_named_endpoint_api_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase4_named_endpoint_api_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase4_named_endpoint_api_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phase4;routing")
endif()

add_pipeline_test(
  graph_migration_phaseA0_endpoint_semantics_test
  graph_migration/unified/phaseA0_endpoint_semantics_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA0_endpoint_semantics_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA0_endpoint_semantics_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;phaseA0;routing")
endif()

add_pipeline_test(
  graph_migration_phaseA1_connected_fragment_import_test
  graph_migration/unified/phaseA1_connected_fragment_import_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA1_connected_fragment_import_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA1_connected_fragment_import_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;phaseA1;routing")
endif()

add_pipeline_test(
  graph_migration_connect_shared_names_test
  graph_migration/unified/connect_shared_names_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_connect_shared_names_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_connect_shared_names_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;connect")
endif()

add_pipeline_test(
  graph_migration_phaseA2_connect_overload_facade_test
  graph_migration/unified/phaseA2_connect_overload_facade_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA2_connect_overload_facade_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA2_connect_overload_facade_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA2;routing")
endif()

add_pipeline_test(
  graph_migration_phaseA3_branch_helper_test
  graph_migration/unified/phaseA3_branch_helper_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA3_branch_helper_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA3_branch_helper_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA3;routing")
endif()

add_pipeline_test(
  graph_migration_phaseA3_combine_helper_test
  graph_migration/unified/phaseA3_combine_helper_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA3_combine_helper_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA3_combine_helper_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA3;routing")
endif()

add_pipeline_test(
  graph_migration_phaseA4_connected_introspection_test
  graph_migration/unified/phaseA4_connected_introspection_test.cpp
)

if (NOT graph_migration_phaseA4_connected_introspection_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA4_connected_introspection_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;phaseA4;introspection")
endif()

add_pipeline_test(
  graph_migration_phaseA4_connected_save_load_test
  graph_migration/unified/phaseA4_connected_save_load_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA4_connected_save_load_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA4_connected_save_load_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA4;io")
endif()

add_pipeline_test(
  graph_migration_phaseA4_run_export_test
  graph_migration/unified/phaseA4_run_export_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA4_run_export_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA4_run_export_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA4;export")
endif()

add_pipeline_test(
  graph_migration_phaseA4_branched_report_demo
  graph_migration/unified/phaseA4_branched_report_demo.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phaseA4_branched_report_demo IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseA4_branched_report_demo
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phaseA4;export;demo")
endif()

add_pipeline_test(
  graph_migration_phaseC_model_endpoint_exposure_test
  graph_migration/unified/phaseC_model_endpoint_exposure_test.cpp
)

if (NOT graph_migration_phaseC_model_endpoint_exposure_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phaseC_model_endpoint_exposure_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;phaseC;model")
endif()

add_pipeline_test(
  graph_migration_phase3_lifecycle_backpressure_test
  graph_migration/unified/phase3_lifecycle_backpressure_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase3_lifecycle_backpressure_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_lifecycle_backpressure_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phase3;routing")
endif()

add_pipeline_test(
  graph_migration_phase3_metrics_report_test
  graph_migration/unified/phase3_metrics_report_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase3_metrics_report_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_metrics_report_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phase3;metrics")
endif()

add_pipeline_test(
  graph_migration_phase3_negative_diagnostics_test
  graph_migration/unified/phase3_negative_diagnostics_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase3_negative_diagnostics_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_negative_diagnostics_test
    APPEND PROPERTY LABELS "unit;graph-migration;unified;phase3;diagnostics")
endif()

add_pipeline_test(
  graph_migration_phase3_lazy_dynamic_spec_test
  graph_migration/unified/phase3_lazy_dynamic_spec_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
)

if (NOT graph_migration_phase3_lazy_dynamic_spec_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_lazy_dynamic_spec_test
    APPEND PROPERTY LABELS "e2e;graph-migration;unified;phase3")
endif()

add_pipeline_test(
  graph_migration_phase3_yolov8_bgr_bf16_preproc_test
  graph_migration/unified/phase3_yolov8_bgr_bf16_preproc_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT graph_migration_phase3_yolov8_bgr_bf16_preproc_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_yolov8_bgr_bf16_preproc_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;unified;phase3")
endif()

add_pipeline_test(
  graph_migration_phase3_connected_yolo_route_test
  graph_migration/unified/phase3_connected_yolo_route_test.cpp
  graph_migration/common/phase3_graph_test_utils.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT graph_migration_phase3_connected_yolo_route_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_phase3_connected_yolo_route_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;unified;phase3")
endif()

add_pipeline_test(
  graph_migration_unified_yolov8_variant_route_matrix_test
  graph_migration/unified/yolov8_variant_route_matrix_unified_graph_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT graph_migration_unified_yolov8_variant_route_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_unified_yolov8_variant_route_matrix_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;unified")
endif()

add_pipeline_test(
  graph_migration_unified_yolov8_graph_model_composition_test
  graph_migration/unified/yolov8_graph_model_composition_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT graph_migration_unified_yolov8_graph_model_composition_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_unified_yolov8_graph_model_composition_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;unified;graph-model-composition")
endif()

add_pipeline_test(
  graph_migration_unified_preproc_yolov8_matrix_test
  graph_migration/unified/preproc_yolov8_matrix_unified_graph_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT graph_migration_unified_preproc_yolov8_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graph_migration_unified_preproc_yolov8_matrix_test
    APPEND PROPERTY LABELS "e2e;obj_detection;graph-migration;unified")
endif()

# ------------------------------------------------------------------------------
# Tests with arguments
# ------------------------------------------------------------------------------
add_pipeline_test(
  file_read_test
  e2e_testing/file_read_test.cpp
  ARGS --image ${CMAKE_SOURCE_DIR}/test.jpg --w 256 --h 256
)

if (NOT file_read_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST file_read_test APPEND PROPERTY LABELS "e2e")
endif()

# ------------------------------------------------------------------------------
# Crash/correctness gate labels
# ------------------------------------------------------------------------------
foreach(test
    pull_timeout_regression_test
    caps_negotiation_matrix_regression_test
    stage_routing_regression_test
    graph_deterministic_routing_regression_test
    async_stream_test
    hybrid_graph_basic_test
    hybrid_graph_fanout_test
    unit_builder_test
    unit_caps_bridge_test
    unit_graph_compiler_spec_validation_test
    unit_graph_compiler_topology_test
    unit_graph_join_bundle_test
    unit_graph_join_encoded_with_meta_test
    unit_graph_stamp_frame_id_test
    unit_graph_strict_sync_store_test
      unit_modalix_contract_preflight_test
    unit_run_api_matrix_test
    unit_contracts_test
    unit_detection_types_bbox_test
    unit_gst_data_adapter_edge_test
    unit_nodes_test
    unit_outputspec_test
      unit_model_input_spec_contract_test
    unit_model_output_spec_contract_test
    unit_model_metadata_test
    unit_model_route_planner_test
    unit_model_stage_fragments_test
    graph_naming_pipeline_integration_test
    gst_data_adapter_runtime_regression_test
    unit_model_archive_loader_test
    unit_modelpack_compact_extraction_path_test
    unit_modelpack_process_root_test
    graph_rtsp_lifecycle_regression_test
    graph_validate_report_regression_test
    security_modelpack_matrix_test)
  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "crash-gate;regression")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# Runtime-core labels
# ------------------------------------------------------------------------------
foreach(test
    unit_run_api_matrix_test
    unit_model_infer_output_name_test
    unit_model_input_spec_contract_test
    unit_model_output_spec_contract_test
    unit_model_metadata_test
    unit_model_stage_fragments_test
    unit_graph_io_contract_test
    unit_graph_naming_transform_test
    unit_pipeline_internal_build_test
    unit_gst_data_adapter_edge_test
    unit_caps_bridge_test
    unit_simaai_guard_test
    unit_tensor_conversion_policy_test
    unit_tensor_image_mapping_test
    unit_detection_types_bbox_test
    unit_model_archive_loader_test
    unit_modelpack_compact_extraction_path_test
    unit_modelpack_process_root_test
    unit_modalix_contract_preflight_test
    graph_validate_report_regression_test
    graph_rtsp_lifecycle_regression_test
    graph_naming_pipeline_integration_test
    gst_data_adapter_runtime_regression_test
    stress_run_try_push_holder_race_test
    stress_graph_validate_rtsp_churn_test
    stress_pipeline_build_repeated_test)
  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "runtime-core")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# Negative-path labels
# ------------------------------------------------------------------------------
foreach(test
    unit_run_api_matrix_test
    unit_graph_io_contract_test
    unit_graph_compiler_topology_test
    unit_graph_compiler_spec_validation_test
    unit_model_archive_loader_test
    security_modelpack_matrix_test
    pull_timeout_regression_test
    graph_validate_report_regression_test
    graph_rtsp_lifecycle_regression_test
    gst_data_adapter_runtime_regression_test)
  if (NOT test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
    set_property(TEST ${test} APPEND PROPERTY LABELS "negative")
  endif()
endforeach()

# ------------------------------------------------------------------------------
# E2E pipelines – object detection
# ------------------------------------------------------------------------------
add_pipeline_test(
  async_yolov8_tput_test
  e2e_pipelines/obj_detection/async_yolov8_tput_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT async_yolov8_tput_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST async_yolov8_tput_test APPEND PROPERTY LABELS "e2e;obj_detection;perf;tput")
  set_property(TEST async_yolov8_tput_test APPEND PROPERTY RESOURCE_LOCK "perf-device")
endif()

add_pipeline_test_long(
  async_yolo26n_pose_w16a16_tput_test
  e2e_pipelines/obj_detection/async_yolo26n_pose_w16a16_tput_test.cpp
  e2e_pipelines/e2e_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)
if (NOT async_yolo26n_pose_w16a16_tput_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST async_yolo26n_pose_w16a16_tput_test APPEND PROPERTY
    LABELS "e2e;obj_detection;pose;smoke;modalix-only")
  set_property(TEST async_yolo26n_pose_w16a16_tput_test APPEND PROPERTY
    RESOURCE_LOCK "perf-device;accelerator-device")
endif()

add_pipeline_test(
  yolov8_model_benchmark_metrics_test
  e2e_pipelines/obj_detection/yolov8_model_benchmark_metrics_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT yolov8_model_benchmark_metrics_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST yolov8_model_benchmark_metrics_test
    APPEND PROPERTY LABELS "e2e;obj_detection;benchmark;metrics")
  set_property(TEST yolov8_model_benchmark_metrics_test APPEND PROPERTY
    RESOURCE_LOCK "perf-device;accelerator-device")
endif()

# The normal E2E CI lane selects this strict test via the e2e label. The mla-rt layer and stage
# latency passes must own an idle MLA, so also exclude every other CTest test while it runs.
add_pipeline_test_strict(
  yolov8_model_mla_stats_test
  e2e_pipelines/obj_detection/yolov8_model_mla_stats_test.cpp
  e2e_pipelines/e2e_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)
if (NOT yolov8_model_mla_stats_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_tests_properties(yolov8_model_mla_stats_test PROPERTIES
    LABELS "strict;e2e;obj_detection;benchmark;mla-layer-stats;mla-stage-stats"
    RUN_SERIAL TRUE
    RESOURCE_LOCK "perf-device;accelerator-device"
    TIMEOUT 240)
endif()

add_pipeline_test_long(
  yolov8_boxdecode_model_benchmark_test
  e2e_pipelines/obj_detection/yolov8_boxdecode_model_benchmark_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT yolov8_boxdecode_model_benchmark_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST yolov8_boxdecode_model_benchmark_test
    APPEND PROPERTY LABELS "e2e;obj_detection;boxdecode;benchmark;metrics")
  set_property(TEST yolov8_boxdecode_model_benchmark_test
    APPEND PROPERTY RESOURCE_LOCK "perf-device;accelerator-device")
endif()

add_pipeline_test(
  sync_yolov8_test
  e2e_pipelines/obj_detection/sync_yolov8_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT sync_yolov8_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST sync_yolov8_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

# Real Core detections enter the public SimaRender fragment without repacking.
# The two-input Gst harness does not qualify monolithic Graph render topology.
add_pipeline_test(
  core_scheduler_yolov8_render_integration_test
  e2e_pipelines/obj_detection/core_scheduler_yolov8_render_integration_test.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  LOCK_ACCELERATOR
  ARGS ${CMAKE_SOURCE_DIR}
)
if (NOT core_scheduler_yolov8_render_integration_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST core_scheduler_yolov8_render_integration_test APPEND PROPERTY LABELS
    "e2e;obj_detection;renderer;integration")
  # Qualification observes every native stream, including plain Gst transport.
  # Preserve its production policy; select the existing synchronous attempt and
  # reject any incomplete/deferred teardown in the source-bound external audit.
  set_property(TEST core_scheduler_yolov8_render_integration_test APPEND PROPERTY ENVIRONMENT
    "SIMA_GST_TEARDOWN_DEFER_NO_FLUSH=0" "SIMA_GST_TEARDOWN_ASYNC=0")
endif()

add_pipeline_test(
  yolov8_dynamic_boxdecode_geometry_sync_test
  e2e_pipelines/obj_detection/yolov8_dynamic_boxdecode_geometry_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR} --mode sync
)

if (NOT yolov8_dynamic_boxdecode_geometry_sync_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST yolov8_dynamic_boxdecode_geometry_sync_test APPEND PROPERTY
    LABELS "e2e;obj_detection;boxdecode;dynamic;sync")
endif()

add_pipeline_test(
  yolov8_dynamic_boxdecode_geometry_async_test
  e2e_pipelines/obj_detection/yolov8_dynamic_boxdecode_geometry_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR} --mode async
)

if (NOT yolov8_dynamic_boxdecode_geometry_async_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST yolov8_dynamic_boxdecode_geometry_async_test APPEND PROPERTY
    LABELS "e2e;obj_detection;boxdecode;dynamic;async")
endif()

# Device-free SSD contract coverage. No SKIP_RETURN_CODE: it must fail, never skip.
add_pipeline_test(
  ssd_contract_integration_test
  e2e_pipelines/obj_detection/ssd300_contract_e2e_test.cpp
)

if (NOT ssd_contract_integration_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST ssd_contract_integration_test
    APPEND PROPERTY LABELS "integration;obj_detection;ssd;contract;strict")
endif()

add_pipeline_test(
  model_seeded_input_capacity_test
  e2e_testing/model_seeded_input_capacity_test.cpp
  ARGS ${CMAKE_SOURCE_DIR} mat
  LOCK_ACCELERATOR
)
if (NOT model_seeded_input_capacity_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_tests_properties(model_seeded_input_capacity_test PROPERTIES
    LABELS "strict;e2e;model;preproc;regression"
    TIMEOUT 180)
  foreach(mode tensor sample defaults unseeded oversize_width oversize_height)
    set(test_name model_seeded_input_capacity_${mode}_test)
    simaneat_add_test(NAME ${test_name}
      COMMAND model_seeded_input_capacity_test ${CMAKE_SOURCE_DIR} ${mode})
    simaneat_append_ctest_env(${test_name})
    set_tests_properties(${test_name} PROPERTIES
      LABELS "strict;e2e;model;preproc;regression"
      RESOURCE_LOCK "accelerator-device"
      TIMEOUT 180)
  endforeach()
endif()

add_pipeline_test(
  seedless_yolov8_preproc_input_max_smoke_test
  e2e_pipelines/obj_detection/seedless_yolov8_preproc_input_max_smoke_test.cpp
  e2e_pipelines/e2e_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT seedless_yolov8_preproc_input_max_smoke_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST seedless_yolov8_preproc_input_max_smoke_test APPEND PROPERTY
    LABELS "e2e;obj_detection;preproc;smoke")
  set_tests_properties(seedless_yolov8_preproc_input_max_smoke_test PROPERTIES
    TIMEOUT 120)
endif()

add_pipeline_test_long(
  preproc_roi_batch_functional_test
  e2e_pipelines/obj_detection/preproc_roi_batch_functional_test.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT preproc_roi_batch_functional_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST preproc_roi_batch_functional_test APPEND PROPERTY
    LABELS "e2e;obj_detection;preproc;roi;long")
  set_property(TEST preproc_roi_batch_functional_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

add_pipeline_test(
  preproc_roi_user_smoke_test
  e2e_pipelines/obj_detection/preproc_roi_batch_functional_test.cpp
  ARGS ${CMAKE_SOURCE_DIR}
  LOCK_ACCELERATOR
)

if (NOT preproc_roi_user_smoke_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  target_compile_definitions(preproc_roi_user_smoke_test
    PRIVATE SIMA_ROI_USER_SMOKE_DEFAULT=1)
  set_property(TEST preproc_roi_user_smoke_test APPEND PROPERTY
    LABELS "e2e;obj_detection;preproc;roi;smoke")
endif()

add_pipeline_test(
  preproc_roi_boxdecode_moving_test
  e2e_pipelines/obj_detection/preproc_roi_boxdecode_moving_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
  LOCK_ACCELERATOR
)

if (NOT preproc_roi_boxdecode_moving_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST preproc_roi_boxdecode_moving_test APPEND PROPERTY
    LABELS "e2e;obj_detection;preproc;roi;boxdecode")
  set_tests_properties(preproc_roi_boxdecode_moving_test PROPERTIES TIMEOUT 120)
endif()

add_pipeline_test(
  yolov8_variant_route_matrix_test
  e2e_pipelines/obj_detection/yolov8_variant_route_matrix_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
)

if (NOT yolov8_variant_route_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST yolov8_variant_route_matrix_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

add_pipeline_test(
  boxdecode_yolo_layout_matrix_e2e_test
  unit_testing/unit_boxdecode_yolo_layout_matrix_test.cpp
)

if (NOT boxdecode_yolo_layout_matrix_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST boxdecode_yolo_layout_matrix_e2e_test
    APPEND PROPERTY LABELS "e2e;obj_detection;boxdecode")
endif()

add_pipeline_test(
  preproc_yolov8_matrix_test
  e2e_pipelines/obj_detection/preproc_yolov8_matrix_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT preproc_yolov8_matrix_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST preproc_yolov8_matrix_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

add_pipeline_test(
  graphpipes_yolo_metadata_sender_16stream_test
  e2e_pipelines/obj_detection/graphpipes_yolo_metadata_sender_16stream_test.cpp
  e2e_pipelines/e2e_utils.cpp
  e2e_pipelines/obj_detection/obj_detection_utils.cpp
  ARGS ${CMAKE_SOURCE_DIR}
)

if (NOT graphpipes_yolo_metadata_sender_16stream_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST graphpipes_yolo_metadata_sender_16stream_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

# ------------------------------------------------------------------------------
# E2E pipelines – image classification
# ------------------------------------------------------------------------------
add_pipeline_test(
  model_resnet50_multi_test
  e2e_pipelines/img_classification/model_resnet50_multi_test.cpp
)

if (NOT model_resnet50_multi_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST model_resnet50_multi_test APPEND PROPERTY LABELS "e2e;img_classification")
endif()

add_pipeline_test(
  model_unique_names_test
  e2e_pipelines/img_classification/model_unique_names_test.cpp
)

if (NOT model_unique_names_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST model_unique_names_test APPEND PROPERTY LABELS "e2e;img_classification")
endif()

add_pipeline_test(
  model_execution_plan_test
  e2e_pipelines/obj_detection/model_execution_plan_test.cpp
)

if (NOT model_execution_plan_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST model_execution_plan_test APPEND PROPERTY LABELS "e2e;obj_detection")
endif()

if (NOT resnet50_modelpack_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_executable(
    resnet50_modelpack_test
    e2e_pipelines/img_classification/resnet50_modelpack_test.cpp
  )
  add_dependencies(resnet50_modelpack_test prepare_test_fixtures)
  target_link_libraries(resnet50_modelpack_test PRIVATE
    sima_neat sima_neat_internal_headers SimaScheduler::frontend)
  target_include_directories(resnet50_modelpack_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
  )
  list(APPEND PIPELINESESSION_TEST_TARGETS resnet50_modelpack_test)

  simaneat_add_test(
    NAME resnet50_modelpack_direct
    COMMAND resnet50_modelpack_test --goldfish --only-direct --memory-policy
  )
  # The heap behind an output is read from its GstSample, which a Dataflow Run does not give.
  simaneat_add_test(
    NAME resnet50_modelpack_direct_gstreamer
    COMMAND resnet50_modelpack_test --goldfish --only-direct --memory-policy
  )
  simaneat_add_test(
    NAME resnet50_modelpack_jpeg
    COMMAND resnet50_modelpack_test --goldfish --only-jpeg
  )
  simaneat_add_test(
    NAME resnet50_modelpack_rtsp
    COMMAND resnet50_modelpack_test --goldfish --only-rtsp
  )

  foreach(test resnet50_modelpack_direct resnet50_modelpack_direct_gstreamer
      resnet50_modelpack_jpeg resnet50_modelpack_rtsp)
    set_property(TEST ${test} APPEND PROPERTY LABELS "e2e;img_classification")
    set_property(TEST ${test} APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  endforeach()
  append_pipeline_test_env(resnet50_modelpack_direct)
  append_pipeline_test_env(resnet50_modelpack_direct_gstreamer)
  set_property(TEST resnet50_modelpack_direct_gstreamer APPEND PROPERTY LABELS "gstreamer")
  set_property(TEST resnet50_modelpack_direct_gstreamer
    APPEND PROPERTY ENVIRONMENT "SIMA_TEST_BACKEND=gstreamer" "SIMA_RTSP_PORT_BASE=8557"
  )
  append_pipeline_test_env(resnet50_modelpack_jpeg)
  # Its frames come from nodes::groups::ImageInputGroup, a source of GStreamer's that reads a file,
  # which the Dataflow backend refuses (unit_dataflow_endpoints_test). resnet50_modelpack_direct pushes
  # the same image into the same model on Dataflow.
  set_property(TEST resnet50_modelpack_jpeg APPEND PROPERTY LABELS "gstreamer")
  append_pipeline_test_env(resnet50_modelpack_rtsp)
  # It is served by Graph::run_rtsp, an RTSP server of GStreamer's, which the Dataflow backend
  # refuses (unit_backend_setting_test).
  set_property(TEST resnet50_modelpack_rtsp APPEND PROPERTY LABELS "gstreamer")
  set_property(TEST resnet50_modelpack_direct
    APPEND PROPERTY ENVIRONMENT "SIMA_RTSP_PORT_BASE=8557"
  )
  set_property(TEST resnet50_modelpack_jpeg
    APPEND PROPERTY ENVIRONMENT "SIMA_TEST_BACKEND=gstreamer" "SIMA_RTSP_PORT_BASE=8557"
  )
  set_property(TEST resnet50_modelpack_rtsp APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST resnet50_modelpack_rtsp
    APPEND PROPERTY ENVIRONMENT "SIMA_TEST_BACKEND=gstreamer" "SIMA_RTSP_PORT_BASE=8567"
  )
endif()

add_pipeline_test_long(
  resnet50_neatargmax_test
  e2e_pipelines/img_classification/resnet50_neatargmax_test.cpp
)

if (NOT resnet50_neatargmax_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST resnet50_neatargmax_test APPEND PROPERTY LABELS "e2e;img_classification;long")
  set_tests_properties(resnet50_neatargmax_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_pipeline_test(
  rtsp_pull_frame_test
  e2e_pipelines/img_classification/rtsp_pull_frame_test.cpp
  ARGS --local --image ${CMAKE_SOURCE_DIR}/test.jpg
)

if (NOT rtsp_pull_frame_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST rtsp_pull_frame_test APPEND PROPERTY LABELS "e2e;img_classification")
  set_property(TEST rtsp_pull_frame_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
endif()

add_pipeline_test(rtsp_reconnect_test e2e_testing/rtsp_reconnect_test.cpp)
if (TARGET rtsp_reconnect_test)
  set_tests_properties(rtsp_reconnect_test PROPERTIES TIMEOUT 90 RESOURCE_LOCK rtsp)
  set_property(TEST rtsp_reconnect_test APPEND PROPERTY LABELS "e2e;rtsp;regression;lifecycle")
endif()

add_pipeline_test(
  rtsp_encoded_boundary_caps_test
  e2e_testing/rtsp_encoded_boundary_caps_test.cpp
)

if (NOT rtsp_encoded_boundary_caps_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST rtsp_encoded_boundary_caps_test APPEND PROPERTY LABELS "e2e;rtsp")
  set_property(TEST rtsp_encoded_boundary_caps_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_tests_properties(rtsp_encoded_boundary_caps_test PROPERTIES SKIP_RETURN_CODE 77)
  simaneat_add_test(NAME rtsp_loopback_offer_test COMMAND rtsp_encoded_boundary_caps_test --loopback)
  set_tests_properties(rtsp_loopback_offer_test PROPERTIES LABELS "e2e;rtsp" RESOURCE_LOCK "rtsp")
endif()

add_pipeline_test(
  rtsp_keyframe_frame_loss_test
  e2e_testing/rtsp_keyframe_frame_loss_test.cpp
  ARGS --image ${CMAKE_SOURCE_DIR}/test.jpg
)

if (NOT rtsp_keyframe_frame_loss_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST rtsp_keyframe_frame_loss_test APPEND PROPERTY LABELS "e2e;rtsp")
  set_property(TEST rtsp_keyframe_frame_loss_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
endif()

add_pipeline_test_long(
  codec_runtime_stream_test
  e2e_testing/codec_runtime_stream_test.cpp
)

if (NOT codec_runtime_stream_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST codec_runtime_stream_test APPEND PROPERTY LABELS "e2e;codec;rtsp;http_mjpeg")
  set_property(TEST codec_runtime_stream_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST codec_runtime_stream_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")

  simaneat_add_test(
    NAME codec_runtime_stream_contract_test
    COMMAND codec_runtime_stream_test --frames 5 --repeat 2 --determinism
  )
  append_pipeline_test_env(codec_runtime_stream_contract_test)
  set_property(TEST codec_runtime_stream_contract_test APPEND PROPERTY LABELS "strict;long;e2e;codec;rtsp;http_mjpeg;determinism;lifecycle")
  set_property(TEST codec_runtime_stream_contract_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST codec_runtime_stream_contract_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  set_property(TEST codec_runtime_stream_contract_test APPEND PROPERTY ENVIRONMENT "SIMA_TEST_IS_LONG=1")
  set_tests_properties(codec_runtime_stream_contract_test PROPERTIES SKIP_RETURN_CODE 77)

  # Keep legacy aggregate invocations available, but do not count their partial
  # stream execution as full CI coverage. Canonical CI selects exact cases below.
  set_property(TEST codec_runtime_stream_test codec_runtime_stream_contract_test
    APPEND PROPERTY LABELS "codec_aggregate")
  foreach(_stream_case
      rtsp-h264-decoded rtsp-h265-encoded-boundary rtsp-h265-decoded
      rtsp-mjpeg-encoded-boundary rtsp-mjpeg-decoded rtsp-mjpeg-decoded-videorate
      http-mjpeg-decoded http-mjpeg-decoded-videorate)
    if (_stream_case MATCHES "^rtsp-")
      set(_stream_capability rtsp)
    else()
      set(_stream_capability http_mjpeg)
    endif()
    set(_stream_sync_args)
    if (_stream_case STREQUAL "rtsp-h264-decoded" OR _stream_case STREQUAL "http-mjpeg-decoded")
      list(APPEND _stream_sync_args --sync)
    endif()
    foreach(_stream_variant smoke contract)
      set(_stream_args)
      if (_stream_variant STREQUAL "contract")
        list(APPEND _stream_args --frames 5 --repeat 2 --determinism)
      endif()
      set(_stream_test "codec_stream_${_stream_case}_${_stream_variant}")
      simaneat_add_test(NAME "${_stream_test}"
        COMMAND codec_runtime_stream_test --case "${_stream_case}"
          ${_stream_args} ${_stream_sync_args})
      append_pipeline_test_env("${_stream_test}")
      set_tests_properties("${_stream_test}" PROPERTIES
        LABELS "strict;long;e2e;codec;codec_stream;${_stream_capability}"
        RESOURCE_LOCK "rtsp;accelerator-device"
        SKIP_RETURN_CODE 77)
      set_property(TEST "${_stream_test}" APPEND PROPERTY ENVIRONMENT "SIMA_TEST_IS_LONG=1")
    endforeach()
  endforeach()

  simaneat_add_test(
    NAME codec_runtime_bad_url_diagnostics
    COMMAND codec_runtime_stream_test --case bad-url-diagnostics --timeout-ms 2000
  )
  append_pipeline_test_env(codec_runtime_bad_url_diagnostics)
  set_property(TEST codec_runtime_bad_url_diagnostics APPEND PROPERTY LABELS "strict;e2e;codec;failure")
  set_property(TEST codec_runtime_bad_url_diagnostics APPEND PROPERTY RESOURCE_LOCK "rtsp")
endif()

add_pipeline_test_long(
  decoder_multirun_admission_boundary_test
  e2e_testing/decoder_multirun_admission_boundary_test.cpp
)

if (NOT decoder_multirun_admission_boundary_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST decoder_multirun_admission_boundary_test
    APPEND PROPERTY LABELS "e2e;codec;rtsp;regression;lifecycle")
  set_property(TEST decoder_multirun_admission_boundary_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST decoder_multirun_admission_boundary_test
    APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  set_tests_properties(decoder_multirun_admission_boundary_test PROPERTIES TIMEOUT 120)
endif()

add_pipeline_test(
  codec_decode_accuracy_test
  e2e_testing/codec_decode_accuracy_test.cpp
)

if (NOT codec_decode_accuracy_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_dependencies(codec_decode_accuracy_test prepare_perf_codec_fixtures)
  set_property(TEST codec_decode_accuracy_test APPEND PROPERTY LABELS "e2e;codec;accuracy")
  set_property(TEST codec_decode_accuracy_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

add_pipeline_test(
  h265_decode_determinism_test
  e2e_testing/h265_decode_determinism_test.cpp
)

if (NOT h265_decode_determinism_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_dependencies(h265_decode_determinism_test prepare_perf_codec_fixtures)
  set_property(TEST h265_decode_determinism_test APPEND PROPERTY LABELS "e2e;codec;h265;determinism")
  set_property(TEST h265_decode_determinism_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

add_pipeline_test(
  h265_decode_resnet50_e2e_test
  e2e_pipelines/img_classification/h265_decode_resnet50_e2e_test.cpp
)

if (NOT h265_decode_resnet50_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_dependencies(h265_decode_resnet50_e2e_test prepare_perf_codec_fixtures)
  set_property(TEST h265_decode_resnet50_e2e_test
    APPEND PROPERTY LABELS "e2e;codec;h265;img_classification;zero_copy;sync;async")
  set_property(TEST h265_decode_resnet50_e2e_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

add_pipeline_test_long(
  h265_rtsp_resnet50_e2e_test
  e2e_pipelines/img_classification/h265_rtsp_resnet50_e2e_test.cpp
)

if (NOT h265_rtsp_resnet50_e2e_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  append_pipeline_test_env(h265_rtsp_resnet50_e2e_test)
  set_property(TEST h265_rtsp_resnet50_e2e_test
    APPEND PROPERTY LABELS "e2e;codec;h265;rtsp;img_classification")
  set_property(TEST h265_rtsp_resnet50_e2e_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST h265_rtsp_resnet50_e2e_test APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
  set_property(TEST h265_rtsp_resnet50_e2e_test APPEND PROPERTY ENVIRONMENT "SIMA_TEST_IS_LONG=1")
  set_tests_properties(h265_rtsp_resnet50_e2e_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_pipeline_test(
  hybrid_graph_rtsp_resnet50_tput_test
  e2e_pipelines/img_classification/hybrid_graph_rtsp_resnet50_tput_test.cpp
)

if (NOT hybrid_graph_rtsp_resnet50_tput_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  set_property(TEST hybrid_graph_rtsp_resnet50_tput_test
    APPEND PROPERTY LABELS "e2e;img_classification;perf;tput")
  set_property(TEST hybrid_graph_rtsp_resnet50_tput_test APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST hybrid_graph_rtsp_resnet50_tput_test APPEND PROPERTY RESOURCE_LOCK "perf-device")
endif()

if (NOT macro_mixed_multistream_multimodel_tput_test IN_LIST PIPELINESESSION_TEST_BLACKLIST)
  add_executable(
    macro_mixed_multistream_multimodel_tput_test
    e2e_pipelines/macro/macro_mixed_multistream_multimodel_tput_test.cpp
    e2e_pipelines/e2e_utils.cpp
  )
  add_dependencies(macro_mixed_multistream_multimodel_tput_test prepare_test_fixtures)
  target_link_libraries(macro_mixed_multistream_multimodel_tput_test PRIVATE sima_neat sima_neat_internal_headers)
  target_include_directories(macro_mixed_multistream_multimodel_tput_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
      ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
  )
  list(APPEND PIPELINESESSION_TEST_TARGETS macro_mixed_multistream_multimodel_tput_test)

  simaneat_add_test(
    NAME macro_mixed_multistream_multimodel_tput_smoke
    COMMAND macro_mixed_multistream_multimodel_tput_test
      --streams 4
      --rtsp-servers 2
      --fps 15
      --iters 20
      --resnet-lanes 1
      --yolo-lanes 1
      --branch-mode fanout-both
      --metadata-udp 1
      --max-runtime-ms 120000
      --stall-timeout-ms 30000
      --json-out macro_mixed_multistream_multimodel_tput_smoke.json
  )
  simaneat_append_ctest_env(macro_mixed_multistream_multimodel_tput_smoke)
  set_tests_properties(macro_mixed_multistream_multimodel_tput_smoke PROPERTIES
    DISABLED TRUE
    SKIP_RETURN_CODE 77
  )
  set_property(TEST macro_mixed_multistream_multimodel_tput_smoke
    APPEND PROPERTY LABELS "e2e;macro;perf;tput;stress;disabled")
  set_property(TEST macro_mixed_multistream_multimodel_tput_smoke APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST macro_mixed_multistream_multimodel_tput_smoke APPEND PROPERTY RESOURCE_LOCK "perf-device")
  set_property(TEST macro_mixed_multistream_multimodel_tput_smoke APPEND PROPERTY RESOURCE_LOCK "accelerator-device")

  simaneat_add_test(
    NAME macro_mixed_multistream_multimodel_preproc_pressure_repro
    COMMAND macro_mixed_multistream_multimodel_tput_test
      --streams 16
      --rtsp-servers 16
      --fps 18
      --stream-width 1280
      --stream-height 720
      --iters 50
      --resnet-lanes 0
      --yolo-lanes 2
      --branch-mode yolo-only
      --decoder-buffers 8
      --metadata-udp 0
      --latency-profile 1
      --yolo-discard-boxes 1
      --min-measured-ms 15000
      --serial-pipeline-build 1
      --yolo-decode-type yolo26
      --processcvu-profile-repro 1
      --processcvu-profile-every 50
      --processcvu-timeline 0
      --max-runtime-ms 900000
      --stall-timeout-ms 90000
      --json-out macro_mixed_multistream_multimodel_preproc_pressure_repro.json
  )
  simaneat_append_ctest_env(macro_mixed_multistream_multimodel_preproc_pressure_repro)
  set_tests_properties(macro_mixed_multistream_multimodel_preproc_pressure_repro PROPERTIES
    DISABLED TRUE
    SKIP_RETURN_CODE 77
  )
  set_property(TEST macro_mixed_multistream_multimodel_preproc_pressure_repro
    APPEND PROPERTY LABELS "e2e;macro;perf;tput;stress;processcvu;preproc;disabled")
  set_property(TEST macro_mixed_multistream_multimodel_preproc_pressure_repro APPEND PROPERTY RESOURCE_LOCK "rtsp")
  set_property(TEST macro_mixed_multistream_multimodel_preproc_pressure_repro APPEND PROPERTY RESOURCE_LOCK "perf-device")
  set_property(TEST macro_mixed_multistream_multimodel_preproc_pressure_repro APPEND PROPERTY RESOURCE_LOCK "accelerator-device")
endif()

# Give CTest's parallel scheduler better information. High-cost tests are
# started first, which lets short tests run underneath long model/matrix tests
# instead of waiting behind them in declaration order. This preserves coverage
# while reducing wall time in CI.
function(set_pipeline_test_cost name cost)
  if (TEST ${name})
    set_tests_properties(${name} PROPERTIES COST ${cost})
  endif()
endfunction()

function(append_pipeline_test_resource_lock name lock)
  if (TEST ${name})
    set_property(TEST ${name} APPEND PROPERTY RESOURCE_LOCK "${lock}")
  endif()
endfunction()

# The DevKit has finite EV/MLA runtime channels. Running two model/CVU-heavy
# E2E tests concurrently is faster when it works, but it also reproduces
# preflight pull timeouts and missing-output failures under load. Keep CTest
# parallelism for the many non-accelerator E2E tests while allowing only one
# accelerator-heavy test to own the device runtime at a time.
foreach(test
    ev74_four_process_rpmsg_concurrency_test
    hybrid_graph_stage_model_test
    preproc_standalone_test
    preproc_build_input_repro_test
    resnet18_async_consumer_visibility_test
    depth_anything_v2_small_test
    clip_zero_shot_test
    detr_resnet50_multi_output_test
    rf_detr_small_pipeline_test
    model_inputs_stamp_test
    model_inputs_stamp_test_dataflow
    dataflow_camera_model_match_test
    supertonic3_batch2_test
    edgetam_tracking_test
    preproc_dynamic_renegotiate_test
    graph_migration_legacy_hybrid_graph_stage_model_test
    graph_migration_legacy_yolov8_variant_route_matrix_test
    graph_migration_legacy_preproc_yolov8_matrix_test
    graph_migration_phase3_lazy_dynamic_spec_test
    graph_migration_phase3_yolov8_bgr_bf16_preproc_test
    graph_migration_phase3_connected_yolo_route_test
    graph_migration_unified_yolov8_variant_route_matrix_test
    graph_migration_unified_yolov8_graph_model_composition_test
    graph_migration_unified_preproc_yolov8_matrix_test
    async_yolov8_tput_test
    sync_yolov8_test
    yolov8_variant_route_matrix_test
    preproc_yolov8_matrix_test
    graphpipes_yolo_metadata_sender_16stream_test
    model_resnet50_multi_test
    model_unique_names_test
    model_execution_plan_test
    resnet50_modelpack_direct
    resnet50_modelpack_direct_gstreamer
    resnet50_modelpack_jpeg
    resnet50_modelpack_rtsp
    h265_rtsp_resnet50_e2e_test
    resnet50_neatargmax_test
    rtsp_pull_frame_test
    hybrid_graph_rtsp_resnet50_tput_test)
  append_pipeline_test_resource_lock(${test} accelerator-device)
endforeach()

foreach(test
    graph_migration_legacy_yolov8_variant_route_matrix_test
    graph_migration_unified_yolov8_variant_route_matrix_test
    yolov8_variant_route_matrix_test)
  set_pipeline_test_cost(${test} 180)
endforeach()

foreach(test
    graph_migration_legacy_preproc_yolov8_matrix_test
    graph_migration_unified_preproc_yolov8_matrix_test
    preproc_yolov8_matrix_test
    model_browser_contract_dinov3_vit_s_16
    model_browser_contract_inception_v3
    model_browser_contract_segformer_b0_ade_512
    model_browser_contract_yolo26n_seg
    model_browser_contract_yolox_s
    unit_yolov8_contract_subset_test)
  set_pipeline_test_cost(${test} 90)
endforeach()

foreach(test
    unit_model_input_spec_contract_test
    unit_model_output_spec_contract_test
    unit_model_route_planner_test
    unit_model_route_retarget_helper_test
    unit_route_capability_mpk_static_contract_test
    unit_boxdecode_render_manifest_from_model_test
    unit_neatdecoder_keepalive_test
    unit_neatencoder_keepalive_test
    unit_modelpack_mla_handoff_segment_test
    seedless_yolov8_preproc_input_max_smoke_test
    graph_migration_phase3_lazy_dynamic_spec_test
    graph_migration_phase3_yolov8_bgr_bf16_preproc_test
    graph_migration_phase3_connected_yolo_route_test
    async_yolov8_tput_test
    hybrid_graph_rtsp_resnet50_tput_test)
  set_pipeline_test_cost(${test} 45)
endforeach()

add_executable(
  tess_a65_vs_ev74_bench
  e2e_testing/tess_a65_vs_ev74_bench.cpp
)
add_dependencies(tess_a65_vs_ev74_bench prepare_test_fixtures)
target_link_libraries(
  tess_a65_vs_ev74_bench
  PRIVATE sima_neat sima_neat_internal_headers
)
target_include_directories(
  tess_a65_vs_ev74_bench
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e_pipelines/obj_detection
)

if (PIPELINESESSION_TEST_TARGETS)
  set_target_properties(${PIPELINESESSION_TEST_TARGETS}
    PROPERTIES
      INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_RPATH}")
endif()

install(
  TARGETS ${PIPELINESESSION_TEST_TARGETS}
  RUNTIME DESTINATION lib/sima-neat/tests
  COMPONENT extras
)

# Source-tree image fixture used by several pipeline tests (test.jpg). Ship it
# via the extras package so installed-from-deb test runs find it after the
# build-time CMAKE_SOURCE_DIR/test.jpg path is rebased by CI to
# ${prefix}/share/sima-neat/test-assets/test.jpg.
install(
  FILES "${CMAKE_SOURCE_DIR}/test.jpg"
  DESTINATION share/sima-neat/test-assets
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/tests/images/people.jpg"
  DESTINATION share/sima-neat/test-assets/tests/images
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/pcie_host/tutorials/assets/labrador.jpg"
        "${CMAKE_SOURCE_DIR}/pcie_host/tutorials/assets/street-scene.png"
  DESTINATION share/sima-neat/test-assets/pcie_host/tutorials/assets
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/tests/assets/genai/audio.wav"
  DESTINATION share/sima-neat/test-assets/tests/assets/genai
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/tests/assets/genai/audio_de.wav"
  DESTINATION share/sima-neat/test-assets/tests/assets/genai
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/tests/assets/genai/audio_16k_mono_f32le.raw"
  DESTINATION share/sima-neat/test-assets/tests/assets/genai
  COMPONENT extras
)
install(
  FILES "${CMAKE_SOURCE_DIR}/tests/assets/preproc_dynamic/ilena_488.jpg"
        "${CMAKE_SOURCE_DIR}/tests/assets/preproc_dynamic/fronalpstock_1330.jpg"
        "${CMAKE_SOURCE_DIR}/tests/assets/preproc_dynamic/lichtenstein_512.png"
  DESTINATION share/sima-neat/test-assets/tests/assets/preproc_dynamic
  COMPONENT extras
)
install(
  DIRECTORY "${CMAKE_SOURCE_DIR}/tests/assets/video/"
  DESTINATION share/sima-neat/test-assets/tests/assets/video
  COMPONENT extras
  FILES_MATCHING PATTERN "*.mp4" PATTERN "*.h264" PATTERN "*.h265" PATTERN "*.mjpeg"
)
install(
  DIRECTORY "${CMAKE_SOURCE_DIR}/tests/assets/ssd-contract/"
  DESTINATION share/sima-neat/test-assets/tests/assets/ssd-contract
  COMPONENT extras
)

# Model-archive, decoder, and codec perf fixtures used by installed tests.
# Keep install/package jobs self-contained too. Some CI/CD paths package or
# install the test extras without explicitly building an individual test
# executable first; in that case the build-time fixture targets may not have
# been requested yet. Prepare the fixture trees immediately before installation:
# codec baselines are verified/acquired, never regenerated by package creation.
# Installed runners then see the same assets as build-tree CTest.
install(
  CODE "
execute_process(
  COMMAND \"${Python3_EXECUTABLE}\"
          \"${CMAKE_CURRENT_SOURCE_DIR}/tools/make_model_archive_fixtures.py\"
          --root \"${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_ROOT}\"
          --manifest \"${SIMA_TEST_MODEL_ARCHIVE_FIXTURE_MANIFEST}\"
  WORKING_DIRECTORY \"${CMAKE_SOURCE_DIR}\"
  RESULT_VARIABLE _sima_model_archive_fixture_rv
)
if (NOT _sima_model_archive_fixture_rv EQUAL 0)
  message(FATAL_ERROR \"failed to prepare model-archive test fixtures\")
endif()
execute_process(
  COMMAND \"${Python3_EXECUTABLE}\"
          \"${CMAKE_CURRENT_SOURCE_DIR}/tools/make_decoder_dynamic_fixture.py\"
          --output \"${SIMA_TEST_DECODER_FIXTURE}\"
  WORKING_DIRECTORY \"${CMAKE_SOURCE_DIR}\"
  RESULT_VARIABLE _sima_decoder_fixture_rv
)
if (NOT _sima_decoder_fixture_rv EQUAL 0)
  message(FATAL_ERROR \"failed to prepare decoder test fixture\")
endif()
execute_process(
  COMMAND \"${Python3_EXECUTABLE}\"
          \"${CMAKE_CURRENT_SOURCE_DIR}/perf/tools/prepare_codec_perf_fixtures.py\"
          --output-dir \"${SIMA_TEST_CODEC_PERF_FIXTURE_ROOT}\"
  WORKING_DIRECTORY \"${CMAKE_SOURCE_DIR}\"
  RESULT_VARIABLE _sima_codec_perf_fixture_rv
)
if (NOT _sima_codec_perf_fixture_rv EQUAL 0)
  message(FATAL_ERROR \"failed to prepare codec perf test fixtures\")
endif()
"
  COMPONENT extras
)
install(
  DIRECTORY "${CMAKE_BINARY_DIR}/test-assets/model-archive/"
  DESTINATION lib/sima-neat/test-assets/model-archive
  COMPONENT extras
)
install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/model-archive/strict-seeds/"
  DESTINATION lib/sima-neat/test-assets/model-archive/strict-seeds
  COMPONENT extras
)
install(
  DIRECTORY "${CMAKE_SOURCE_DIR}/tests/assets/decoder/"
  DESTINATION lib/sima-neat/test-assets/decoder
  COMPONENT extras
)
install(
  DIRECTORY "${CMAKE_BINARY_DIR}/test-assets/codec-perf/"
  DESTINATION lib/sima-neat/test-assets/codec-perf
  COMPONENT extras
)
install(FILES "${CMAKE_SOURCE_DIR}/tools/hardware_test_supervisor.py"
  DESTINATION lib/sima-neat/tests/tools COMPONENT extras)

install(
  FILES "${CMAKE_SOURCE_DIR}/tools/visualize_graph_run.py"
  DESTINATION lib/sima-neat/tools
  COMPONENT extras
)
install(
  FILES "${CMAKE_BINARY_DIR}/test-fixtures/runtime_manifest_installed.json"
  DESTINATION lib/sima-neat/test-fixtures
  COMPONENT extras
  RENAME runtime_manifest.json
)

install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare_genai_models.sh"
  DESTINATION share/sima-neat/tests/tools
  PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE
    GROUP_READ GROUP_EXECUTE
    WORLD_READ WORLD_EXECUTE
  COMPONENT extras
)

# Keep decoder/media E2E tests bounded. These paths can hang in GStreamer
# teardown when the codec stack is unhealthy.
set(SIMANEAT_DECODER_MEDIA_E2E_TESTS
  decoder_download_test
  decoder_dynamic_caps_test
  decoder_quality_compare_test
  decoder_visible_caps_test
  file_read_test
  codec_decode_accuracy_test
  h265_decode_determinism_test
  h265_decode_resnet50_e2e_test
  h265_rtsp_resnet50_e2e_test
  codec_runtime_stream_test
  multipart_header_capture_decode_e2e_test
  resnet50_modelpack_jpeg
  resnet50_modelpack_rtsp
  rtsp_encoded_boundary_caps_test
  rtsp_keyframe_frame_loss_test
  rtsp_pull_frame_test
)
foreach(_simaneat_decoder_media_test IN LISTS SIMANEAT_DECODER_MEDIA_E2E_TESTS)
  if (TEST ${_simaneat_decoder_media_test})
    set_tests_properties(${_simaneat_decoder_media_test} PROPERTIES TIMEOUT 90)
  endif()
endforeach()

install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
  DESTINATION share/sima-neat/tests
  COMPONENT extras
  FILES_MATCHING
    PATTERN "*.cpp"
    PATTERN "*.h"
)

install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tutorials/
  DESTINATION share/sima-neat/tests/tutorials
  COMPONENT extras
  FILES_MATCHING
    PATTERN "*.py"
)

# The installed performance runner resolves its baseline profile relative to
# the prebuilt test directory. Keep that profile with the test executables so
# the extras archive can run the same strict matrix as the build tree.
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/perf/baselines/
  DESTINATION lib/sima-neat/tests/perf/baselines
  COMPONENT extras
  FILES_MATCHING
    PATTERN "*.json"
)

# Install the generated CTest manifests and any nested installed-test metadata
# from the build tree. CI installs the extras tarball, then discovers tests by
# finding lib/sima-neat/tests/CTestTestfile.cmake under the extracted prefix.
install(
  DIRECTORY ${CMAKE_BINARY_DIR}/tests/
  DESTINATION lib/sima-neat/tests
  COMPONENT extras
  USE_SOURCE_PERMISSIONS
  FILES_MATCHING
    PATTERN "*"
    PATTERN "pycache" EXCLUDE
    PATTERN "__pycache__" EXCLUDE
    PATTERN "CMakeFiles" EXCLUDE
    PATTERN "fuzz" EXCLUDE
    PATTERN "*.cmake" EXCLUDE
    PATTERN "Makefile" EXCLUDE
    PATTERN "*.make" EXCLUDE
    PATTERN "*.o" EXCLUDE
    PATTERN "*.o.d" EXCLUDE
    PATTERN "*.ts" EXCLUDE
)

install(
  FILES ${CMAKE_BINARY_DIR}/tests/CTestTestfile.cmake
  DESTINATION lib/sima-neat/tests
  COMPONENT extras
)

foreach(_target codec_runtime_stream_test decoder_multirun_admission_boundary_test h265_rtsp_resnet50_e2e_test)
  if (TARGET ${_target})
    target_link_libraries(${_target} PRIVATE opencv_videoio)
  endif()
endforeach()

foreach(_target yolov8_variant_route_matrix_test graph_migration_legacy_yolov8_variant_route_matrix_test
    graph_migration_unified_yolov8_variant_route_matrix_test)
  if (TARGET ${_target})
    target_link_libraries(${_target} PRIVATE opencv_dnn)
  endif()
endforeach()

# Native recipe assertions use the same public executable vocabulary as Core.
target_link_libraries(unit_sima_plugins_test PRIVATE SimaScheduler::frontend)

# ------------------------------------------------------------------------------ the general
# tests a second time, on the GStreamer backend
# ------------------------------------------------------------------------------ With the runtime
# in the build the default backend is Dataflow, so each test below, unchanged, runs on Dataflow.
# It is built a second time as <name>_gstreamer, from its own sources unchanged plus
# support/select_gstreamer_backend.cpp, whose static initializer selects the GStreamer backend
# (set_backend) before main() as an application's first call would; it is registered with the
# original's properties and the label `gstreamer`. Every Run of the first process is on Dataflow:
# a graph the Dataflow backend does not carry (fan-in and Combine, custom(), realtime links,
# sources) fails at its build with the not-carried error, and a deprecated Run form fails at its
# call, so a block of such a test that builds one or calls one fails there; the list of those
# failures is what the Dataflow backend has left to carry. The second process shows that the
# GStreamer backend still passes the same test.
# rtsp_reconnect_test (#1460: RTSP source loss, reconnect, SourceEvents) opens with an MJPEG camera
# (RtspEncodedInput, codec MJPEG), whose encoded units Dataflow carries to an Output; one backend
# guard in the test skips, on Dataflow only, the two phases built on nodes::Custom
# (queued-recording, downstream-error) and the diag_snapshot() assertions of linear-diagnostics
# (a Dataflow Run has no GStreamer diagnostics); its _gstreamer twin runs every phase on GStreamer.
# async_stream_test pushes queue_depth (50) frames before its first pull, with Output max_buffers =
# 8: on Dataflow the one link holds max(queue_depth, max_buffers) = 50 messages, the deeper of
# GStreamer's input queue and appsink (DataflowGraphCompiler.cpp, derive_config).
# Some tests are both: what a customer uses, and what GStreamer alone has (launch strings, custom
# fragments, elements, caps counters, buffer holders, RunCore's input worker, GstBuffer metadata).
# The second part stands in the test behind sima_test::on_dataflow() and runs in the _gstreamer
# twin, which runs the first part too.
if (SIMANEAT_DATAFLOW_LINKED)
  foreach(_h0_test
      graph_migration_phase1_graph_api_surface_test
      graph_migration_phaseA0_endpoint_semantics_test
      graph_migration_phase3_lifecycle_backpressure_test
      graph_migration_phase3_negative_diagnostics_test
      graph_migration_phase3_public_graph_branching_test
      graph_migration_phase4_named_endpoint_api_test
      graph_migration_phaseA1_connected_fragment_import_test
      graph_migration_connect_shared_names_test
      graph_migration_phaseA3_branch_helper_test
      graph_migration_phaseA3_combine_helper_test
      graph_migration_phaseA4_connected_introspection_test
      graph_migration_phaseA4_connected_save_load_test
      graph_migration_phaseC_model_endpoint_exposure_test
      graph_validate_report_regression_test
      gst_data_adapter_runtime_regression_test
      unit_pipeline_internal_build_test
      unit_public_output_appsink_contract_test
      unit_graph_api_surface_test
      pull_timeout_regression_test
      unit_error_code_taxonomy_test
      stress_graph_validate_rtsp_churn_test
      stress_run_async_pressure_test
      async_stream_test
      rtsp_reconnect_test
      unit_input_metadata_admission_test
      graph_migration_phase3_public_source_build_test
      kernel_runner_public_cast_test
      model_execution_plan_test
      preproc_dynamic_renegotiate_test
      preproc_standalone_test
      stage_chain_cache_admission_test
      unit_benchmark_measurement_contract_test
      unit_encoded_sample_test
      unit_graph_build_input_strategy_test
      unit_graph_last_pipeline_regression_test
      unit_inputstream_dynamic_policy_matrix_test
      unit_inputstream_idle_resume_test
      unit_run_api_matrix_test
      unit_run_lifecycle_teardown_test
      unit_run_overflow_policy_parity_test)
    if (NOT TEST ${_h0_test} OR NOT TARGET ${_h0_test})
      continue()
    endif()
    get_target_property(_h0_sources ${_h0_test} SOURCES)
    get_target_property(_h0_libraries ${_h0_test} LINK_LIBRARIES)
    get_target_property(_h0_includes ${_h0_test} INCLUDE_DIRECTORIES)
    get_target_property(_h0_definitions ${_h0_test} COMPILE_DEFINITIONS)
    add_executable(${_h0_test}_gstreamer ${_h0_sources}
      ${CMAKE_CURRENT_SOURCE_DIR}/support/select_gstreamer_backend.cpp)
    add_dependencies(${_h0_test}_gstreamer prepare_test_fixtures)
    if (_h0_libraries)
      target_link_libraries(${_h0_test}_gstreamer PRIVATE ${_h0_libraries})
    endif()
    if (_h0_includes)
      target_include_directories(${_h0_test}_gstreamer PRIVATE ${_h0_includes})
    endif()
    if (_h0_definitions)
      target_compile_definitions(${_h0_test}_gstreamer PRIVATE ${_h0_definitions})
    endif()
    set_target_properties(${_h0_test}_gstreamer PROPERTIES
      INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_RPATH}")
    install(TARGETS ${_h0_test}_gstreamer RUNTIME DESTINATION lib/sima-neat/tests COMPONENT extras)
    simaneat_add_test(NAME ${_h0_test}_gstreamer COMMAND ${_h0_test}_gstreamer)
    foreach(_h0_prop LABELS ENVIRONMENT TIMEOUT SKIP_RETURN_CODE RESOURCE_LOCK)
      get_test_property(${_h0_test} ${_h0_prop} _h0_value)
      if (_h0_value)
        set_property(TEST ${_h0_test}_gstreamer PROPERTY ${_h0_prop} "${_h0_value}")
      endif()
    endforeach()
    set_property(TEST ${_h0_test}_gstreamer APPEND PROPERTY LABELS "gstreamer")
  endforeach()
endif()
# Eight tests build or assert GStreamer's own objects, not a backend's behaviour (those below in the
# list say what they need of it): they interpose gst_*
# calls, make GstBuffer/GstSample storage themselves, read a launch fragment or the element registry,
# or require StorageKind::GstSample / a GstBuffer holder. Their one executable selects the GStreamer
# backend (support/select_gstreamer_backend.cpp); the test sources are unchanged. What a customer sees
# of the same paths is checked on Dataflow by unit_dataflow_backend_test (Owned pulls),
# unit_dataflow_gstreamer_free_test (device tensors, kernel contracts), unit_ingress_carrier_view_test
# and tensor_transfer_memory_lifecycle_{cma,dms,mixed}_test.
if (SIMANEAT_DATAFLOW_LINKED)
  foreach(_gstreamer_only_test
      unit_tensor_transfer_exception_test unit_gst_video_meta_test unit_sima_plugins_test
      unit_boxdecode_public_input_binding_test unit_bevfusion_kernel_nodes_test
      unit_graph_internal_zero_copy_fallback_test unit_tensor_from_cv_mat_exactness_test
      neat_tensor_device_placement_test
      # Asserts GStreamer's appsrc caps renegotiation itself: the renegotiation counter
      # (run_internal::input_stats().renegotiations, 0 on Dataflow, which has no caps) and the
      # stability_frames hold before it. What a customer sees of a size change (the frame accepted
      # or refused, its code, the output's size and bytes) is compared on both backends by
      # unit_run_backend_differential_test (seed-capacity rows).
      caps_negotiation_matrix_regression_test
      # Inspects GStreamer's pipelines and the GstVideoMeta of each result. The same Nodes run on
      # both backends in unit_dataflow_image_nodes_test.
      image_transform_ev_test
      # Encodes the frames that it pushes, and reads the encoded pictures from an Output. The Dataflow
      # backend encodes a camera's frames only (unit_dataflow_video_sender_test).
      video_sender_adaptive_ingress_e2e_test
      # Served by Graph::run_rtsp, an RTSP server of GStreamer's, which the Dataflow backend refuses
      # (unit_backend_setting_test).
      rtsp_keyframe_frame_loss_test rtsp_pull_frame_test unit_graph_rtsp_port_range_test
      # Its results go as a GstSample into a pipeline of its own that draws them. A Dataflow Run
      # gives no GstSample; unit_dataflow_boxdecode_route_test compares the boxes on both.
      core_scheduler_yolov8_render_integration_test
      # They push H.264, H.265 or JPEG pictures into an Input that decodes them, or read them from a
      # video file through a parser. The Dataflow backend decodes the stream of a camera only
      # (unit_dataflow_endpoints_test for FileInput, H264Parse, H265 fragments, JpegParse and
      # SimaDecode).
      unit_neatdecoder_keepalive_test decoder_dynamic_caps_test codec_decode_accuracy_test
      h265_decode_determinism_test
      # Encodes a frame that it pushes, and reads the encoded picture from an Output
      # (unit_dataflow_endpoints_test for H264EncodeSima).
      unit_neatencoder_keepalive_test
      # nodes::groups::ImageInputGroup: GStreamer reads a still image from a file, repeats it, and in
      # one of its tests encodes and decodes it again. The Dataflow backend reads no files
      # (unit_dataflow_endpoints_test for the group). Its executable runs three tests.
      unit_image_group_runtime_test
      # A sender's ownership of the buffers of GStreamer's pool, and a UdpOutput without a sender. The
      # Dataflow backend refuses both graphs (unit_dataflow_camera_plan_test for the Motion JPEG
      # sender, unit_dataflow_endpoints_test for JpegDecode and UdpOutput).
      unit_video_sender_passthrough_drain_test udp_output_loopback_integration_test)
    if (TARGET ${_gstreamer_only_test} AND TEST ${_gstreamer_only_test})
      target_sources(${_gstreamer_only_test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/support/select_gstreamer_backend.cpp)
      set_property(TEST ${_gstreamer_only_test} APPEND PROPERTY LABELS "gstreamer")
    endif()
  endforeach()
  # The other tests of unit_image_group_runtime_test's executable.
  foreach(_gstreamer_only_test image_group_encoder_runtime_test image_group_force_png_runtime_test)
    if (TEST ${_gstreamer_only_test})
      set_property(TEST ${_gstreamer_only_test} APPEND PROPERTY LABELS "gstreamer")
    endif()
  endforeach()
endif()
add_subdirectory(qualification)
