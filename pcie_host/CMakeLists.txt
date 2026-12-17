cmake_minimum_required(VERSION 3.16)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../deps/manifest.json" SIMAPCIE_MANIFEST)
string(REGEX MATCH
  "\"package-version\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\""
  SIMAPCIE_PACKAGE_VERSION_MATCH "${SIMAPCIE_MANIFEST}")
set(SIMAPCIE_PACKAGE_VERSION "${CMAKE_MATCH_1}")
if (SIMAPCIE_PACKAGE_VERSION STREQUAL "")
  message(FATAL_ERROR "Failed to read package-version from ../deps/manifest.json")
endif()

project(SimaPCIeHost VERSION ${SIMAPCIE_PACKAGE_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT AND NOT WIN32)
  set(CMAKE_INSTALL_PREFIX "/usr" CACHE PATH "Install prefix" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Platform service API headers have one validated installed delivery owner.
# A raw include-path cache entry must not bypass its provenance checks.
if (SIMAPCIE_SVC_INCLUDE_DIR)
  message(FATAL_ERROR "Install Scheduler's pcie_service_headers component; raw SIMAPCIE_SVC_INCLUDE_DIR is no longer accepted")
endif()

option(SIMAPCIE_BUILD_TESTS "Build PCIe host unit tests" ON)
option(SIMAPCIE_BUILD_HARDWARE_TESTS "Build installable PCIe host hardware tests" OFF)
option(SIMAPCIE_BUILD_EXAMPLES "Build PCIe host C++ examples" OFF)
option(SIMAPCIE_BUILD_PYTHON "Build PCIe host Python bindings via nanobind" OFF)
option(SIMAPCIE_BUILD_TUTORIALS "Build installable PCIe host tutorials" ON)
# The transport library, plugin and ABI headers are supplied by the installed
# Scheduler host component. Core never repackages another producer's files.
if(SIMAPCIE_NEATPCIEHOST_PLUGIN OR SIMAPCIE_NEATPCIEHOST_INCLUDE_DIR)
  message(FATAL_ERROR "Install Scheduler's pcie_host component; standalone plugin/header artifacts are no longer accepted")
endif()

if (DEFINED COPROC_BUILD_TESTS)
  set(SIMAPCIE_BUILD_TESTS "${COPROC_BUILD_TESTS}")
endif()
if (DEFINED COPROC_BUILD_HARDWARE_TESTS)
  set(SIMAPCIE_BUILD_HARDWARE_TESTS "${COPROC_BUILD_HARDWARE_TESTS}")
endif()
if (DEFINED COPROC_BUILD_PYTHON)
  set(SIMAPCIE_BUILD_PYTHON "${COPROC_BUILD_PYTHON}")
endif()

get_filename_component(SIMA_NEAT_CORE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
find_package(SimaScheduler CONFIG REQUIRED COMPONENTS pcie_host pcie_service_headers)
if(WIN32)
  set(SIMAPCIE_GENAI_SERVICE_SOURCE
    ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai/ServiceWindows.cpp)
else()
  set(SIMAPCIE_GENAI_SERVICE_SOURCE
    ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai/Service.cpp)
endif()
find_package(ZLIB REQUIRED)
find_package(nlohmann_json QUIET)
if (NOT TARGET nlohmann_json::nlohmann_json)
  message(FATAL_ERROR
    "Missing nlohmann_json development package (Ubuntu package: "
    "nlohmann-json3-dev)")
endif()
pkg_check_modules(SIMAPCIE_GST REQUIRED IMPORTED_TARGET
  gstreamer-1.0
  gstreamer-app-1.0
  glib-2.0
)

if (WIN32)
  set(SIMAPCIE_PROCESS_RUNNER_SOURCE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/SshRunnerWindows.cpp)
else()
  set(SIMAPCIE_PROCESS_RUNNER_SOURCE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/SshRunnerPosix.cpp)
endif()

set(SIMA_NEAT_PCIE_HOST_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/HostPlatform.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/Model.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/HostPcieChannel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/HostPcieOutputLayout.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/HostPcieTensorPayload.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/HostPcieTensorSetMeta.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ModelArchiveSnapshot.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ModelOptionsJsonWriter.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/PcieModelFactsReader.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/RemoteRuntime.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/Runtime.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/SshRunner.cpp
  ${SIMAPCIE_PROCESS_RUNNER_SOURCE}
  ${SIMA_NEAT_CORE_ROOT}/src/model/ModelArchiveLoader.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/MlaElfIoTopology.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/MpkContract.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/static_contract/AfePublicationLedger.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/static_contract/KernelRegistry.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/static_contract/ModelExecutionPlan.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/static_contract/MpkDecoder.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/pipeline/internal/sima/static_contract/TvmHostModuleGraph.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/genai/GenAIModel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/genai/ModelAssets.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/genai/MediaStage.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/genai/RemoteSession.cpp
  ${SIMA_NEAT_CORE_ROOT}/src/genai/ModelDirectory.cpp
  ${SIMAPCIE_GENAI_SERVICE_SOURCE}
)

add_library(sima_neat_pcie_host STATIC
  ${SIMA_NEAT_PCIE_HOST_SOURCES}
)

target_compile_definitions(sima_neat_pcie_host PRIVATE SIMA_NEAT_INTERNAL=1
  SIMA_NEAT_PCIE_HOST_VERSION="${PROJECT_VERSION}")
target_include_directories(sima_neat_pcie_host PRIVATE
  ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai)
target_include_directories(sima_neat_pcie_host PUBLIC $<BUILD_INTERFACE:${SIMA_NEAT_CORE_ROOT}/include>)
target_link_libraries(sima_neat_pcie_host PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(sima_neat_pcie_host PRIVATE
  SimaScheduler::pcie_service_headers)
target_include_directories(sima_neat_pcie_host
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${SIMA_NEAT_CORE_ROOT}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMA_NEAT_CORE_ROOT}/src
    ${SIMAPCIE_GST_INCLUDE_DIRS}
)
target_link_libraries(sima_neat_pcie_host PUBLIC
  $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>
  PRIVATE SimaScheduler::pcie_host)
if(NOT WIN32)
  # Installed genai/GenAIValueTypes.h includes nlohmann/json.hpp; Windows ships that header.
  target_link_libraries(sima_neat_pcie_host PUBLIC
    $<INSTALL_INTERFACE:nlohmann_json::nlohmann_json>)
endif()
target_link_libraries(sima_neat_pcie_host PRIVATE
  PkgConfig::SIMAPCIE_GST
  Threads::Threads
  ZLIB::ZLIB
)
if (WIN32)
  target_link_libraries(sima_neat_pcie_host PRIVATE advapi32 bcrypt ole32 shell32)
endif()
# ABI headers and generic wire contracts are supplied by Scheduler's native host
# component. A separately acquired platform plugin is a runtime dependency only.

install(TARGETS sima_neat_pcie_host
  EXPORT SimaPCIeHostTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
)

install(FILES ${SIMA_NEAT_CORE_ROOT}/include/genai/GenAIValueTypes.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/genai COMPONENT Development)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/simaai/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simaai
  COMPONENT Development
)

if(NOT WIN32)
  install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/pcie-setup.sh
    ${SIMA_NEAT_CORE_ROOT}/scripts/neat
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT Runtime
  )
  install(FILES ${SIMA_NEAT_CORE_ROOT}/scripts/neat_pcie_status.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/sima-pcie-host
    COMPONENT Runtime)
endif()

if(WIN32)
  get_target_property(SIMAPCIE_NLOHMANN_INCLUDE_DIRS
    nlohmann_json::nlohmann_json INTERFACE_INCLUDE_DIRECTORIES)
  set(SIMAPCIE_NLOHMANN_INCLUDE_ROOT "")
  foreach(candidate IN LISTS SIMAPCIE_NLOHMANN_INCLUDE_DIRS)
    if(EXISTS "${candidate}/nlohmann/json.hpp")
      set(SIMAPCIE_NLOHMANN_INCLUDE_ROOT "${candidate}")
      break()
    endif()
  endforeach()
  if(SIMAPCIE_NLOHMANN_INCLUDE_ROOT STREQUAL "")
    message(FATAL_ERROR "Could not locate the selected nlohmann/json.hpp for Windows packaging")
  endif()
  install(DIRECTORY ${SIMAPCIE_NLOHMANN_INCLUDE_ROOT}/nlohmann
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT Development
  )
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann-json-LICENSE.MIT
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/sima-pcie-host
    COMPONENT Development
  )
  install(PROGRAMS
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/sima-pcie-host-env.cmd
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/sima-pcie-host-run.cmd
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/sima-pcie-host-doctor.cmd
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/pcie-setup.cmd
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/neat.cmd
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT Runtime
  )
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/scripts/windows/pcie-setup.ps1
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT Runtime
  )
  install(FILES ${SIMA_NEAT_CORE_ROOT}/scripts/neat_pcie_status.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/sima-pcie-host
    COMPONENT Runtime)
endif()

set(SIMAPCIE_APPLICATION_SKILL_INSTALL_DIR
  ${CMAKE_INSTALL_DATADIR}/sima-pcie-host/skills/neat-pcie-application-builder)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/skills/neat-pcie-application-builder/SKILL.md
  ${CMAKE_CURRENT_SOURCE_DIR}/skills/neat-pcie-application-builder/playbook.yml
  DESTINATION ${SIMAPCIE_APPLICATION_SKILL_INSTALL_DIR}
  COMPONENT Runtime
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/skills/neat-pcie-application-builder/references/
  DESTINATION ${SIMAPCIE_APPLICATION_SKILL_INSTALL_DIR}/references
  COMPONENT Runtime
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/skills/neat-pcie-application-builder/targets/codex/agents/
  DESTINATION ${SIMAPCIE_APPLICATION_SKILL_INSTALL_DIR}/agents
  COMPONENT Runtime
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/skills/neat-pcie-application-builder/targets/
  DESTINATION ${SIMAPCIE_APPLICATION_SKILL_INSTALL_DIR}/targets
  COMPONENT Runtime
)

set(SimaPCIeHost_INSTALL_CMAKEDIR
  ${CMAKE_INSTALL_LIBDIR}/cmake/SimaPCIeHost
)

set(SIMAPCIE_SCHEDULER_CONFIG_COMPONENTS pcie_host pcie_service_headers)
if(MSVC)
  string(REGEX MATCH "^[0-9]+[.][0-9]+" SIMAPCIE_MSVC_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
endif()

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/SimaPCIeHostConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/SimaPCIeHostConfig.cmake
  INSTALL_DESTINATION ${SimaPCIeHost_INSTALL_CMAKEDIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/SimaPCIeHostConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(
  EXPORT SimaPCIeHostTargets
  FILE SimaPCIeHostTargets.cmake
  NAMESPACE SimaPCIeHost::
  DESTINATION ${SimaPCIeHost_INSTALL_CMAKEDIR}
  COMPONENT Development
)

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/SimaPCIeHostConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/SimaPCIeHostConfigVersion.cmake
  DESTINATION ${SimaPCIeHost_INSTALL_CMAKEDIR}
  COMPONENT Development
)


if (SIMAPCIE_BUILD_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME pcie_host_python_wheel_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_wheel_metadata.py")
  add_test(NAME pcie_host_python_windows_runtime_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_windows_runtime.py")
  add_test(NAME pcie_host_cmake_package_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cmake_package_contract.py")
  add_test(NAME pcie_host_python_tutorial_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_tutorial_contract.py")
  add_test(NAME pcie_host_windows_packaging_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_packaging_contract.py")
  add_test(NAME pcie_host_windows_metadata_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_metadata.py")
  add_test(NAME pcie_host_windows_ci_contract
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_ci.py")
  # Exercise the production service adapters without a card or Platform daemon.
  # The fake provider is test-only and has no install or package rule.
  if(WIN32)
    set(SIMAPCIE_FAKE_GENAI_SERVICE_SOURCE
      tests/fake_genai_service_windows.cpp)
  else()
    set(SIMAPCIE_FAKE_GENAI_SERVICE_SOURCE
      tests/fake_genai_service.cpp)
  endif()
  add_library(fake_genai_service SHARED ${SIMAPCIE_FAKE_GENAI_SERVICE_SOURCE})
  target_link_libraries(fake_genai_service PRIVATE
    nlohmann_json::nlohmann_json Threads::Threads SimaScheduler::pcie_service_headers)
  if(WIN32)
    set_target_properties(fake_genai_service PROPERTIES
      OUTPUT_NAME SiMaPCIe
      PREFIX ""
      WINDOWS_EXPORT_ALL_SYMBOLS ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-genai-service
      ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-genai-service)
  else()
    set_target_properties(fake_genai_service PROPERTIES OUTPUT_NAME simaaipcie
      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-genai-service)
  endif()

  add_executable(unit_pcie_host_genai_service_test
    tests/unit_pcie_host_genai_service_test.cpp)
  target_include_directories(unit_pcie_host_genai_service_test PRIVATE
    ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai)
  target_link_libraries(unit_pcie_host_genai_service_test PRIVATE
    SimaScheduler::pcie_service_headers)
  target_link_libraries(unit_pcie_host_genai_service_test PRIVATE
    sima_neat_pcie_host fake_genai_service)
  if(WIN32)
    # Beside the fake SiMaPCIe.dll, as unit_pcie_host_genai_assets_test below.
    set_target_properties(unit_pcie_host_genai_service_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-genai-service)
    add_test(NAME unit_pcie_host_genai_service_test
      COMMAND ${CMAKE_COMMAND} -E env
        "SIMA_WINDOWS_PLATFORM_RUNTIME_DIR=$<TARGET_FILE_DIR:fake_genai_service>"
        "PATH=$<TARGET_FILE_DIR:fake_genai_service>$<SEMICOLON>$ENV{PATH}"
        $<TARGET_FILE:unit_pcie_host_genai_service_test>)
  else()
    add_test(NAME unit_pcie_host_genai_service_test
      COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fake_genai_service>:$ENV{LD_LIBRARY_PATH}"
        $<TARGET_FILE:unit_pcie_host_genai_service_test>)
  endif()
  set_tests_properties(unit_pcie_host_genai_service_test PROPERTIES TIMEOUT 10)

  add_executable(unit_pcie_host_genai_assets_test tests/unit_pcie_host_genai_assets_test.cpp)
  target_include_directories(unit_pcie_host_genai_assets_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai)
  target_link_libraries(unit_pcie_host_genai_assets_test PRIVATE
    sima_neat_pcie_host fake_genai_service)
  if(WIN32)
    # Windows resolves startup imports from System32 before PATH. Keep this
    # test beside its fake SiMaPCIe.dll so the installed Platform DLL cannot
    # satisfy the import by name before the test substitute is considered.
    set_target_properties(unit_pcie_host_genai_assets_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-genai-service)
    add_test(NAME unit_pcie_host_genai_assets_test
      COMMAND ${CMAKE_COMMAND} -E env
        "SIMA_WINDOWS_PLATFORM_RUNTIME_DIR=$<TARGET_FILE_DIR:fake_genai_service>"
        "PATH=$<TARGET_FILE_DIR:fake_genai_service>$<SEMICOLON>$ENV{PATH}"
        $<TARGET_FILE:unit_pcie_host_genai_assets_test>)
  else()
    add_test(NAME unit_pcie_host_genai_assets_test
      COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fake_genai_service>:$ENV{LD_LIBRARY_PATH}"
        $<TARGET_FILE:unit_pcie_host_genai_assets_test>)
  endif()
  set_tests_properties(unit_pcie_host_genai_assets_test PROPERTIES TIMEOUT 10)

  if(NOT WIN32)
    add_test(NAME pcie_host_delivery_contract
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_delivery.py")
    add_test(NAME pcie_host_service_header_contract
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_service_header_contract.py")
  endif()
  enable_testing()

  add_executable(unit_pcie_host_options_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_options_test.cpp
  )
  target_link_libraries(unit_pcie_host_options_test PRIVATE sima_neat_pcie_host)
  target_include_directories(unit_pcie_host_options_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

  add_executable(unit_pcie_host_caps_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_caps_test.cpp
  )
  target_link_libraries(unit_pcie_host_caps_test PRIVATE sima_neat_pcie_host)
  target_include_directories(unit_pcie_host_caps_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMAPCIE_GST_INCLUDE_DIRS}
  )

  add_executable(unit_pcie_host_tensor_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_tensor_test.cpp
  )
  target_link_libraries(unit_pcie_host_tensor_test PRIVATE sima_neat_pcie_host SimaScheduler::pcie_host)
  target_include_directories(unit_pcie_host_tensor_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMA_NEAT_CORE_ROOT}/include
    ${SIMAPCIE_GST_INCLUDE_DIRS}
  )

  add_executable(unit_pcie_host_model_facts_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_model_facts_test.cpp
  )
  target_compile_definitions(unit_pcie_host_model_facts_test PRIVATE SIMA_NEAT_INTERNAL=1)
  target_include_directories(unit_pcie_host_model_facts_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMA_NEAT_CORE_ROOT}/src
  )
  target_link_libraries(unit_pcie_host_model_facts_test PRIVATE sima_neat_pcie_host)

  add_executable(unit_pcie_host_output_layout_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_output_layout_test.cpp
  )
  target_include_directories(unit_pcie_host_output_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(unit_pcie_host_output_layout_test PRIVATE
    sima_neat_pcie_host SimaScheduler::pcie_host PkgConfig::SIMAPCIE_GST)
  add_test(NAME unit_pcie_host_output_layout_test COMMAND unit_pcie_host_output_layout_test)

  add_executable(unit_pcie_host_model_archive_snapshot_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_model_archive_snapshot_test.cpp
  )
  target_compile_definitions(unit_pcie_host_model_archive_snapshot_test PRIVATE
    SIMA_NEAT_INTERNAL=1)
  target_include_directories(unit_pcie_host_model_archive_snapshot_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMA_NEAT_CORE_ROOT}/src
  )
  target_link_libraries(unit_pcie_host_model_archive_snapshot_test PRIVATE
    sima_neat_pcie_host ZLIB::ZLIB)

  add_executable(unit_pcie_host_lifecycle_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_lifecycle_test.cpp
  )
  target_include_directories(unit_pcie_host_lifecycle_test PRIVATE
    ${SIMA_NEAT_CORE_ROOT}/tests
  )
  target_link_libraries(unit_pcie_host_lifecycle_test PRIVATE sima_neat_pcie_host)

  # Builds Model.cpp against the test's fake channel and card runner instead of the library.
  add_executable(unit_pcie_host_model_teardown_test
    ${CMAKE_CURRENT_SOURCE_DIR}/src/Model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_model_teardown_test.cpp
  )
  target_include_directories(unit_pcie_host_model_teardown_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${SIMA_NEAT_CORE_ROOT}/include
  )
  target_link_libraries(unit_pcie_host_model_teardown_test PRIVATE PkgConfig::SIMAPCIE_GST)

  add_executable(unit_pcie_pipeline_lifecycle_test
    ${SIMA_NEAT_CORE_ROOT}/tests/unit_testing/unit_pcie_pipeline_lifecycle_test.cpp
  )
  target_include_directories(unit_pcie_pipeline_lifecycle_test PRIVATE
    ${SIMA_NEAT_CORE_ROOT}
  )

  add_executable(unit_pcie_host_runtime_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_runtime_test.cpp
  )
  target_link_libraries(unit_pcie_host_runtime_test PRIVATE sima_neat_pcie_host)

  add_executable(unit_pcie_host_ssh_runner_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_ssh_runner_test.cpp
  )
  target_link_libraries(unit_pcie_host_ssh_runner_test PRIVATE sima_neat_pcie_host)
  target_include_directories(unit_pcie_host_ssh_runner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

  add_executable(unit_pcie_host_async_test_runner_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_pcie_host_async_test_runner_test.cpp
  )
  target_link_libraries(unit_pcie_host_async_test_runner_test PRIVATE Threads::Threads)
  target_include_directories(unit_pcie_host_async_test_runner_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  if(NOT WIN32)
    add_executable(unit_pcie_host_genai_remote_session_test
      tests/unit_pcie_host_genai_remote_session_test.cpp)
    target_link_libraries(unit_pcie_host_genai_remote_session_test PRIVATE sima_neat_pcie_host)
    target_include_directories(unit_pcie_host_genai_remote_session_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME unit_pcie_host_genai_remote_session_test
      COMMAND unit_pcie_host_genai_remote_session_test)
    set_tests_properties(unit_pcie_host_genai_remote_session_test PROPERTIES TIMEOUT 10)

    # Runs the card start script locally through a fake ssh and a fake card worker.
    add_executable(unit_pcie_host_remote_runtime_test tests/unit_pcie_host_remote_runtime_test.cpp)
    target_link_libraries(unit_pcie_host_remote_runtime_test PRIVATE sima_neat_pcie_host)
    target_include_directories(unit_pcie_host_remote_runtime_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(unit_pcie_host_remote_runtime_test PRIVATE
      SIMA_NEAT_PCIE_HOST_VERSION="${PROJECT_VERSION}")
    add_test(NAME unit_pcie_host_remote_runtime_test COMMAND unit_pcie_host_remote_runtime_test)
    set_tests_properties(unit_pcie_host_remote_runtime_test PROPERTIES TIMEOUT 120)

    add_executable(unit_pcie_host_genai_values_test tests/unit_pcie_host_genai_values_test.cpp)
    target_link_libraries(unit_pcie_host_genai_values_test PRIVATE sima_neat_pcie_host)
    target_include_directories(unit_pcie_host_genai_values_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src ${SIMA_NEAT_CORE_ROOT}/src
      ${SIMA_NEAT_CORE_ROOT}/shared/pcie_genai)
    add_test(NAME unit_pcie_host_genai_values_test COMMAND unit_pcie_host_genai_values_test)

    target_link_libraries(unit_pcie_host_genai_values_test PRIVATE fake_genai_service)
    set_tests_properties(unit_pcie_host_genai_values_test PROPERTIES TIMEOUT 20
      ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fake_genai_service>")
  endif()

  add_test(NAME unit_pcie_host_options_test COMMAND unit_pcie_host_options_test)
  add_test(NAME unit_pcie_host_caps_test COMMAND unit_pcie_host_caps_test)
  add_test(NAME unit_pcie_host_tensor_test COMMAND unit_pcie_host_tensor_test)
  add_test(NAME unit_pcie_host_model_facts_test COMMAND unit_pcie_host_model_facts_test)
  add_test(NAME unit_pcie_host_model_archive_snapshot_test
    COMMAND unit_pcie_host_model_archive_snapshot_test)
  add_test(NAME unit_pcie_host_lifecycle_test COMMAND unit_pcie_host_lifecycle_test)
  add_test(NAME unit_pcie_host_model_teardown_test COMMAND unit_pcie_host_model_teardown_test)
  add_test(NAME unit_pcie_pipeline_lifecycle_test COMMAND unit_pcie_pipeline_lifecycle_test)
  add_test(NAME unit_pcie_host_runtime_test COMMAND unit_pcie_host_runtime_test)
  add_test(NAME unit_pcie_host_ssh_runner_test COMMAND unit_pcie_host_ssh_runner_test)
  add_test(NAME unit_pcie_host_async_test_runner_test COMMAND unit_pcie_host_async_test_runner_test)
endif()

if (SIMAPCIE_BUILD_HARDWARE_TESTS)
  add_subdirectory(tests/hardware)
endif()

if (SIMAPCIE_BUILD_TUTORIALS)
  add_subdirectory(tutorials)
endif()

if (SIMAPCIE_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if (SIMAPCIE_BUILD_PYTHON)
  add_subdirectory(python)
endif()

if(WIN32)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/PackagingWindows.cmake")
  return()
endif()

set(CPACK_GENERATOR "DEB")
set(CPACK_PACKAGE_NAME "sima-pcie-host")
set(CPACK_PACKAGE_VENDOR "SiMa.ai")
set(CPACK_PACKAGE_CONTACT "support@sima.ai")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "SiMa.ai")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Host-side NEAT PCIe coprocessor runtime")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_PRIORITY "optional")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
set(CPACK_DEB_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_ALL Runtime Development)
set(CPACK_COMPONENT_RUNTIME_DISPLAY_NAME "SiMa PCIe host runtime")
set(CPACK_COMPONENT_DEVELOPMENT_DISPLAY_NAME "SiMa PCIe host development files")
set(CPACK_COMPONENT_DEVELOPMENT_DEPENDS Runtime)

set(SIMAPCIE_SCHEDULER_PACKAGE_VERSION "" CACHE STRING "Exact selected native Scheduler DEB version")
set(_native_package_guard "message(FATAL_ERROR \"Native Core packaging requires its selected Scheduler DEB version\")")
set(_scheduler_runtime "simaai-scheduler-pcie-host")
set(_scheduler_dev "simaai-scheduler-pcie-host-dev")
if(SIMAPCIE_SCHEDULER_PACKAGE_VERSION MATCHES "^[0-9][0-9A-Za-z.+:~-]*$")
  set(_scheduler_runtime "simaai-scheduler-pcie-host (= ${SIMAPCIE_SCHEDULER_PACKAGE_VERSION})")
  set(_scheduler_dev "simaai-scheduler-pcie-host-dev (= ${SIMAPCIE_SCHEDULER_PACKAGE_VERSION})")
  set(_native_package_guard "")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/NativePackageGuard.cmake" "${_native_package_guard}\n")
set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_BINARY_DIR}/NativePackageGuard.cmake")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_NAME "sima-pcie-host")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_SECTION "libs")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_DEPENDS
  "${_scheduler_runtime}, libstdc++6, openssh-client, python3, iproute2, libgstreamer-plugins-base1.0-0, libglib2.0-0"
)
set(CPACK_DEBIAN_RUNTIME_PACKAGE_RECOMMENDS "sshpass")
set(CPACK_DEBIAN_RUNTIME_DESCRIPTION
  "Host-side NEAT PCIe API; GStreamer transport is provided by Scheduler.")

set(CPACK_DEBIAN_DEVELOPMENT_PACKAGE_NAME "sima-pcie-host-dev")
set(CPACK_DEBIAN_DEVELOPMENT_PACKAGE_SECTION "libdevel")
set(CPACK_DEBIAN_DEVELOPMENT_PACKAGE_DEPENDS
  "sima-pcie-host (= ${PROJECT_VERSION}), ${_scheduler_dev}, pkg-config, libgstreamer1.0-dev, libgstreamer-plugins-base1.0-dev, libglib2.0-dev, libopencv-dev, zlib1g-dev, nlohmann-json3-dev"
)
set(CPACK_DEBIAN_DEVELOPMENT_DESCRIPTION
  "Headers, static library, and CMake package files for the NEAT PCIe host API.")

include(CPack)
