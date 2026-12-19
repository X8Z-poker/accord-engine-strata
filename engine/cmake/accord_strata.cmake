# cmake/accord_strata.cmake - Optional Accord ACRD 0.6.0 stage worker plugin (`accord-engine-strata`)
# and CPU-only unit tests. Included via a 2-line hook from `cmake/strata_gpu_engine.cmake`.

set(ACCORD_WIRE_C_INCLUDE_DIR "" CACHE PATH "Path to Accord accord-wire-c include directory (accord_wire.h)")
set(ACCORD_WIRE_C_LIB "" CACHE FILEPATH "Path to Accord accord_wire_c library (.dll.lib / .lib / .so / .a)")
option(ACCORD_STRATA_BUILD_TESTS "Build accord-engine-strata CPU-only unit tests" OFF)

if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND ACCORD_WIRE_C_INCLUDE_DIR AND ACCORD_WIRE_C_LIB)
  find_package(Threads REQUIRED)
  add_executable(accord-engine-strata
    src/accord/acrd_worker.cpp
    src/accord/cli_caps.cpp
    src/accord/auto_pack.cpp
    src/accord/acrd_remote_experts.cpp
    src/accord/strata_runtime.cpp)
  strata_utf8_manifest(accord-engine-strata)
  if(MSVC)
    target_compile_options(accord-engine-strata PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
  endif()
  target_include_directories(accord-engine-strata PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/accord
    ${_strata_gpu_include_directories}
    "${ACCORD_WIRE_C_INCLUDE_DIR}")
  target_compile_definitions(accord-engine-strata PRIVATE
    $<$<BOOL:${STRATA_ENABLE_CUDA}>:ACCORD_STRATA_HAVE_CUDA=1>
    $<$<BOOL:${STRATA_ENABLE_HIP}>:ACCORD_STRATA_HAVE_HIP=1>
    $<$<BOOL:${STRATA_HIP_GFX906}>:ACCORD_STRATA_HIP_GFX906=1>)
  target_link_libraries(accord-engine-strata PRIVATE
    strata_engine
    strata_prefill
    strata_spec
    $<TARGET_NAME_IF_EXISTS:strata_quant>
    ${_strata_gpu_runtime_target}
    "${ACCORD_WIRE_C_LIB}"
    Threads::Threads)
  if(WIN32)
    target_link_libraries(accord-engine-strata PRIVATE ws2_32 bcrypt userenv ntdll synchronization)
  elseif(UNIX)
    target_link_libraries(accord-engine-strata PRIVATE ${CMAKE_DL_LIBS})
  endif()
  message(STATUS "accord-engine-strata enabled (accord-wire-c: ${ACCORD_WIRE_C_LIB})")
endif()

if(STRATA_BUILD_TESTS OR ACCORD_STRATA_BUILD_TESTS)
  enable_testing()
  add_executable(accord_strata_unit_tests src/accord/cli_caps.cpp)
  target_include_directories(accord_strata_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/accord)
  target_compile_definitions(accord_strata_unit_tests PRIVATE ACCORD_STRATA_CLI_CAPS_TEST_MAIN=1)
  target_link_libraries(accord_strata_unit_tests PRIVATE strata_warnings)
  add_test(NAME accord_strata_unit_tests COMMAND accord_strata_unit_tests)

  if(STRATA_NATIVE_EXPERTS AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/auto_pack_test.cpp" AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/auto_pack.cpp")
    add_executable(accord_strata_auto_pack_test
      src/accord/auto_pack_test.cpp
      src/accord/auto_pack.cpp)
    target_include_directories(accord_strata_auto_pack_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/accord)
    target_link_libraries(accord_strata_auto_pack_test PRIVATE
      strata_artifact
      strata_kernels_cpu
      strata_quant
      strata_warnings)
    add_test(NAME accord_strata_auto_pack_test COMMAND accord_strata_auto_pack_test)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/strata_runtime_test.cpp")
    add_executable(accord_strata_runtime_test src/accord/strata_runtime_test.cpp)
    target_include_directories(accord_strata_runtime_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/accord)
    target_link_libraries(accord_strata_runtime_test PRIVATE strata_warnings)
    add_test(NAME accord_strata_runtime_test COMMAND accord_strata_runtime_test)
  endif()

  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND
     ACCORD_WIRE_C_INCLUDE_DIR AND ACCORD_WIRE_C_LIB AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/turn_swap_loopback_test.cpp")
    add_executable(accord_turn_swap_loopback_test
      src/accord/turn_swap_loopback_test.cpp
      src/accord/acrd_remote_experts.cpp)
    strata_utf8_manifest(accord_turn_swap_loopback_test)
    target_include_directories(accord_turn_swap_loopback_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/accord
      ${_strata_gpu_include_directories}
      "${ACCORD_WIRE_C_INCLUDE_DIR}")
    target_link_libraries(accord_turn_swap_loopback_test PRIVATE
      strata_engine
      $<TARGET_NAME_IF_EXISTS:strata_quant>
      ${_strata_gpu_runtime_target}
      "${ACCORD_WIRE_C_LIB}"
      Threads::Threads)
    if(WIN32)
      target_link_libraries(accord_turn_swap_loopback_test PRIVATE ws2_32 bcrypt userenv ntdll synchronization)
    elseif(UNIX)
      target_link_libraries(accord_turn_swap_loopback_test PRIVATE ${CMAKE_DL_LIBS})
    endif()
  endif()

  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND
     ACCORD_WIRE_C_INCLUDE_DIR AND ACCORD_WIRE_C_LIB AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/remote_prefill_loopback_test.cpp")
    add_executable(accord_remote_prefill_loopback_test
      src/accord/remote_prefill_loopback_test.cpp
      src/accord/acrd_remote_experts.cpp)
    strata_utf8_manifest(accord_remote_prefill_loopback_test)
    target_include_directories(accord_remote_prefill_loopback_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/accord
      ${_strata_gpu_include_directories}
      "${ACCORD_WIRE_C_INCLUDE_DIR}")
    target_link_libraries(accord_remote_prefill_loopback_test PRIVATE
      strata_engine
      $<TARGET_NAME_IF_EXISTS:strata_quant>
      ${_strata_gpu_runtime_target}
      "${ACCORD_WIRE_C_LIB}"
      Threads::Threads)
    if(WIN32)
      target_link_libraries(accord_remote_prefill_loopback_test PRIVATE ws2_32 bcrypt userenv ntdll synchronization)
    elseif(UNIX)
      target_link_libraries(accord_remote_prefill_loopback_test PRIVATE ${CMAKE_DL_LIBS})
    endif()
  endif()

  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND
     ACCORD_WIRE_C_INCLUDE_DIR AND ACCORD_WIRE_C_LIB AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/accord/remote_reconnect_loopback_test.cpp")
    add_executable(accord_remote_reconnect_loopback_test
      src/accord/remote_reconnect_loopback_test.cpp
      src/accord/acrd_remote_experts.cpp)
    strata_utf8_manifest(accord_remote_reconnect_loopback_test)
    target_include_directories(accord_remote_reconnect_loopback_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/accord
      ${_strata_gpu_include_directories}
      "${ACCORD_WIRE_C_INCLUDE_DIR}")
    target_link_libraries(accord_remote_reconnect_loopback_test PRIVATE
      strata_engine
      $<TARGET_NAME_IF_EXISTS:strata_quant>
      ${_strata_gpu_runtime_target}
      "${ACCORD_WIRE_C_LIB}"
      Threads::Threads)
    if(WIN32)
      target_link_libraries(accord_remote_reconnect_loopback_test PRIVATE ws2_32 bcrypt userenv ntdll synchronization)
    elseif(UNIX)
      target_link_libraries(accord_remote_reconnect_loopback_test PRIVATE ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME accord_remote_reconnect_loopback_test COMMAND accord_remote_reconnect_loopback_test)
  endif()
endif()
