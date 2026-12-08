cmake_minimum_required(VERSION 3.16)
project(melm_cache_observer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(CTest)

set(LLAMA_CPP_SOURCE "" CACHE PATH "Pinned llama.cpp source checkout")
set(LLAMA_CPP_LIB_DIR "" CACHE PATH "Pinned AgentIShip llama_cpp/lib directory")

find_package(Git REQUIRED)
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -c "safe.directory=${LLAMA_CPP_SOURCE}"
            -C "${LLAMA_CPP_SOURCE}" rev-parse HEAD
    RESULT_VARIABLE GIT_STATUS OUTPUT_VARIABLE LLAMA_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT GIT_STATUS EQUAL 0 OR NOT LLAMA_HEAD STREQUAL "8f50b1db9a53059029f35bb6ae0084c01cee7b0b")
    message(FATAL_ERROR "Set LLAMA_CPP_SOURCE to the pinned Phase B checkout")
endif()

add_executable(melm-observer main.cpp)
target_compile_options(melm-observer PRIVATE -Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations)
target_include_directories(melm-observer PRIVATE "${LLAMA_CPP_SOURCE}/include" "${LLAMA_CPP_SOURCE}/ggml/include")
target_link_libraries(melm-observer PRIVATE
    "${LLAMA_CPP_LIB_DIR}/libllama.so"
    "${LLAMA_CPP_LIB_DIR}/libggml.so"
    "${LLAMA_CPP_LIB_DIR}/libggml-cpu.so"
    "${LLAMA_CPP_LIB_DIR}/libggml-base.so")
# The pinned HIP wheel's ROCm dependencies resolve in the existing ROCm image.
target_link_options(melm-observer PRIVATE -Wl,--allow-shlib-undefined)
set_target_properties(melm-observer PROPERTIES BUILD_RPATH "${LLAMA_CPP_LIB_DIR}")

if(BUILD_TESTING)
    add_executable(melm-observer-cpu-tests tests.cpp)
    target_compile_options(melm-observer-cpu-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME observer-cpu-core COMMAND melm-observer-cpu-tests "${CMAKE_CURRENT_BINARY_DIR}")
endif()
