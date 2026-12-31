cmake_minimum_required(VERSION 3.24)
project(llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # lets your editor (clangd) understand the code

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

# Build with -DSANITIZE=ON to turn on AddressSanitizer + UndefinedBehaviorSanitizer.
option(SANITIZE "Build with ASan + UBSan" OFF)
if(SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

# ---- The engine itself (your code) ----
add_library(engine_core
  src/tensor.cpp
  src/ops.cpp
  src/model.cpp
  src/sampler.cpp
  src/generate.cpp
  src/tokenizer.cpp
)
target_include_directories(engine_core PUBLIC src)
# Strict warnings on YOUR code only. -Werror: a warning is a build failure.
target_compile_options(engine_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)

# ---- Demo: prints a story as it is generated ----
add_executable(story_demo tools/story_demo.cpp)
target_link_libraries(story_demo PRIVATE engine_core)

# ---- Tests (GoogleTest, downloaded automatically on first configure) ----
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(engine_tests
  tests/test_tensor.cpp
  tests/test_allclose.cpp
  tests/test_ops.cpp
  tests/test_model.cpp
  tests/test_sampler.cpp
  tests/test_generate.cpp
  tests/test_tokenizer.cpp
  tests/allclose.cpp
  tests/load_reference.cpp
)
target_link_libraries(engine_tests PRIVATE engine_core GTest::gtest_main)
target_compile_options(engine_tests PRIVATE -Wall -Wextra)
target_compile_definitions(engine_tests PRIVATE
  REFERENCE_DIR="${CMAKE_SOURCE_DIR}/tests/reference"
  MODELS_DIR="${CMAKE_SOURCE_DIR}/models")

include(GoogleTest)
gtest_discover_tests(engine_tests)
