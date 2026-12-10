cmake_minimum_required(VERSION 3.25)
project(omlx_ple_staging LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RES
)
if(NOT NB_RES EQUAL 0)
  message(FATAL_ERROR "nanobind CMake directory not found")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import mlx; print(mlx.__path__[0])"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_DIR
  RESULT_VARIABLE MLX_RES
)
if(NOT MLX_RES EQUAL 0)
  message(FATAL_ERROR "MLX package directory not found")
endif()

nanobind_add_module(_ext NB_DOMAIN mlx csrc/ple_staging.cpp)
target_include_directories(_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc" "${MLX_DIR}/include")
target_link_directories(_ext PRIVATE "${MLX_DIR}/lib")
target_link_libraries(_ext PRIVATE mlx)
target_compile_options(_ext PRIVATE -O3 -fvisibility=hidden)
if(APPLE)
  set_target_properties(_ext PROPERTIES
    BUILD_RPATH "${MLX_DIR}/lib"
    INSTALL_RPATH "@loader_path;@loader_path/../../../mlx/lib;${MLX_DIR}/lib"
  )
endif()
