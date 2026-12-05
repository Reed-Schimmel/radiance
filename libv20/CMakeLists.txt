# libv20 -- Vega 20 (MI60, gfx906, wave64) kernel library for Radiance.
#
# Built in-tree when RAD_GPU_TARGETS includes gfx906, or standalone against an installed radiance:
#   cmake -S libv20 -B build -DCMAKE_PREFIX_PATH=/opt/radiance -DRAD_GPU_TARGETS=gfx906
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libv20 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(V20_GPU_TARGETS "^gfx906")
if(NOT V20_GPU_TARGETS)
  message(STATUS "libv20: Vega 20 (gfx906) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(V20_HIP_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemma4_fused.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_had_quant_i8g.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_attn_paged.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gdn_prefill.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gdn_decode.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_w4a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_w8a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_iqr.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_logits_vocab.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_logits_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_w2a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_vocab_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v20_collectives.hip
)

set(V20_DECL_SRCS
  v20_rows.cpp
  v20_shapes.cpp
  v20_iqr_layout.cpp
)

rad_add_plugin(libv20 kernels
  SOURCES     ${V20_DECL_SRCS}
  HIP_SOURCES ${V20_HIP_SRCS}
  GPU_TARGETS ${V20_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(libv20 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

string(REPLACE ";" " " V20_BUILD_TARGET "${V20_GPU_TARGETS}")
target_compile_definitions(libv20 PRIVATE V20_BUILD_TARGET="${V20_BUILD_TARGET}")
set_target_properties(libv20 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
