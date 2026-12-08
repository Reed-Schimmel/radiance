# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/readout_w8a8 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(readout_w8a8 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(readout_w8a8 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/readout_w8a8.cpp)
