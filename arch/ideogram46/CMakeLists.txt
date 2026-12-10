# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/ideogram46 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(ideogram46 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(ideogram46 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/ideogram46.cpp)
