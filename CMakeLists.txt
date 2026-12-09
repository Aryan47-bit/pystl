cmake_minimum_required(VERSION 3.15...3.27)
project(pystl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(pystl NB_STATIC src/pystl.cpp)

target_include_directories(pystl PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pystl PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(pystl PRIVATE /O2)
else()
    target_compile_options(pystl PRIVATE -O3)
endif()

install(TARGETS pystl LIBRARY DESTINATION .)