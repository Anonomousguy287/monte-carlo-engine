cmake_minimum_required(VERSION 3.18)
project(montecarlo_cpp LANGUAGES CXX)

# Add the pybind11 extension here once the first Python reference implementation
# is tested. Keep the C++ build separate from the Python package configuration.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
