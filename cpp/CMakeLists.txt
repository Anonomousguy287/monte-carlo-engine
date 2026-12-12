
cmake_minimum_required(VERSION 3.18)
project(montecarlo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core
    bindings.cpp
    src/random.cpp
    src/estimators.cpp
    src/sampling.cpp
    src/variance_reduction.cpp
    src/control_variates.cpp
    src/importance_sampling.cpp
    src/statistics.cpp
    src/importance_diagnostics.cpp
    src/distributions.cpp
    src/numerical_utils.cpp
    src/convergence.cpp
    src/parallel.cpp
    src/random_walks.cpp
)

target_include_directories(_core PRIVATE include)

set(PYTHON_EXTENSION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/montecarlo/_cpp")

set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PYTHON_EXTENSION_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${PYTHON_EXTENSION_DIR}"
)

foreach(CONFIG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${CONFIG} "${PYTHON_EXTENSION_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_${CONFIG} "${PYTHON_EXTENSION_DIR}"
    )
endforeach()

include(CTest)

if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)

    add_executable(cpp_tests
        ../tests/cpp/test_random.cpp
        ../tests/cpp/test_estimators.cpp
        ../tests/cpp/test_sampling.cpp
        ../tests/cpp/test_variance_reduction.cpp
        ../tests/cpp/test_control_variates.cpp
        ../tests/cpp/test_importance_sampling.cpp
        ../tests/cpp/test_statistics.cpp
        ../tests/cpp/test_importance_diagnostics.cpp
        ../tests/cpp/test_distributions.cpp
        ../tests/cpp/test_numerical_utils.cpp
        ../tests/cpp/test_convergence.cpp
        ../tests/cpp/test_parallel.cpp
        ../tests/cpp/test_random_walks.cpp
        src/random.cpp
        src/estimators.cpp
        src/sampling.cpp
        src/variance_reduction.cpp
        src/control_variates.cpp
        src/importance_sampling.cpp
        src/statistics.cpp
        src/importance_diagnostics.cpp
        src/distributions.cpp
        src/numerical_utils.cpp
        src/convergence.cpp
        src/parallel.cpp
        src/random_walks.cpp
    )

    target_include_directories(cpp_tests PRIVATE include)

    target_link_libraries(cpp_tests PRIVATE GTest::gtest_main)

    include(GoogleTest)
    gtest_discover_tests(cpp_tests)
    
endif()
