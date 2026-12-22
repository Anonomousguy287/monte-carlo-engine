# Build and test the C++ backend

The project uses CMake, C++17 and pybind11. The CMake project is configured from the repository root.

## Configure

```bash
cmake -S cpp -B build/cpp
```

## Build the extension and tests

```bash
cmake --build build/cpp --config Release
```

The CMake configuration places the `_core` extension under `src/montecarlo/_cpp/`.

## Run C++ tests

```bash
ctest --test-dir build/cpp --output-on-failure
```

When `BUILD_TESTING` is enabled, the CMake configuration requires GoogleTest.

## Build without C++ tests

```bash
cmake -S cpp -B build/cpp -DBUILD_TESTING=OFF
cmake --build build/cpp --config Release
```

## Generate the Doxygen reference

Install Doxygen and Graphviz on the build environment, then run from the repository root:

```bash
doxygen Doxyfile
```

With the supplied project configuration, HTML output is generated under `doxygen/html/`. Open `doxygen/html/index.html` in a browser. Generated HTML is a build artifact; commit the Doxyfile and source comments, not the generated output, unless the project deliberately publishes generated reference files.
