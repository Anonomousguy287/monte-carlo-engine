# Development Commands

Run commands from the repository root. The commands below use the project's `uv` environment.

## Environment

Synchronise the project environment:

```bash
uv sync
```

If you need to install the development dependency group explicitly:

```bash
uv sync --group dev
```

## Python Tests

Run the Python test suite:

```bash
uv run pytest
```

## MkDocs

Start the local documentation server:

```bash
uv run mkdocs serve
```

Build the documentation site:

```bash
uv run mkdocs build
```

## C++ Backend

Configure and build the C++ project:

```bash
cmake -S cpp -B build/cpp
cmake --build build/cpp --config Release
```

Run the C++ tests:

```bash
ctest --test-dir build/cpp --output-on-failure
```

To build the extension without the C++ test target, configure with testing disabled:

```bash
cmake -S cpp -B build/cpp -DBUILD_TESTING=OFF
cmake --build build/cpp --config Release
```

If CMake cannot locate pybind11, configure with the path reported by the active Python environment:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(uv run python -m pybind11 --cmakedir)"
```

## Doxygen

Generate the C++ API reference:

```bash
doxygen Doxyfile
```

The current Doxyfile writes the generated HTML reference to `doxygen/html/`. Open `doxygen/html/index.html` in a browser to view it separately.

For instructions on combining the Doxygen output with the MkDocs site, see [C++ API Documentation](cpp.md).

Commands may need platform-specific adjustments for Windows, macOS or Linux toolchains.
