# Development commands

Run commands from the repository root.

## Environment

```bash
uv sync
```

## Python tests

```bash
uv run pytest
```

## Documentation

```bash
uv run mkdocs serve
uv run mkdocs build
```

## C++ backend

```bash
cmake -S cpp -B build/cpp
cmake --build build/cpp --config Release
ctest --test-dir build/cpp --output-on-failure
```

To build only the extension without the C++ test target:

```bash
cmake -S cpp -B build/cpp -DBUILD_TESTING=OFF
cmake --build build/cpp --config Release
```

## Doxygen

```bash
doxygen Doxyfile
```

The generated HTML reference is written to `doxygen/html/` by the current Doxyfile. Open `doxygen/html/index.html` in a browser.

Commands may need platform-specific adjustments for Windows, macOS or Linux toolchains.
