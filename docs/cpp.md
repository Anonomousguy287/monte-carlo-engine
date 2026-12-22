# C++ API Documentation

The C++ backend documentation is generated using [Doxygen](https://www.doxygen.nl/) and [Graphviz](https://graphviz.org/).

## Prerequisites

On Ubuntu or WSL, install the required tools:

```bash
sudo apt update
sudo apt install doxygen graphviz
```

## Generate the documentation

From the repository root, run:

```bash
doxygen Doxyfile
```

This generates the HTML documentation in:

```text
doxygen/html/
```

## View the documentation

Open the generated homepage:

```bash
explorer.exe doxygen/html/index.html
```

Alternatively, open `doxygen/html/index.html` in your browser.

## Regenerating

Run `doxygen Doxyfile` again whenever the documented C++ headers, source files or Doxygen configuration change.

The generated HTML is not committed to the repository. The `Doxyfile` and documented C++ source files are committed so the reference can be regenerated locally.