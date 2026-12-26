# C++ API Documentation

The native C++ API reference is generated from the project's documented headers and source files using [Doxygen](https://www.doxygen.nl/). [Graphviz](https://graphviz.org/) is used to generate supported dependency and class diagrams.

## Prerequisites

On Ubuntu or WSL, install the documentation tools:

```bash
sudo apt update
sudo apt install doxygen graphviz
```

The C++ source and header files, `Doxyfile` and Doxygen main-page Markdown file must be present in the repository.

## Generate the C++ Reference

From the repository root, run:

```bash
doxygen Doxyfile
```

The generated HTML documentation is written to:

```text
doxygen/html/
```

To open the standalone reference in a browser under WSL, use:

```bash
explorer.exe doxygen/html/index.html
```

Alternatively, open `doxygen/html/index.html` with a browser on your system.

## Include the Reference in the Documentation Site

The published documentation combines the MkDocs site with the generated Doxygen output. From the repository root, build MkDocs, generate Doxygen, and copy the Doxygen files into the MkDocs output directory:

```bash
uv run mkdocs build
doxygen Doxyfile
mkdir -p site/cpp-api
cp -a doxygen/html/. site/cpp-api/
```

The combined local site can then be served with:

```bash
python -m http.server 8000 --directory site
```

Open `http://localhost:8000/` and use the C++ API link from the documentation site. The generated reference is available under `cpp-api/` within the site.

## Regenerating and Version Control

Regenerate the Doxygen output whenever documented C++ headers, source files or the Doxyfile change. Rebuild MkDocs as well when the surrounding documentation changes.

Generated HTML in `doxygen/html/` and the combined `site/` output are build artefacts and should not normally be committed. The `Doxyfile`, Doxygen main-page source and documented C++ files are maintained in the repository so the reference can be regenerated.
