# Backend dispatch

Internal backend selection, availability checks, dispatch and native-function lookup. This module supports the public backend configuration; names beginning with an underscore are implementation details.

This page is generated from the implementation through **mkdocstrings**. The displayed signatures and annotations are taken from the Python source. Where a callable has a docstring, its description and documented parameter/return information are shown here.

## Complete module reference

The listing includes public members and single-underscore implementation helpers so that the source-level inventory is inspectable. Double-underscore Python protocol methods are omitted from the listing unless they are part of a displayed class.

::: montecarlo._backend
    options:
      members: true
      filters:
        - "!^__"
      show_if_no_docstring: true
      show_root_heading: false
      show_root_toc_entry: false
      show_source: false
      show_signature: true
      show_signature_annotations: true
      members_order: source
      docstring_style: google
      inherited_members: false

## Usage notes

- Prefer the documented public names exported by `montecarlo` or the relevant subpackage.
- Names beginning with `_` are internal implementation details and are not a compatibility promise.
- Check the parameter and return documentation for the exact accepted shapes, defaults and result structure; do not infer these from an example alone.
