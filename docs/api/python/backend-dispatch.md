# Backend dispatch

The backend module controls selection between the Python implementation and the optional compiled C++ extension.

::: montecarlo._backend
    options:
      members: true
      filters:
        - "!^__"
      show_if_no_docstring: true
      show_root_heading: false
      show_source: false
      show_signature: true
      show_signature_annotations: true
      members_order: source
      docstring_style: google

Names beginning with an underscore are internal. The supported user-facing configuration is described in [Backend Design](../../backend.md).
