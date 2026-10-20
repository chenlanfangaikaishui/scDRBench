# English-language source provenance

On 2026-10-18, Chinese text in the public source repository was translated to English.
This covers the plotting module's introductory figure table, two sampling comments,
simulation-script comments and two bilingual labels in the CellVGAE fix document.
There were no Chinese repository-relative file or directory names to rename.

No algorithm, numeric parameter, configuration key, dataset identifier or reference
label was translated or changed. The CLI still defaults to seven methods, while the
low-level run_benchmark API defaults to eight. The README documents these separately.

Comment and docstring edits change source bytes and SHA-256 values. The
[translation manifest](source_translation_manifest.csv) records original and published
hashes for the three affected source files. The [R source inventory](data_script_inventory.csv)
records both original and published hashes. Python AST comparison excludes the module
docstring; the executable AST is identical. R sources are compared as parsed expressions
with source comments omitted. These checks establish expression preservation, not a
new full-model training or paper-result reproduction.

Exact pre-translation source files and changed documentation are retained under the
English-translation snapshot in the external maintainer archive. Historical run hashes
refer to the archived pre-translation sources; current published file hashes are listed
in release_manifest.csv. See [archived audit materials](release_audit_archive.md).
