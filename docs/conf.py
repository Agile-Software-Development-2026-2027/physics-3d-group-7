"""Sphinx configuration"""

project = "ApKit4D"
copyright = "2026, ApKit4D contributors"
author = "ApKit4D contributors"

extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",  # gives us support for Google style docstrings
    "autoapi.extension",  # automatically generates documentation from docstrings
]

myst_enable_extensions = [
    "alert"  # enables GitHub styled admonitions
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
root_doc = "index"

exclude_patterns = ["_build"]
autoapi_dirs = ["../src"]
autoapi_root = "api"
autoapi_add_toctree_entry = True
autoapi_keep_files = True
autoapi_options = [
    "members",
    "undoc-members",
    "private-members",
    "show-inheritance",
    "special-members",
    "imported-members",
]
napoleon_custom_sections = ["Houses", "Invariants enforced", "RefactorNote", "Signals"]
napoleon_use_ivar = True

html_theme = "shibuya"  # others: https://sphinx-themes.org/
html_title = "ApKit4D documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
