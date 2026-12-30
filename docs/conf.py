# SPDX-License-Identifier: Apache-2.0
"""Settings for the documentation site, which Sphinx builds from the Markdown files here.

    pip install -r docs/requirements.txt
    sphinx-build -W --keep-going docs build-docs
"""

project = "AMPED"
author = "The AMPED authors"
copyright = "The AMPED authors"
html_title = "AMPED"
html_theme = "furo"

extensions = ["myst_parser", "sphinx.ext.mathjax"]
exclude_patterns = ["requirements.txt"]

# $...$ and $$...$$ are equations, as GitHub shows them too.
myst_enable_extensions = ["dollarmath"]

# Headings can be linked to, as in performance.md#parallel-loops.
myst_heading_anchors = 3
