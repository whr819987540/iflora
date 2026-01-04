import os
import sys
sys.path.insert(0, os.path.abspath('../../src'))

project = u'transformers'
copyright = u'2020, huggingface'
author = u'huggingface'

version = u''

release = u'3.5.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.coverage',
    'sphinx.ext.napoleon',
    'recommonmark',
    'sphinx.ext.viewcode',
    'sphinx_markdown_tables',
    'sphinx_copybutton'
]

templates_path = ['_templates']

source_suffix = ['.rst', '.md']

master_doc = 'index'

language = None

exclude_patterns = [u'_build', 'Thumbs.db', '.DS_Store']

pygments_style = None

copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = 'sphinx_rtd_theme'

html_theme_options = {
    'analytics_id': 'UA-83738774-2'
}

html_static_path = ['_static']

html_favicon = 'favicon.ico'

htmlhelp_basename = 'transformersdoc'

latex_elements = {

}

latex_documents = [
    (master_doc, 'transformers.tex', u'transformers Documentation',
     u'huggingface', 'manual'),
]

man_pages = [
    (master_doc, 'transformers', u'transformers Documentation',
     [author], 1)
]

texinfo_documents = [
    (master_doc, 'transformers', u'transformers Documentation',
     author, 'transformers', 'One line description of project.',
     'Miscellaneous'),
]

epub_title = project

epub_exclude_files = ['search.html']

def setup(app):
    app.add_css_file('css/huggingface.css')
    app.add_css_file('css/code-snippets.css')
    app.add_js_file('js/custom.js')
