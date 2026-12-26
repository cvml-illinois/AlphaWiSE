"""Names that `make deadcode` reports as unused and that stay on purpose.

vulture reads this file like the rest of the code, so every name below counts as used. The lines
are bare names because nothing imports or runs this file, and ruff skips it. A new finding of
`make deadcode` is settled in the change that causes it. Either the code is deleted or a line
with the reason is added here. When the code behind a line is deleted, its line goes too.
"""

# Not dead code. Python calls these two module hooks itself, so no line of the package names them.
__getattr__  # alphawise/data/__init__.py
__dir__  # alphawise/data/__init__.py

# Not dead code. Toy modules in the tests set these attributes, and the code under test reaches them
# through `getattr`, by walking the module tree, or by parameter name.
_.c_proj  # tests/library/test_train.py
_.attn  # tests/library/test_train.py
_.token_embedding  # tests/library/test_wrappers.py and tests/support.py
