# line_cleanup_kernel.pyx - per-character loops of the DCLM line cleanup, in C
# cython: language_level=3, boundscheck=False, wraparound=False
"""Cython kernel for the hot per-character work in line_cleanup.py.

Each function reproduces a Python expression exactly, so line_cleanup.py keeps
DCLM parity (pinned by the golden test):

- ``line_char_stats``: for every line, ``sum(map(str.isupper, line))``,
  ``sum(map(str.isdigit, line))`` and ``len(line.split())``, in ONE pass over
  the characters. ``Py_UCS4.isupper/isdigit/isspace`` compile to
  ``Py_UNICODE_ISUPPER/ISDIGIT/ISSPACE``, the same C functions ``str`` uses for
  one character, and ``str.split()`` splits on ``Py_UNICODE_ISSPACE`` runs.
- ``line_word_count``: ``len(line.split())`` for one line.
- ``fasttext_word_count``: DCLM's ``split_words(model="fasttext",
  ignore_punctuation=True)`` count, i.e. ``sum(token[0].isalnum() for token in
  fasttext.FastText.tokenize(text))``. fastText's tokenizer splits on the seven
  ASCII characters below (its Dictionary::readWord); the ``</s>`` tokens it
  emits for newlines start with ``<`` and are never counted, so they need no
  special case. No fastText call, no token strings.
"""


cdef inline bint _is_fasttext_separator(Py_UCS4 code_point):
    # fastText Dictionary::readWord separators: ' ', '\n', '\r', '\t', '\v', '\f', '\0'
    return (
        code_point == u' ' or code_point == u'\n' or code_point == u'\r' or code_point == u'\t'
        or code_point == u'\x0b' or code_point == u'\x0c' or code_point == u'\x00'
    )


def line_char_stats(lines_in_doc: list[str]) -> tuple[list[int], list[int], list[int]]:
    """
    This is called per doc.
    Per line: (uppercase count, digit count, str.split() word count), as three lists.
    """
    cdef Py_ssize_t line_count = len(lines_in_doc)
    cdef list upper_counts = [0] * line_count
    cdef list digit_counts = [0] * line_count
    cdef list word_counts = [0] * line_count
    cdef Py_ssize_t i
    cdef Py_ssize_t upper_count, digit_count, word_count
    cdef bint in_word # bint means boolean int, 0 or 1
    cdef Py_UCS4 code_point
    cdef str line
    for i in range(line_count):
        line = lines_in_doc[i]
        upper_count = 0
        digit_count = 0
        word_count = 0
        in_word = False
        for code_point in line:
            if code_point.isupper():
                upper_count += 1
            if code_point.isdigit():
                digit_count += 1
            if code_point.isspace():
                in_word = False
            elif not in_word:
                in_word = True
                word_count += 1
        upper_counts[i] = upper_count
        digit_counts[i] = digit_count
        word_counts[i] = word_count
    return upper_counts, digit_counts, word_counts


cdef inline Py_ssize_t _split_word_count(str line):
    """
    replaces python's len(line.split())
    """
    cdef Py_ssize_t word_count = 0
    cdef bint in_word = False
    cdef Py_UCS4 code_point
    for code_point in line:
        if code_point.isspace():
            in_word = False
        elif not in_word:
            in_word = True
            word_count += 1
    return word_count


def line_word_count(str line) -> int:
    """
    _split_word_count is cdef inline, so it's C-only,
    but Python can't call it. This is the python wrapper.
    """
    return _split_word_count(line)


def fasttext_word_count(text: str) -> int:
    """
    Count tokens (fastText tokenizer) whose first character is a letter or digit.
    We don't tokenize, we check char by char using unicode code_point for performance.
    Because of this, each char in in on of 3 cases.
    - if it's space => prep is_token_start = True
    - if it's first char, check isalnum
    - rest of char in a word, do nothing.
    """
    cdef Py_ssize_t word_count = 0
    cdef bint is_token_start = True
    cdef Py_UCS4 code_point # unicode for one char ex) 'a' = 97
    for code_point in text:
        if _is_fasttext_separator(code_point):
            is_token_start = True
        elif is_token_start:
            if code_point.isalnum():
                word_count += 1
            is_token_start = False
    return word_count
