import pytest

from inilite import parse


def test_sections_and_pairs():
    text = "[a]\nx = 1\ny=2\n[b]\nz = three\n"
    assert parse(text) == {"a": {"x": "1", "y": "2"}, "b": {"z": "three"}}


def test_keys_before_any_section_go_in_the_empty_section():
    assert parse("top = 1\n[s]\nk = v\n") == {"": {"top": "1"}, "s": {"k": "v"}}
    assert parse("") == {}
    assert parse("\n   \n") == {}


def test_whitespace_around_keys_values_and_section_names_is_stripped():
    assert parse("  [ spaced ]  \n  key   =   some value  \n") == {"spaced": {"key": "some value"}}
    assert parse("[s]\nk =\n") == {"s": {"k": ""}}


def test_the_first_equals_sign_splits_so_values_may_contain_more():
    assert parse("[s]\nurl = http://x/?a=1&b=2\n") == {"s": {"url": "http://x/?a=1&b=2"}}


def test_comment_lines_start_with_semicolon_or_hash():
    text = "; top\n# also\n[s]\n  ; indented comment\nk = v\n# end\n"
    assert parse(text) == {"s": {"k": "v"}}


def test_inline_comments_need_whitespace_before_the_marker():
    text = "[s]\na = 1 ; one\nb = 2 # two\nc = x#y\nd = x;y\ne = 3;\n"
    assert parse(text) == {"s": {"a": "1", "b": "2", "c": "x#y", "d": "x;y", "e": "3;"}}


def test_quoted_values_keep_spaces_comment_markers_and_unescape_two_sequences():
    text = '[s]\na = "  padded  "\nb = "x ; not a comment"\nc = "say \\"hi\\""\nd = "back\\\\slash"\ne = "q" ; real comment\n'
    assert parse(text) == {"s": {"a": "  padded  ", "b": "x ; not a comment", "c": 'say "hi"',
                                 "d": "back\\slash", "e": "q"}}


def test_a_quote_in_the_middle_of_a_value_is_ordinary_text():
    assert parse('[s]\na = say "hi"\nb = it\'s\n') == {"s": {"a": 'say "hi"', "b": "it's"}}


def test_indented_lines_continue_the_previous_value():
    text = "[s]\nlong = first\n   second\n\t third\nnext = 1\n"
    assert parse(text) == {"s": {"long": "first second third", "next": "1"}}


def test_a_continuation_after_a_comment_or_blank_line_is_still_an_error_or_comment():
    assert parse("[s]\nk = v\n; note\n   more\n") == {"s": {"k": "v more"}}
    with pytest.raises(ValueError):
        parse("[s]\nk = v\n\n   stray\n")


def test_later_duplicates_win_and_repeated_sections_merge():
    text = "[s]\na = 1\n[t]\nb = 2\n[s]\na = 3\nc = 4\n"
    assert parse(text) == {"s": {"a": "3", "c": "4"}, "t": {"b": "2"}}


def test_errors_name_the_line_number():
    for text, line in [("[s]\nnot a pair\n", 2), ("[s]\n= v\n", 2), ("[s\nk = v\n", 1),
                       ("k = v\n[]\n", 2), ("\n\n  = x\n", 3), ("[s]\nk = \"open\n", 2)]:
        with pytest.raises(ValueError) as err:
            parse(text)
        assert f"line {line}" in str(err.value), (text, str(err.value))


def test_windows_line_endings_are_accepted():
    assert parse("[s]\r\nk = v\r\n; c\r\n") == {"s": {"k": "v"}}


def test_text_after_a_closing_quote_is_an_error():
    with pytest.raises(ValueError) as err:
        parse('[s]\nk = "a" b\n')
    assert "line 2" in str(err.value)
