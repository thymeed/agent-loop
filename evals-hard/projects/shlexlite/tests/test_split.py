import pytest

from shlexlite import split


def test_plain_words_and_blank_input():
    assert split("a b  c\td") == ["a", "b", "c", "d"]
    assert split("") == []
    assert split("   \t ") == []


def test_single_quotes_are_literal():
    assert split("'a b' c") == ["a b", "c"]
    assert split(r"'a\b' x") == ["a\\b", "x"]
    assert split("'say \"hi\"'") == ['say "hi"']


def test_double_quotes_keep_spaces_and_only_two_escapes():
    assert split('"a b" c') == ["a b", "c"]
    assert split(r'"say \"hi\""') == ['say "hi"']
    assert split(r'"back\\slash"') == ["back\\slash"]
    assert split(r'"keep \n and \$"') == ["keep \\n and \\$"]


def test_backslash_outside_quotes_makes_the_next_character_literal():
    assert split(r"a\ b c") == ["a b", "c"]
    assert split(r"\'quoted\'") == ["'quoted'"]
    assert split(r"a\\b") == ["a\\b"]


def test_adjacent_pieces_join_into_one_argument():
    assert split('a"b c"d') == ["ab cd"]
    assert split("x'y z'\"w v\"") == ["xy zw v"]
    assert split("pre\\ fix'ed'") == ["pre fixed"]


def test_an_empty_quoted_string_is_an_argument():
    assert split("''") == [""]
    assert split('a "" b') == ["a", "", "b"]
    assert split("a''b") == ["ab"]
    assert split("''''") == [""]


def test_quote_characters_of_the_other_kind_are_ordinary_inside_quotes():
    assert split("\"it's\" 'say \"x\"'") == ["it's", 'say "x"']


def test_unterminated_quotes_and_a_trailing_backslash_raise():
    for bad in ["'abc", '"abc', "a 'b c", 'a "b\\"', "abc\\", '"abc\\']:
        with pytest.raises(ValueError):
            split(bad)


def test_leading_and_trailing_whitespace_is_not_an_argument():
    assert split("  a  ") == ["a"]
    assert split("\ta b\t") == ["a", "b"]
    assert split("' a '") == [" a "]
