import pytest

from semverlite import compare, newest


def test_numbers_compare_as_numbers_not_text():
    assert compare("1.2.3", "1.2.3") == 0
    assert compare("1.10.0", "1.9.0") == 1
    assert compare("2.0.0", "10.0.0") == -1
    assert compare("1.0.10", "1.0.9") == 1


def test_a_prerelease_is_lower_than_its_release():
    assert compare("1.0.0-alpha", "1.0.0") == -1
    assert compare("1.0.0", "1.0.0-rc.1") == 1


def test_the_semver_precedence_chain():
    chain = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
             "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    for i, low in enumerate(chain):
        for high in chain[i + 1:]:
            assert compare(low, high) == -1, (low, high)
            assert compare(high, low) == 1, (high, low)


def test_numeric_identifiers_are_lower_than_alphanumeric_ones():
    assert compare("1.0.0-1", "1.0.0-a") == -1
    assert compare("1.0.0-999", "1.0.0-a") == -1
    assert compare("1.0.0-a", "1.0.0-1") == 1


def test_alphanumeric_identifiers_compare_in_ascii_order():
    assert compare("1.0.0-Beta", "1.0.0-alpha") == -1  # uppercase sorts before lowercase
    assert compare("1.0.0-a-b", "1.0.0-a") == 1
    assert compare("1.0.0-rc1", "1.0.0-rc2") == -1
    assert compare("1.0.0-x.7", "1.0.0-x.7.z") == -1  # fewer identifiers is lower when all before are equal


def test_build_metadata_is_ignored():
    assert compare("1.0.0+build.1", "1.0.0+build.2") == 0
    assert compare("1.0.0+a", "1.0.0") == 0
    assert compare("1.0.0-rc.1+x", "1.0.0-rc.1+y") == 0
    assert compare("1.0.1+a", "1.0.0+z") == 1


def test_invalid_versions_raise_value_error():
    bad = ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "1.2.3-", "1.2.3-01",
           "1.2.3-a..b", "1.2.3-a.", "1.2.3+", "1.2.3+a..b", "1.2.3-a_b", "v1.2.3", "1.2.-3", "a.b.c", " 1.2.3"]
    for text in bad:
        with pytest.raises(ValueError):
            compare(text, "1.0.0")
        with pytest.raises(ValueError):
            compare("1.0.0", text)


def test_zero_is_a_valid_number_and_leading_zeros_in_alphanumerics_are_fine():
    assert compare("0.0.0", "0.0.1") == -1
    assert compare("1.0.0-0", "1.0.0-0.0") == -1
    assert compare("1.0.0-0a", "1.0.0-0b") == -1
    assert compare("1.0.0-a.0", "1.0.0-a.1") == -1


def test_newest_picks_the_highest_and_keeps_the_original_text():
    assert newest(["1.0.0", "1.0.0-rc.1", "1.2.0-alpha", "1.1.9+b"]) == "1.2.0-alpha"
    assert newest(["2.0.0+a", "2.0.0+b"]) == "2.0.0+a"  # equal precedence: the first one wins
    assert newest(["1.0.0"]) == "1.0.0"
    with pytest.raises(ValueError):
        newest([])
    with pytest.raises(ValueError):
        newest(["1.0.0", "nope"])
