"""Reference semantics: value identity, equality, predicates."""

from vecstore import values
from vecstore.predicate import ColumnRef, Predicate, derive_rule, evaluate


def test_type_strict_identity():
    assert values.values_equal(1, 1)
    assert not values.values_equal(True, 1)
    assert not values.values_equal(1, 1.0)
    assert not values.values_equal("1", 1)
    assert not values.values_equal(0, False)


def test_null_never_matches():
    assert not values.values_equal(None, None)
    assert not values.values_equal(None, 0)


def test_nan_never_matches():
    assert not values.values_equal(float("nan"), float("nan"))


def test_hash_is_deterministic_and_type_tagged():
    assert values.hash64("abc") == values.hash64("abc")
    assert values.hash64(1) != values.hash64("1")
    assert values.hash64(True) != values.hash64(1)
    assert values.hash64(1) != values.hash64(1.0)


def test_predicate_ops():
    assert evaluate(Predicate("c", "eq", 3), 3)
    assert not evaluate(Predicate("c", "eq", 3), 4)
    assert evaluate(Predicate("c", "lt", 3), 2)
    assert evaluate(Predicate("c", "in", {1, 2}), 2)
    assert evaluate(Predicate("c", "not_in", {1, 2}), 3)
    assert evaluate(Predicate("c", "is_null"), None)
    assert not evaluate(Predicate("c", "is_null"), 0)
    assert evaluate(Predicate("c", "is_not_null"), 0)


def test_array_predicates():
    assert evaluate(Predicate("c", "contains", ["a", "b"]), ["b", "z"])
    assert not evaluate(Predicate("c", "contains", ["a"]), ["z"])
    assert evaluate(Predicate("c", "contained_by", ["a", "b"]), ["a"])
    assert not evaluate(Predicate("c", "contained_by", ["a"]), ["a", "z"])
    # empty array is vacuously contained_by
    assert evaluate(Predicate("c", "contained_by", ["a"]), [])
    # nulls inside arrays are ignored for element tests
    assert evaluate(Predicate("c", "contains", ["a"]), [None, "a"])


def test_null_array_matches_nothing():
    assert not evaluate(Predicate("c", "contains", ["a"]), None)
    assert not evaluate(Predicate("c", "contained_by", ["a"]), None)


def test_derive_rule_scalar_in():
    rule = derive_rule(Predicate("c", "in", {1, 2, 3}), "int")
    assert rule is not None
    assert rule.mode == "scalar"
    assert rule.members == frozenset({1, 2, 3})


def test_derive_rule_contains_elements():
    rule = derive_rule(Predicate("c", "contains", ["a", "b"]), "object")
    assert rule.mode == "element"
    assert rule.members == frozenset({"a", "b"})


def test_derive_rule_contained_by():
    rule = derive_rule(Predicate("c", "contained_by", ["a"]), "object")
    assert rule.mode == "all_elements"


def test_ordering_not_reducible():
    assert derive_rule(Predicate("c", "lt", 5), "int") is None
    assert derive_rule(Predicate("c", "ge", 0.5), "float") is None


def test_bool_ordering_reducible():
    rule = derive_rule(Predicate("c", "ge", True), "bool")
    assert rule.members == frozenset({True})


def test_nonliteral_operand_not_reducible():
    rule = derive_rule(Predicate("c", "in", ColumnRef("other")), "int")
    assert rule is None


def test_rule_ignores_nulls_in_operand():
    rule = derive_rule(Predicate("c", "in", {1, None}), "int")
    assert rule.members == frozenset({1})
