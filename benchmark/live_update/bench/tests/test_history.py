import unittest

from history import safe, transplant
from history_score import check_transition


class BuildHistory(unittest.TestCase):
    def test_exact_change_new_file_and_deletion(self):
        self.assertEqual(transplant(None, b"a", None), (b"a", "exact"))
        self.assertEqual(transplant(b"a", None, b"a"), (None, "exact"))

    def test_native_context_and_release_changes_both_survive(self):
        source = b"start\na\nb\nc\nd\ne\nf\nend\n"
        changed = source.replace(b"d\n", b"next\n")
        base = b"extra\n" + source
        result, method = transplant(source, changed, base)
        self.assertEqual(method, "context")
        self.assertEqual(result, b"extra\n" + changed)
        self.assertEqual(transplant(changed, source, result)[0], base)

    def test_ambiguous_and_missing_context_are_rejected(self):
        for local in (b"a\na\n", b"z\n", b"b\n"):
            with self.assertRaises(ValueError):
                transplant(b"a\n", b"b\n", local)

    def test_forbid_traversal(self):
        for path in ["python/sglang/../other", "/etc/profile", "other/x.py"]:
            with self.assertRaises(ValueError):
                safe(path)

    def test_unchanged_or_absent_condition_cannot_pass(self):
        prior = {"assertions": {"4": {"present": True, "value": 0}}}
        target = {"assertions": {"4": {"present": True, "value": 4}}}
        checks = {"checks": {"4": {"expected": 4, "previous": 0}}}
        check_transition(checks, "4", prior, target)
        for rules, prev in [(checks, target), ({"checks": {}}, prior)]:
            with self.assertRaises(ValueError):
                check_transition(rules, "4", prev, target)
