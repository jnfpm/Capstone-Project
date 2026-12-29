"""The assistant's feature definitions stay in step with the pipeline that builds the features."""

import ast
import unittest
from pathlib import Path

from clear.feature_definitions import FEATURE_DEFINITIONS, GENERATOR_NOTE, reason_definitions

PREPROCESSING = Path(__file__).resolve().parents[2] / "modelling" / "pipeline" / "02_PREPROCESSING.py"


def _pipeline_dictionary_keys():
    """DICTIONARY's keys, read without running the pipeline script."""
    tree = ast.parse(PREPROCESSING.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DICTIONARY" for target in node.targets
        ):
            return {key.value for key in node.value.keys}
    raise AssertionError("DICTIONARY not found in 02_PREPROCESSING.py")


class FeatureDefinitionTests(unittest.TestCase):
    def test_every_pipeline_feature_has_a_definition_and_no_other(self):
        self.assertEqual(set(FEATURE_DEFINITIONS), _pipeline_dictionary_keys())

    def test_generator_features_say_so(self):
        for name in ("conversion_before", "payment_format", "snd_new_format_48h"):
            self.assertIn(GENERATOR_NOTE, FEATURE_DEFINITIONS[name])

    def test_definitions_of_the_features_the_reasons_name_in_order(self):
        reasons = ["payment_format=ACH (+5.60)", "pair_prev_48h=0 (+2.29)",
                   "conversion_before=1 (+2.09)"]

        self.assertEqual(list(reason_definitions(reasons)),
                         ["payment_format", "pair_prev_48h", "conversion_before"])

    def test_one_text_with_several_reasons_and_unknown_names(self):
        found = reason_definitions(["cross_border=1 (+0.4), made_up=3 (+0.1), cross_border=1"])

        self.assertEqual(list(found), ["cross_border"])


if __name__ == "__main__":
    unittest.main()
