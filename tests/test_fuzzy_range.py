import math
import unittest

from fuzzy_engine import explain_difficulty, recommend_difficulty


class FuzzyRangeTests(unittest.TestCase):
    def test_recommendation_matches_explanation_on_input_grid(self):
        for accuracy in range(0, 101, 5):
            for seconds in range(0, 61, 5):
                with self.subTest(accuracy=accuracy, seconds=seconds):
                    result = recommend_difficulty(accuracy, seconds)
                    explanation = explain_difficulty(accuracy, seconds)
                    self.assertIn(result["difficulty"], ("Easy", "Medium", "Hard"))
                    self.assertEqual(result["difficulty"], explanation["band"])
                    score = explanation["defuzzified"]
                    self.assertTrue(math.isfinite(score) and 0 <= score <= 100)
                    self.assertEqual(result["fuzzy_score"], round(score, 2))


if __name__ == "__main__":
    unittest.main()
