import unittest

from fuzzy_engine import recommend_difficulty
from quiz_engine import evaluate_quiz


class QuizIntegrationTests(unittest.TestCase):
    def test_accuracy_and_time_drive_difficulty_after_grading(self):
        questions = [
            {"type": "true_false", "question": f"Statement {index}",
             "answer": True, "explanation": "Sample explanation."}
            for index in range(5)
        ]
        result = evaluate_quiz(questions, [True, False, True, True, True], [5] * 5)
        self.assertEqual((result["score"], result["accuracy"], result["average_time"]), (4, 80, 5))
        recommendation = recommend_difficulty(result["accuracy"], result["average_time"])
        self.assertEqual(recommendation["difficulty"], "Hard")


if __name__ == "__main__":
    unittest.main()
