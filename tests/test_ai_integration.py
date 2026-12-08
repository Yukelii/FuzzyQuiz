import os
import unittest

from ai_generator import QuizReviewError, generate_questions
from fuzzy_engine import recommend_difficulty
from quiz_engine import ALL_TYPES, evaluate_quiz


@unittest.skipUnless(
    __name__ == "__main__" or os.getenv("FUZZYQUIZ_LIVE_TESTS") == "1",
    "Requires a running Ollama model",
)
class LiveQuizIntegrationTests(unittest.TestCase):
    def test_generates_and_grades_a_mixed_quiz(self):
        settings = ("Python", "Easy", 5)
        try:
            questions = generate_questions(*settings, topic_focus="loops")
        except QuizReviewError as error:
            questions = generate_questions(*settings, topic_focus="loops", review_feedback=str(error))

        self.assertEqual([question["type"] for question in questions], ALL_TYPES + ALL_TYPES[:1])
        result = evaluate_quiz(questions, [question["answer"] for question in questions], [15] * 5)
        self.assertEqual((result["score"], result["total_questions"]), (5, 5))
        self.assertEqual(recommend_difficulty(result["accuracy"], result["average_time"])["difficulty"], "Hard")


if __name__ == "__main__":
    unittest.main()
