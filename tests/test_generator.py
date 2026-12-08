import os
import unittest

from ai_generator import QuizReviewError, generate_questions
from quiz_engine import MULTIPLE_CHOICE


@unittest.skipUnless(
    __name__ == "__main__" or os.getenv("FUZZYQUIZ_LIVE_TESTS") == "1",
    "Requires a running Ollama model",
)
class LiveGeneratorTests(unittest.TestCase):
    def test_generates_five_multiple_choice_questions(self):
        settings = ("Python Programming", "Easy", 5)
        try:
            questions = generate_questions(*settings, question_type=MULTIPLE_CHOICE)
        except QuizReviewError as error:
            questions = generate_questions(*settings, question_type=MULTIPLE_CHOICE, review_feedback=str(error))
        self.assertEqual(len(questions), 5)
        for question in questions:
            self.assertEqual(question["type"], MULTIPLE_CHOICE)
            self.assertEqual(len(question["options"]), 4)


if __name__ == "__main__":
    unittest.main()
