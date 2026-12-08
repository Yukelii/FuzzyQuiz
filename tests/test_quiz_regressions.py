"""Offline regressions for mixed generation and scoring."""

import asyncio
import json
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from ai_generator import (
    InvalidTopicError,
    QuizReviewError,
    _read_json,
    _shuffle_matching_choices,
    generate_questions,
    validate_question_shape,
    validate_topic,
)
from fuzzy_engine import explain_difficulty
from quiz_engine import evaluate_quiz


def question(kind, answer, text="Sample question", **fields):
    return dict(type=kind, answer=answer, question=text, explanation="Sample", **fields)


async def ollama_response(data):
    yield SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(data)),
        done_reason="stop",
    )


class QuizRegressionTests(unittest.TestCase):
    def test_matching_is_all_or_nothing_and_keeps_five_question_denominator(self):
        questions = [
            question("multiple_choice", 1, options=["a", "b", "c", "d"]),
            question("true_false", False),
            question("matching", [0, 1, 2, 3, 4],
                     left_items=list("abcde"), right_options=list("vwxyz")),
            question("identification", "C++"),
            question("true_false", True),
        ]
        result = evaluate_quiz(questions, [0, False, [0, 1, 2, 4, 3], "C#", None], [1] * 5)
        self.assertEqual((result["score"], result["total_questions"], result["accuracy"]),
                         (1, 5, 20))
        self.assertEqual(result["answer_review"][2]["points"], 0)
        answers = [1, False, [0, 1, 2, 3, 4], "C++", True]
        perfect = evaluate_quiz(questions, answers, [1] * 5)
        self.assertEqual(perfect["score"], 5)
        self.assertIsInstance(perfect["score"], int)

    def test_mixed_quiz_requires_all_question_types_in_order(self):
        questions = [
            question("multiple_choice", 1, f"Question {index}", options=["a", "b", "c", "d"])
            for index in range(5)
        ]
        with patch("ai_generator._ollama_stream", side_effect=[
            ollama_response({"valid": True}),
            ollama_response({"questions": questions}),
        ]):
            with self.assertRaisesRegex(ValueError, "Question 2 must be true_false"):
                generate_questions("Sample topic", "Easy", 5)

    def test_keyboard_mash_is_rejected_before_ollama(self):
        with patch("ai_generator._ollama_stream") as chat:
            for topic in ("asdfghjkl", "asdasdasd", "????", "aaaaa"):
                with self.subTest(topic=topic), self.assertRaises(InvalidTopicError):
                    generate_questions(topic, "Easy", 5, topic_focus="Python")
            chat.assert_not_called()
        for topic in ("AI", "C++", "QWERTY keyboards", "\u7ec6\u80de\u751f\u7269\u5b66"):
            validate_topic(topic)

    def test_model_can_reject_an_unrecognizable_topic(self):
        with patch("ai_generator._ollama_stream", return_value=ollama_response({"valid": False})) as chat:
            with self.assertRaises(InvalidTopicError):
                generate_questions("blorfinated snazzles", "Easy", 5, topic_focus="Python")
            chat.assert_called_once()
            self.assertNotIn("Python", chat.call_args.kwargs["messages"][1]["content"])

    def test_keyboard_mash_in_focus_blocks_generation_for_valid_topic(self):
        with patch("ai_generator._ollama_stream") as chat:
            with self.assertRaisesRegex(InvalidTopicError, "clear focus"):
                generate_questions("Python", "Easy", 5, topic_focus="asdfghjkl")
            chat.assert_not_called()

    def test_unrecognizable_focus_blocks_generation_after_topic_passes(self):
        with patch("ai_generator._ollama_stream", side_effect=[
            ollama_response({"valid": True}),
            ollama_response({"valid": False}),
        ]) as chat:
            with self.assertRaisesRegex(InvalidTopicError, "focus could not be recognized"):
                generate_questions("Python", "Easy", 5, topic_focus="blorfinated snazzles")
            self.assertEqual(chat.call_count, 2)

    def test_matching_rejects_duplicate_left_items(self):
        matching = question("matching", list(range(5)),
                            left_items=["same"] * 5, right_options=list("abcde"))
        with self.assertRaisesRegex(ValueError, "Duplicate items"):
            validate_question_shape(matching, "matching")

    def test_matching_shuffle_remaps_answers_and_avoids_aligned_pairs(self):
        matching = question("matching", [4, 0, 1, 2, 3],
                            left_items=list("abcde"), right_options=list("vwxyz"))
        expected = [matching["right_options"][index] for index in matching["answer"]]
        with patch("ai_generator.random.shuffle", side_effect=lambda order: order.reverse()):
            _shuffle_matching_choices(matching)
        self.assertEqual([matching["right_options"][index] for index in matching["answer"]], expected)
        aligned = question("matching", list(range(5)), right_options=list("vwxyz"))
        with patch("ai_generator.random.shuffle"):
            _shuffle_matching_choices(aligned)
        self.assertNotEqual(aligned["answer"], list(range(5)))
        self.assertEqual([aligned["right_options"][index] for index in aligned["answer"]], list("vwxyz"))

    def test_content_review_rejects_structurally_valid_but_flawed_questions(self):
        questions = [
            question("multiple_choice", 1, f"Question {index}", options=["a", "b", "c", "d"])
            for index in range(5)
        ]
        with patch("ai_generator._ollama_stream", side_effect=[
            ollama_response({"valid": True}),
            ollama_response({"questions": questions}),
            ollama_response({"issues": [{"question": 1, "reason": "Wrong programming language"}]}),
        ]) as stream:
            with self.assertRaisesRegex(QuizReviewError, "Wrong programming language"):
                generate_questions("Python", "Easy", 5, question_type="multiple_choice")
            self.assertIn("Python", stream.call_args.kwargs["messages"][1]["content"])

    def test_cancel_interrupts_a_stream_that_has_not_yielded(self):
        started, closed, cancel = Event(), Event(), Event()

        async def stalled_stream(**kwargs):
            try:
                started.set()
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

        with patch("ai_generator._ollama_stream", side_effect=stalled_stream), ThreadPoolExecutor() as pool:
            result = pool.submit(_read_json, [], 10, cancel)
            try:
                self.assertTrue(started.wait(2))
            finally:
                cancel.set()
            with self.assertRaises(CancelledError):
                result.result(timeout=2)
            self.assertTrue(closed.is_set())

    def test_fuzzy_explanation_uses_the_inferred_centroid(self):
        steps = explain_difficulty(75, 22)
        self.assertEqual(steps["centroid"], steps["defuzzified"])
