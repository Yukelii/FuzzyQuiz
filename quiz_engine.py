import re
import unicodedata


# ---------------------------------------
# 1. QUESTION TYPES
# ---------------------------------------

MULTIPLE_CHOICE = "multiple_choice"
TRUE_OR_FALSE = "true_false"
MATCHING = "matching"
IDENTIFICATION = "identification"
MIXED = "mixed"

TYPE_LABELS = {
    MULTIPLE_CHOICE: "Multiple Choice",
    TRUE_OR_FALSE: "True or False",
    MATCHING: "Matching Type",
    IDENTIFICATION: "Identification",
    MIXED: "Mixed (all four types)",
}

# The four real question types, in the order they appear in a mixed quiz.
ALL_TYPES = [
    MULTIPLE_CHOICE,
    TRUE_OR_FALSE,
    MATCHING,
    IDENTIFICATION,
]

# Type names the AI might write instead of the exact key.
TYPE_ALIASES = {
    "multiple_choice": MULTIPLE_CHOICE,
    "multiple choice": MULTIPLE_CHOICE,
    "multiple-choice": MULTIPLE_CHOICE,
    "mc": MULTIPLE_CHOICE,
    "true_false": TRUE_OR_FALSE,
    "true false": TRUE_OR_FALSE,
    "true or false": TRUE_OR_FALSE,
    "true/false": TRUE_OR_FALSE,
    "true_or_false": TRUE_OR_FALSE,
    "tf": TRUE_OR_FALSE,
    "matching": MATCHING,
    "matching type": MATCHING,
    "matching_type": MATCHING,
    "match": MATCHING,
    "identification": IDENTIFICATION,
    "id": IDENTIFICATION,
    "fill in the blank": IDENTIFICATION,
}


def label_for_type(question_type):
    """Readable name for a question type key."""
    return TYPE_LABELS.get(question_type, TYPE_LABELS[MULTIPLE_CHOICE])


def type_to_key(label):
    """Turn the label shown on screen back into a type key."""
    for key, value in TYPE_LABELS.items():
        if value == label:
            return key
    return MULTIPLE_CHOICE


def type_of(question):
    """
    Question type of one question.

    Questions from before this feature have no "type" field, so the
    type is guessed from the fields that are there.
    """

    raw = question.get("type") if isinstance(question, dict) else None

    if isinstance(raw, str):
        key = TYPE_ALIASES.get(raw.strip().casefold())
        if key:
            return key

    if isinstance(question, dict):
        if "left_items" in question or "pairs" in question:
            return MATCHING
        if isinstance(question.get("options"), list):
            return MULTIPLE_CHOICE
        if type(question.get("answer")) is bool:
            return TRUE_OR_FALSE
        if isinstance(question.get("answer"), str):
            return IDENTIFICATION

    return MULTIPLE_CHOICE


def matching_columns(question):
    """
    Left items, the display order of the right choices, and the index
    of the correct choice for each left item.
    """

    left_items = question.get("left_items")
    right_options = question.get("right_options")
    key = question.get("answer")

    if isinstance(left_items, list) and isinstance(right_options, list):
        return list(left_items), list(right_options), list(key or [])

    # Unprepared "pairs" shape: the right choices line up in order.
    pairs = question.get("pairs") or []

    lefts = [pair.get("left") for pair in pairs]
    rights = [pair.get("right") for pair in pairs]

    return lefts, rights, list(range(len(lefts)))


# ---------------------------------------
# 2. TEXT COMPARISON HELPERS
# ---------------------------------------

LEADING_ARTICLES = {"a", "an", "the"}


def normalize_text(value):
    """
    Normalize case and spacing while preserving symbols inside answers.
    Allow a trailing period and a leading English article.
    """

    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.strip().rstrip(".")
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split(" ")

    if len(words) > 1 and words[0] in LEADING_ARTICLES:
        words = words[1:]

    return " ".join(words)


def describe_answer(question, value):
    """
    Human-readable lines describing one answer (student or correct).
    Returns a list so a matching answer can show one line per pair.
    """

    question_type = type_of(question)

    if value is None:
        return ["Skipped"]

    if question_type == MULTIPLE_CHOICE:
        options = question.get("options") or []
        letter = chr(65 + value)
        if 0 <= value < len(options):
            return [f"{letter}. {options[value]}"]
        return [f"{letter}"]

    if question_type == TRUE_OR_FALSE:
        return ["True" if value else "False"]

    if question_type == MATCHING:
        left_items, right_options, _ = matching_columns(question)

        lines = []
        for i, chosen in enumerate(value):
            left = left_items[i] if i < len(left_items) else "?"

            if chosen is None:
                lines.append(f"{i + 1}. {left} - no answer")
            else:
                letter = chr(65 + chosen)
                right = right_options[chosen] if chosen < len(right_options) else "?"
                lines.append(f"{i + 1}. {left} - {letter}. {right}")

        return lines or ["Skipped"]

    return [str(value)]


# ---------------------------------------
# 3. ANSWER CHECKING PER TYPE
# ---------------------------------------

def check_multiple_choice(question, student_answer):
    """Correct index of a multiple-choice question. Returns (is_correct, 1)."""

    correct_answer = question["answer"]

    if type(correct_answer) is not int or correct_answer not in range(4):
        raise ValueError("Invalid correct answer index.")

    if (
        student_answer is not None
        and (
            type(student_answer) is not int
            or student_answer not in range(4)
        )
    ):
        raise ValueError("Invalid student answer.")

    is_correct = student_answer == correct_answer
    return is_correct, int(is_correct)


def check_true_or_false(question, student_answer):
    """True/False answer. Returns (is_correct, 1)."""

    correct_answer = question["answer"]

    if type(correct_answer) is not bool:
        raise ValueError("Invalid True/False answer key.")

    if student_answer is not None and type(student_answer) is not bool:
        raise ValueError("Invalid student answer.")

    is_correct = student_answer is correct_answer
    return is_correct, int(is_correct)


def check_matching(question, student_answer):
    """
    Award one point when every pair is correct.
    """

    left_items, right_options, correct_answer = matching_columns(question)

    total = len(left_items)

    if total == 0:
        raise ValueError("Matching question has no pairs.")

    if len(right_options) != total:
        raise ValueError("Matching choices do not match the pairs.")

    if (
        not isinstance(correct_answer, list)
        or len(correct_answer) != total
    ):
        raise ValueError("Invalid matching answer key.")

    for item in correct_answer:
        if type(item) is not int or item not in range(total):
            raise ValueError("Invalid matching answer key.")

    if len(set(correct_answer)) != total:
        raise ValueError("Matching answer key repeats a choice.")

    if student_answer is None:
        return False, 0

    if (
        not isinstance(student_answer, list)
        or len(student_answer) != total
    ):
        raise ValueError("Invalid student answer.")

    earned = 0

    for chosen, correct in zip(student_answer, correct_answer):

        if chosen is None:
            continue

        if type(chosen) is not int or chosen not in range(total):
            raise ValueError("Invalid student answer.")

        if chosen == correct:
            earned += 1

    is_correct = earned == total
    return is_correct, int(is_correct)


def check_identification(question, student_answer):
    """Written answer. Returns (is_correct, 1)."""

    correct_answer = question["answer"]

    if not isinstance(correct_answer, str) or not correct_answer.strip():
        raise ValueError("Invalid identification answer key.")

    accepted = question.get("accepted_answers") or []

    if not isinstance(accepted, list):
        raise ValueError("Invalid identification answer key.")

    accepted_keys = {normalize_text(correct_answer)}

    for extra in accepted:
        if isinstance(extra, str) and extra.strip():
            accepted_keys.add(normalize_text(extra))

    if student_answer is None:
        return False, 0

    if not isinstance(student_answer, str):
        raise ValueError("Invalid student answer.")

    if not student_answer.strip():
        return False, 0

    normalized_answer = normalize_text(student_answer)
    is_correct = bool(normalized_answer) and normalized_answer in accepted_keys
    return is_correct, int(is_correct)


CHECKERS = {
    MULTIPLE_CHOICE: check_multiple_choice,
    TRUE_OR_FALSE: check_true_or_false,
    MATCHING: check_matching,
    IDENTIFICATION: check_identification,
}


# ---------------------------------------
# 4. EVALUATE A COMPLETED QUIZ
# ---------------------------------------

def evaluate_quiz(questions, answers, response_times):
    """
    Evaluate a completed quiz of any question type.

    questions: List of generated questions
    answers: One answer per question (int, bool, list or text)
    response_times: List of seconds per question

    Each question is worth one point. Matching requires all pairs to be correct.
    """

    if not questions:
        raise ValueError("Quiz must contain questions.")

    if len(questions) != len(answers):
        raise ValueError(
            "Number of answers does not match questions."
        )

    if len(questions) != len(response_times):
        raise ValueError(
            "Number of response times does not match questions."
        )

    scored_points = 0
    answer_review = []

    for i, question in enumerate(questions):

        student_answer = answers[i]
        time_taken = response_times[i]

        if (
            not isinstance(time_taken, (int, float))
            or isinstance(time_taken, bool)
            or not 0 <= time_taken < float("inf")
        ):
            raise ValueError("Invalid response time.")

        question_type = type_of(question)
        checker = CHECKERS[question_type]

        is_correct, earned = checker(question, student_answer)
        scored_points += earned

        answer_review.append({
            "question": question["question"],
            "type": question_type,
            "student_answer": student_answer,
            "correct_answer": (
                matching_columns(question)[2] if question_type == MATCHING
                else question["answer"]
            ),
            "is_correct": is_correct,
            "points": earned,
            "max_points": 1,
            "time_taken": round(time_taken, 2),
            "explanation": question["explanation"]
        })

    question_count = len(questions)

    accuracy = (
        scored_points / question_count
    ) * 100

    average_time = (
        sum(response_times) / question_count
    )

    return {
        "score": scored_points,
        "total_questions": question_count,
        "question_count": question_count,
        "accuracy": round(accuracy, 2),
        "average_time": round(average_time, 2),
        "answer_review": answer_review
    }
