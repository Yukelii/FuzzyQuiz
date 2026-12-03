import json
from ollama import chat

from quiz_engine import (
    ALL_TYPES,
    MATCHING,
    MIXED,
    MULTIPLE_CHOICE,
    TRUE_OR_FALSE,
    IDENTIFICATION,
    type_of,
)

# ---------------------------------------
# 1. AI MODEL CONFIGURATION
# ---------------------------------------

MODEL = "qwen3:4b-instruct"

# How many pairs one matching question has.
MATCHING_PAIRS = 5

# Types a whole quiz can be made of, plus "mixed".
QUIZ_TYPES = [MIXED] + ALL_TYPES


# ---------------------------------------
# 2. SHAPE RULES PER QUESTION TYPE
# ---------------------------------------

TYPE_SHAPE_RULES = {
    MULTIPLE_CHOICE: (
        "Each question must have exactly four choices (\"options\"), and "
        "exactly one is correct. \"answer\" is the index of the correct "
        "choice: 0, 1, 2, or 3."
    ),

    TRUE_OR_FALSE: (
        "Each question must be a statement that is either true or false. "
        "Do not include \"options\". \"answer\" must be the JSON boolean "
        "true or false."
    ),

    MATCHING: (
        "Each question gives exactly " + str(MATCHING_PAIRS) + " items in "
        "\"left_items\" (terms, names, or parts) and exactly "
        + str(MATCHING_PAIRS) + " choices in \"right_options\" that they "
        "match with. The matching choices keep their natural order. "
        "\"answer\" is an array of " + str(MATCHING_PAIRS) + " indexes: the "
        "position in \"right_options\" that each \"left_items\" entry "
        "matches, in order. Each index is used exactly once. Do not include "
        "\"options\". The question text is a one-line instruction such as "
        "\"Match each term with its meaning.\""
    ),

    IDENTIFICATION: (
        "Each question asks for a single word or short phrase answer. Do not "
        "include \"options\". \"answer\" is the correct answer as text, and "
        "\"accepted_answers\" is an array of other spellings or short forms "
        "that also count as correct (it may be empty)."
    ),
}

TYPE_EXAMPLE_RULES = {
    MULTIPLE_CHOICE: (
        '{\n'
        '    "type": "multiple_choice",\n'
        '    "question": "Which keyword defines a function in Python?",\n'
        '    "options": ["function", "define", "def", "func"],\n'
        '    "answer": 2,\n'
        '    "explanation": "Python uses the def keyword."\n'
        '}'
    ),

    TRUE_OR_FALSE: (
        '{\n'
        '    "type": "true_false",\n'
        '    "question": "Python lists are mutable.",\n'
        '    "answer": true,\n'
        '    "explanation": "List items can be changed after creation."\n'
        '}'
    ),

    MATCHING: (
        '{\n'
        '    "type": "matching",\n'
        '    "question": "Match each data type with its example.",\n'
        '    "left_items": ["integer", "string", "boolean", "float", "list"],\n'
        '    "right_options": ["True", "3.5", "[1, 2]", "42", "\\"hello\\""],\n'
        '    "answer": [3, 4, 0, 1, 2],\n'
        '    "explanation": "Each type is shown by its typical value."\n'
        '}'
    ),

    IDENTIFICATION: (
        '{\n'
        '    "type": "identification",\n'
        '    "question": "What keyword defines a function in Python?",\n'
        '    "answer": "def",\n'
        '    "accepted_answers": ["def keyword"],\n'
        '    "explanation": "Python uses the def keyword."\n'
        '}'
    ),
}


# ---------------------------------------
# 3. GENERATE QUESTIONS
# ---------------------------------------

def generate_questions(
    source_text,
    difficulty,
    count,
    source_type="topic",
    question_type=MIXED,
    progress_callback=None
):
    """
    Generate quiz questions with Qwen.

    Parameters:
        source_text: Topic or extracted lesson text
        difficulty: Easy, Medium, or Hard
        count: 5 or 10
        source_type: "topic" or "lesson"
        question_type: "mixed" or one of the four question types
        progress_callback: Optional callable(percent, message) for status updates

    Returns:
        List of validated questions, each with a "type" field
    """

    if progress_callback:
        progress_callback(15, "Validating input parameters...")

    # ---------------------------------------
    # 4. VALIDATE USER INPUT
    # ---------------------------------------

    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError(
            "Please provide a topic or lesson."
        )

    if difficulty not in ["Easy", "Medium", "Hard"]:
        raise ValueError(
            "Difficulty must be Easy, Medium, or Hard."
        )

    if type(count) is not int or count not in [5, 10]:
        raise ValueError(
            "Question count must be 5 or 10."
        )

    if source_type not in ["topic", "lesson"]:
        raise ValueError(
            "Source type must be 'topic' or 'lesson'."
        )

    if question_type not in QUIZ_TYPES:
        raise ValueError(
            "Question type must be mixed or one of the four types."
        )

    # ---------------------------------------
    # 5. DEFINE SOURCE INSTRUCTIONS
    # ---------------------------------------

    if source_type == "lesson":
        source_instruction = (
            "Generate questions using ONLY the lesson "
            "material provided below. Do not introduce "
            "facts that are not supported by the lesson."
        )

    else:
        source_instruction = (
            "Generate questions about the topic "
            "provided below."
        )

    # ---------------------------------------
    # 6. DEFINE DIFFICULTY INSTRUCTIONS
    # ---------------------------------------

    difficulty_instructions = {
        "Easy": (
            "Create basic questions that test simple "
            "facts, definitions, and understanding."
        ),

        "Medium": (
            "Create questions that test understanding "
            "and the application of concepts."
        ),

        "Hard": (
            "Create challenging questions that require "
            "analysis, reasoning, or problem-solving."
        )
    }

    # ---------------------------------------
    # 7. DEFINE THE QUESTION TYPE PLAN
    # ---------------------------------------

    if question_type == MIXED:
        type_instruction = (
            "Use a mix of these four question types, rotating in this order: "
            "multiple_choice, true_false, matching, identification. "
            "Set the \"type\" field of every question to the type you used."
        )
        needed_types = ALL_TYPES
        type_rules = "\n".join(
            "- " + rule for rule in TYPE_SHAPE_RULES.values()
        )
        type_examples = "\n\n".join(
            TYPE_EXAMPLE_RULES[key] for key in ALL_TYPES
        )
    else:
        type_instruction = (
            "Every question must have \"type\": \"" + question_type + "\"."
        )
        needed_types = [question_type]
        type_rules = "- " + TYPE_SHAPE_RULES[question_type]
        type_examples = TYPE_EXAMPLE_RULES[question_type]

    # ---------------------------------------
    # 8. CREATE AI PROMPT
    # ---------------------------------------

    prompt = f"""
You are an educational quiz generator. You write multiple-choice,
true-or-false, matching, and identification questions.

TASK:
Generate exactly {count} {difficulty} quiz questions.

QUESTION TYPE INSTRUCTION:
{type_instruction}

SOURCE INSTRUCTION:
{source_instruction}

DIFFICULTY INSTRUCTION:
{difficulty_instructions[difficulty]}

TOPIC OR LESSON:
{source_text}

QUESTION REQUIREMENTS:
1. Generate exactly {count} questions.
2. Every question must include a "type" field.
3. Follow the shape rules for the type of each question:
{type_rules}
4. Each question must have a concise explanation (maximum 15 words).
5. Avoid duplicate questions.
6. Avoid duplicate answer choices or duplicate pairs.
7. Match the requested difficulty.
8. Make the questions clear and understandable.
9. Do not reveal the correct answer in the question text.
10. Use the same language as the topic or lesson.

OUTPUT FORMAT:
Return a valid JSON object containing a "questions" array.
Every question has a "type", "question", "answer", and "explanation".
The other fields depend on the type, as in the examples below.

EXAMPLE QUESTIONS (one per type):

{type_examples}

Types used in this quiz: {", ".join(needed_types)}

IMPORTANT:
- Return JSON only.
- Do not include Markdown formatting.
- Do not include text outside the JSON object.
- Use only the fields that belong to the question's type.
"""

    # ---------------------------------------
    # 9. SEND REQUEST TO OLLAMA
    # ---------------------------------------

    if progress_callback:
        progress_callback(
            35, f"Generating {count} {difficulty} questions with Qwen..."
        )

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an educational quiz generator. "
                    "Follow the requested JSON structure "
                    "and return valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json",
        options={
                "temperature": 0.2,
                "num_ctx": 3036,
                "num_predict": 1200,
                "num_thread": 6
        }
    )

    # ---------------------------------------
    # 10. CONVERT AI RESPONSE TO JSON
    # ---------------------------------------

    if progress_callback:
        progress_callback(
            80, "Validating questions, choices, and answers..."
        )

    data = json.loads(response.message.content)

    if not isinstance(data, dict):
        raise ValueError(
            "AI output must be a JSON object."
        )

    questions = data.get("questions")

    if not isinstance(questions, list):
        raise ValueError(
            "Missing questions list."
        )

    if len(questions) != count:
        raise ValueError(
            f"Expected {count} questions, "
            f"but received {len(questions)}."
        )

    # ---------------------------------------
    # 11. VALIDATE GENERATED QUESTIONS
    # ---------------------------------------

    seen_questions = set()

    for q in questions:

        # Check question object
        if not isinstance(q, dict):
            raise ValueError(
                "Invalid question object."
            )

        # Check required fields
        if any(key not in q for key in ["question", "answer", "explanation"]):
            raise ValueError(
                "Missing question field."
            )

        # Check question text
        if (
            not isinstance(q["question"], str)
            or not q["question"].strip()
        ):
            raise ValueError(
                "Question text is empty."
            )

        # Check explanation
        if (
            not isinstance(q["explanation"], str)
            or not q["explanation"].strip()
        ):
            raise ValueError(
                "Missing explanation."
            )

        # Work out the type, then check the shape that type needs
        resolved = type_of(q)
        q["type"] = resolved

        if question_type != MIXED and resolved != question_type:
            raise ValueError(
                f"Expected a {question_type} question, got {resolved}."
            )

        validate_question_shape(q, resolved)

        # Check duplicate questions
        normalized_question = (
            q["question"].strip().casefold()
        )

        if normalized_question in seen_questions:
            raise ValueError(
                "Duplicate question."
            )

        seen_questions.add(
            normalized_question
        )

    # ---------------------------------------
    # 12. RETURN VALIDATED QUESTIONS
    # ---------------------------------------

    if progress_callback:
        progress_callback(100, "Questions ready!")

    return questions


# ---------------------------------------
# 13. PER-TYPE SHAPE CHECKS
# ---------------------------------------

def validate_question_shape(q, resolved):
    """Check the fields one question needs for its type."""

    if resolved == MULTIPLE_CHOICE:

        if (
            not isinstance(q.get("options"), list)
            or len(q["options"]) != 4
            or any(
                not isinstance(option, str)
                or not option.strip()
                for option in q["options"]
            )
        ):
            raise ValueError("Invalid options.")

        normalized_options = [
            option.strip().casefold()
            for option in q["options"]
        ]

        if len(set(normalized_options)) != 4:
            raise ValueError("Duplicate answer choices.")

        if (
            type(q["answer"]) is not int
            or q["answer"] not in range(4)
        ):
            raise ValueError("Invalid correct answer.")

    elif resolved == TRUE_OR_FALSE:

        if type(q["answer"]) is not bool:
            raise ValueError("Invalid True/False answer key.")

    elif resolved == MATCHING:

        left_items = q.get("left_items")
        right_options = q.get("right_options")
        key = q.get("answer")

        pair_count = MATCHING_PAIRS

        if (
            not isinstance(left_items, list)
            or len(left_items) != pair_count
            or any(
                not isinstance(item, str) or not item.strip()
                for item in left_items
            )
        ):
            raise ValueError("Invalid matching items.")

        if (
            not isinstance(right_options, list)
            or len(right_options) != pair_count
            or any(
                not isinstance(item, str) or not item.strip()
                for item in right_options
            )
        ):
            raise ValueError("Invalid matching choices.")

        duplicates = [
            item.strip().casefold() for item in right_options
        ]

        if len(set(duplicates)) != pair_count:
            raise ValueError("Duplicate matching choices.")

        if not isinstance(key, list) or len(key) != pair_count:
            raise ValueError("Invalid matching answer key.")

        if any(
            type(item) is not int or item not in range(pair_count)
            for item in key
        ):
            raise ValueError("Invalid matching answer key.")

        if len(set(key)) != pair_count:
            raise ValueError("Matching answer key repeats a choice.")

    elif resolved == IDENTIFICATION:

        if (
            not isinstance(q["answer"], str)
            or not q["answer"].strip()
        ):
            raise ValueError("Invalid identification answer key.")

        accepted = q.get("accepted_answers", [])

        if accepted is None:
            q["accepted_answers"] = []
        elif not isinstance(accepted, list):
            raise ValueError("Invalid identification answer key.")
        else:
            q["accepted_answers"] = [
                extra for extra in accepted
                if isinstance(extra, str) and extra.strip()
            ]

    else:
        raise ValueError("Unknown question type.")
