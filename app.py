import time
import streamlit as st

from ai_generator import generate_questions
from file_processor import extract_text
from quiz_engine import (
    ALL_TYPES,
    MATCHING,
    MIXED,
    MULTIPLE_CHOICE,
    TRUE_OR_FALSE,
    IDENTIFICATION,
    TYPE_LABELS,
    describe_answer,
    evaluate_quiz,
    label_for_type,
    matching_columns,
    type_of,
    type_to_key,
)
from fuzzy_engine import explain_difficulty, recommend_difficulty
from fuzzy_charts import (
    accuracy_chart,
    aggregation_chart,
    band_chart,
    clipped_chart,
    response_time_chart,
    rule_chart,
)


# -------------------- CACHING & GENERATION --------------------
@st.cache_data(show_spinner=False, ttl=3600)
def _cached_generate(source_text, difficulty, count, source_type, question_type):
    return generate_questions(
        source_text,
        difficulty,
        count,
        source_type=source_type,
        question_type=question_type,
    )


def get_quiz_questions(
    source_text,
    difficulty,
    count,
    source_type="topic",
    question_type=MIXED,
    bypass_cache=False,
):
    if bypass_cache:
        return generate_questions(
            source_text,
            difficulty,
            count,
            source_type=source_type,
            question_type=question_type,
        )
    return _cached_generate(
        source_text, difficulty, count, source_type, question_type
    )


st.set_page_config(page_title="FuzzyQuiz", layout="centered")

# -------------------- SESSION STATE --------------------
defaults = {
    "page": "setup",
    "questions": [],
    "question_index": 0,
    "answers": [],
    "response_times": [],
    "question_start": None,
    "result": None,
    "fuzzy_result": None,
    "source_text": "",
    "source_type": "topic",
    "difficulty": "Easy",
    "count": 5,
    "question_type": MIXED,
    "round_number": 1,
    "show_fuzzy": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_quiz():
    for key, value in defaults.items():
        st.session_state[key] = value
    st.rerun()


def start_quiz(
    questions,
    source_text,
    source_type,
    difficulty,
    count,
    question_type=MIXED,
    round_number=1,
):
    st.session_state.questions = questions
    st.session_state.source_text = source_text
    st.session_state.source_type = source_type
    st.session_state.difficulty = difficulty
    st.session_state.count = count
    st.session_state.question_type = question_type
    st.session_state.round_number = round_number
    st.session_state.question_index = 0
    st.session_state.answers = []
    st.session_state.response_times = []
    st.session_state.question_start = None
    st.session_state.result = None
    st.session_state.fuzzy_result = None
    st.session_state.show_fuzzy = False
    st.session_state.page = "quiz"
    st.rerun()


def submit_answer(student_answer):
    index = st.session_state.question_index
    elapsed = time.perf_counter() - st.session_state.question_start

    st.session_state.answers.append(student_answer)
    st.session_state.response_times.append(elapsed)

    if index + 1 < len(st.session_state.questions):
        st.session_state.question_index += 1
        st.session_state.question_start = None
        st.rerun()
    else:
        result = evaluate_quiz(
            st.session_state.questions,
            st.session_state.answers,
            st.session_state.response_times,
        )
        fuzzy_result = recommend_difficulty(
            result["accuracy"], result["average_time"]
        )
        st.session_state.result = result
        st.session_state.fuzzy_result = fuzzy_result
        st.session_state.page = "results"
        st.rerun()


# -------------------- ANSWER WIDGETS PER TYPE --------------------

def multiple_choice_answer(question):
    """One radio button per choice. Returns (answer, submitted)."""

    options = question["options"]

    answer = st.radio(
        "Select your answer",
        options=range(4),
        format_func=lambda i: f"{chr(65 + i)}. {options[i]}",
        index=None,
        key=_widget_key("mc"),
    )

    return answer, False


def true_or_false_answer(question):
    """True / False buttons. Returns (answer, submitted)."""

    choice = st.radio(
        "Select your answer",
        options=[True, False],
        format_func=lambda value: "True" if value else "False",
        index=None,
        horizontal=True,
        key=_widget_key("tf"),
    )

    return choice, False


def matching_answer(question):
    """One letter picker per item. Returns (answer, submitted)."""

    left_items, right_options, _ = matching_columns(question)

    letters = [
        f"{chr(65 + i)}. {option}"
        for i, option in enumerate(right_options)
    ]

    st.caption("Pick the letter that matches each item.")

    picks = []

    for i, left in enumerate(left_items):
        picked = st.selectbox(
            f"{chr(65 + i)}. {left}",
            options=range(len(right_options)),
            format_func=lambda index: letters[index],
            index=None,
            placeholder="Choose a letter",
            key=_widget_key(f"match_{i}"),
        )
        picks.append(picked)

    return picks, False


def identification_answer(question):
    """One text box. Returns (answer, submitted)."""

    typed = st.text_input(
        "Type your answer",
        placeholder="Type the word or short phrase",
        key=_widget_key("id"),
    )

    return (typed.strip() or None), False


def _widget_key(suffix):
    return (
        f"{suffix}_{st.session_state.round_number}_"
        f"{st.session_state.question_index}"
    )


ANSWER_WIDGETS = {
    MULTIPLE_CHOICE: multiple_choice_answer,
    TRUE_OR_FALSE: true_or_false_answer,
    MATCHING: matching_answer,
    IDENTIFICATION: identification_answer,
}


def answer_is_empty(question_type, answer):
    if question_type == MATCHING:
        return answer is None or any(pick is None for pick in answer)
    return answer is None


# -------------------- CHART HELPERS --------------------
def _show_chart(png_bytes):
    """Show one chart picture on the page."""

    st.image(png_bytes, use_container_width=True)


def _download(label, png_bytes, file_stem):
    """One download button handing out the very same picture."""

    st.download_button(
        f"Download {label} (PNG)",
        data=png_bytes,
        file_name=f"{file_stem}.png",
        mime="image/png",
        key=f"dl_{file_stem}",
    )


# -------------------- HEADER --------------------
st.title("FuzzyQuiz")


# -------------------- CREATE QUIZ --------------------
if st.session_state.page == "setup":
    st.subheader("Create a quiz")

    source_choice = st.radio(
        "Study material",
        ["Topic", "Upload lesson"],
        horizontal=True,
    )

    source_text = ""
    source_type = "topic"

    if source_choice == "Topic":
        topic_col1, topic_col2 = st.columns([1, 1])
        with topic_col1:
            main_topic = st.text_input(
                "Topic", placeholder="e.g. Python, World War II, Cell Biology"
            )
        with topic_col2:
            subtopic = st.text_input(
                "Focus / Subtopic (Optional)",
                placeholder="e.g. Functions & Loops, European Theater, Mitosis",
                help="Narrowing the topic speeds up generation significantly.",
            )
        if main_topic.strip() and subtopic.strip():
            source_text = f"{main_topic.strip()} (Focus: {subtopic.strip()})"
        else:
            source_text = main_topic.strip()
    else:
        source_type = "lesson"
        uploaded_file = st.file_uploader(
            "Choose a lesson file", type=["pdf", "docx", "txt"], max_upload_size=10
        )
        if uploaded_file is not None:
            try:
                source_text = extract_text(uploaded_file)
                st.success("Lesson ready")
            except Exception as error:
                st.error(f"Unable to read file: {error}")

    type_labels = [TYPE_LABELS[key] for key in [MIXED] + ALL_TYPES]

    question_type_label = st.selectbox(
        "Question type",
        type_labels,
        help=(
            "Mixed rotates all four types. A matching question is worth one "
            "point per pair."
        ),
    )
    question_type = type_to_key(question_type_label)

    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    with col2:
        count = st.selectbox(
            "Questions",
            [5, 10],
            help="Total points. A matching question counts its pairs.",
        )

    bypass_cache = st.checkbox(
        "Generate fresh questions (bypass cache)",
        value=False,
        help="Check this if you want new questions instead of using the cached quiz.",
    )

    if st.button("Generate quiz", type="primary", use_container_width=True):
        if not source_text.strip():
            st.warning("Enter a topic or upload a valid lesson first.")
        else:
            try:
                with st.status("Creating quiz with AI...", expanded=True) as status_box:
                    st.write("Configuring topic, difficulty and question type...")
                    st.write("Querying local Qwen model...")
                    questions = get_quiz_questions(
                        source_text,
                        difficulty,
                        count,
                        source_type=source_type,
                        question_type=question_type,
                        bypass_cache=bypass_cache,
                    )
                    st.write("Validating questions, answer keys, and options...")
                    status_box.update(label="Quiz ready!", state="complete", expanded=False)
                start_quiz(
                    questions, source_text, source_type, difficulty, count,
                    question_type,
                )
            except Exception as error:
                st.error(f"Quiz generation failed: {error}")
                st.caption("Check that Ollama is running and Qwen is installed.")


# -------------------- TAKE QUIZ --------------------
elif st.session_state.page == "quiz":
    questions = st.session_state.questions
    index = st.session_state.question_index
    question = questions[index]
    current_type = type_of(question)

    if st.session_state.question_start is None:
        st.session_state.question_start = time.perf_counter()

    st.caption(
        f"Round {st.session_state.round_number} · {st.session_state.difficulty} · "
        f"{label_for_type(current_type)} · "
        f"Question {index + 1} of {len(questions)}"
    )
    st.progress((index + 1) / len(questions))
    st.subheader(question["question"])

    widget = ANSWER_WIDGETS[current_type]

    with st.form(key=f"question_{st.session_state.round_number}_{index}"):
        answer, _ = widget(question)
        button_text = "Submit quiz" if index == len(questions) - 1 else "Next question"
        submitted = st.form_submit_button(
            button_text, type="primary", use_container_width=True
        )

    if submitted:
        if answer_is_empty(current_type, answer):
            st.warning("Answer this question to continue.")
        else:
            submit_answer(answer)

    if st.button("Restart quiz"):
        reset_quiz()


# -------------------- RESULTS --------------------
elif st.session_state.page == "results":
    result = st.session_state.result
    fuzzy_result = st.session_state.fuzzy_result

    st.subheader("Your results")
    st.caption(f"Round {st.session_state.round_number}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{result['score']}/{result['total_questions']}")
    col2.metric("Accuracy", f"{result['accuracy']}%")
    col3.metric("Avg. time", f"{result['average_time']}s")

    st.divider()
    st.subheader("Recommended next difficulty")
    st.success(fuzzy_result["difficulty"])

    # ---------- FUZZY WORKING ----------
    if st.button(
        "Show the fuzzy working",
        use_container_width=True,
        help="See how accuracy and response time produced this recommendation.",
    ):
        st.session_state.show_fuzzy = not st.session_state.get(
            "show_fuzzy", False
        )

    if st.session_state.get("show_fuzzy", False):
        steps = explain_difficulty(
            result["accuracy"], result["average_time"]
        )

        cap_note = (
            " (capped at 60s)" if steps["time_was_capped"] else ""
        )

        st.info(
            f"Accuracy {steps['accuracy']:.1f}% and average time "
            f"{steps['capped_time']:.1f}s{cap_note} gave a fuzzy score of "
            f"{steps['defuzzified']:.2f} / 100, which falls in the "
            f"**{steps['band']}** band."
        )

        # --- Step 1: the two inputs ---
        st.markdown("#### Step 1 - The two inputs")
        input_col1, input_col2, input_col3 = st.columns(3)
        input_col1.metric("Accuracy", f"{steps['accuracy']:.1f}%")
        input_col2.metric("Avg. time", f"{steps['average_time']:.1f}s")
        input_col3.metric("Used for time", f"{steps['capped_time']:.1f}s")

        # --- Step 2: accuracy fuzzification ---
        st.markdown("#### Step 2 - Fuzzification: accuracy")
        png = accuracy_chart(steps)
        _show_chart(png)
        _download("accuracy chart", png, "accuracy-membership")

        # --- Step 3: response-time fuzzification ---
        st.markdown("#### Step 3 - Fuzzification: response time")
        png = response_time_chart(steps)
        _show_chart(png)
        _download("response-time chart", png, "time-membership")

        # --- Step 4: the degrees themselves ---
        st.markdown("#### Step 4 - Membership degrees")
        st.caption(
            "Each input belongs to its three sets by these amounts. "
            "1.00 is a full member, 0.00 is no membership at all."
        )

        st.table(
            [
                {
                    "Input": "Accuracy",
                    "Value": f"{steps['accuracy']:.1f}%",
                    "Low": f"{steps['accuracy_membership']['low']:.2f}",
                    "Medium": f"{steps['accuracy_membership']['medium']:.2f}",
                    "High": f"{steps['accuracy_membership']['high']:.2f}",
                },
                {
                    "Input": "Response time",
                    "Value": f"{steps['capped_time']:.1f}s",
                    "Low": f"{steps['time_membership']['fast']:.2f}",
                    "Medium": f"{steps['time_membership']['moderate']:.2f}",
                    "High": f"{steps['time_membership']['slow']:.2f}",
                },
            ]
        )
        st.caption(
            "For response time the sets are named Fast / Moderate / Slow, "
            "shown in the columns above from left to right."
        )

        # --- Step 5: rules ---
        st.markdown("#### Step 5 - The nine rules")
        png = rule_chart(steps)
        _show_chart(png)
        _download("rule chart", png, "rule-strength")

        st.table(
            [
                {
                    "Rule": f"R{rule['number']}",
                    "If accuracy is": rule["accuracy_term"],
                    "and time is": rule["time_term"],
                    "then difficulty is": rule["output_term"],
                    "Strength": f"{rule['strength']:.2f}",
                }
                for rule in steps["rules"]
            ]
        )

        # --- Step 6: clipping ---
        st.markdown("#### Step 6 - Clipping the output sets")
        png = clipped_chart(steps)
        _show_chart(png)
        _download("clipped chart", png, "output-clipped")

        # --- Step 7: aggregation and centroid ---
        st.markdown("#### Step 7 - Aggregation and defuzzification")
        png = aggregation_chart(steps)
        _show_chart(png)
        _download("aggregation chart", png, "aggregation-centroid")

        # --- Step 8: the band ---
        st.markdown("#### Step 8 - The recommended band")
        png = band_chart(steps)
        _show_chart(png)
        _download("band chart", png, "difficulty-band")

        st.caption(
            "Under 40 is Easy, 40 to 60 is Medium, above 60 is Hard."
        )

    st.divider()

    st.subheader("Answer review")
    for i, review in enumerate(result["answer_review"], start=1):
        question = st.session_state.questions[i - 1]
        question_type = review["type"]

        if question_type == MATCHING:
            points = f"{review['points']}/{review['max_points']} pairs"
        else:
            points = "1/1" if review["is_correct"] else "0/1"

        label = "Correct" if review["is_correct"] else "Incorrect"

        with st.expander(
            f"Question {i} · {label} · {label_for_type(question_type)} · {points}"
        ):
            st.write(review["question"])

            st.write("Your answer:")
            for line in describe_answer(question, review["student_answer"]):
                st.write(f"- {line}")

            st.write("Correct answer:")
            for line in describe_answer(question, review["correct_answer"]):
                st.write(f"- {line}")

            st.write(f"Explanation: {review['explanation']}")

    if st.button("Generate next quiz", type="primary", use_container_width=True):
        next_difficulty = fuzzy_result["difficulty"]
        try:
            with st.status(
                f"Generating Round {st.session_state.round_number + 1} ({next_difficulty})...",
                expanded=True,
            ) as status_box:
                st.write(f"Preparing material for {next_difficulty} difficulty...")
                st.write("Generating new questions with Qwen...")
                new_questions = get_quiz_questions(
                    st.session_state.source_text,
                    next_difficulty,
                    st.session_state.count,
                    source_type=st.session_state.source_type,
                    question_type=st.session_state.question_type,
                )
                st.write("Round questions verified and ready!")
                status_box.update(label="Next quiz ready!", state="complete", expanded=False)
            start_quiz(
                new_questions,
                st.session_state.source_text,
                st.session_state.source_type,
                next_difficulty,
                st.session_state.count,
                st.session_state.question_type,
                st.session_state.round_number + 1,
            )
        except Exception as error:
            st.error(f"Unable to generate the next quiz: {error}")

    if st.button("Create a new quiz", use_container_width=True):
        reset_quiz()
