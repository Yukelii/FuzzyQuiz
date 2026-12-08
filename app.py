import logging
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from queue import Empty, SimpleQueue
from threading import Event
import streamlit as st

from ai_generator import InvalidTopicError, QuizReviewError, generate_questions, validate_topic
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


@st.cache_resource
def generation_workers():
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="quiz-generator")


QUIZ_CACHE_TTL = 3600
QUIZ_CACHE_LIMIT = 16


def quiz_cache():
    cache = st.session_state.setdefault("reviewed_quizzes", {})
    cutoff = time.monotonic() - QUIZ_CACHE_TTL
    for settings, (created, _) in list(cache.items()):
        if created < cutoff:
            del cache[settings]
    return cache


def generate_with_retry(
    source_text, source_type, difficulty, count, question_type, topic_focus, cancel_event, updates,
):
    feedback = ""
    for attempt in range(2):
        if cancel_event.is_set():
            raise CancelledError()
        try:
            return generate_questions(
                source_text, difficulty, count, source_type=source_type,
                question_type=question_type, cancel_event=cancel_event, topic_focus=topic_focus,
                review_feedback=feedback, progress_callback=lambda _, msg: updates.put(msg),
            )
        except InvalidTopicError:
            raise
        except ValueError as error:
            if attempt == 1:
                raise
            if isinstance(error, QuizReviewError):
                feedback = str(error)


def begin_generation(
    source_text, source_type, difficulty, count, question_type,
    topic_focus="", round_number=1, fresh=False,
):
    settings = (source_text, source_type, difficulty, count, question_type, topic_focus)
    st.session_state.generation_notice = None
    if round_number == 1 and not fresh:
        cached = quiz_cache().get(settings)
        if cached is not None:
            start_quiz(cached[1], *settings)

    cancel_event = Event()
    updates = SimpleQueue()
    future = generation_workers().submit(generate_with_retry, *settings, cancel_event, updates)
    st.session_state.generation = (future, cancel_event, settings, round_number, updates)
    st.session_state.generation_progress = "Starting the quiz request?"
    st.rerun()


@st.fragment(run_every=0.4)
def generation_status():
    future, cancel_event, settings, round_number, updates = st.session_state.generation
    while True:
        try:
            st.session_state.generation_progress = updates.get_nowait()
        except Empty:
            break
    if not cancel_event.is_set():
        st.info(f"Creating {settings[3]} {settings[2].lower()} questions")
        st.caption(st.session_state.generation_progress)
        if st.button("Cancel generation"):
            cancel_event.set()
            future.cancel()

    if not future.done():
        if cancel_event.is_set():
            st.info("Stopping the current request?")
        return

    st.session_state.generation = None
    if cancel_event.is_set():
        st.session_state.generation_notice = ("info", "Generation canceled. You can edit your choices and try again.")
        st.rerun()

    try:
        questions = future.result()
    except InvalidTopicError as error:
        st.session_state.generation_notice = ("error", str(error))
        st.rerun()
    except QuizReviewError:
        logging.exception("Generated quiz failed content review after retry")
        st.session_state.generation_notice = (
            "error", "The quiz did not pass the question review after two attempts. Try narrowing the topic or choosing a shorter lesson.",
        )
        st.rerun()
    except ValueError:
        logging.exception("Quiz validation failed after retry")
        st.session_state.generation_notice = (
            "error", "The model returned an incomplete or invalid quiz twice. Try a narrower topic or a shorter lesson.",
        )
        st.rerun()
    except Exception:
        logging.exception("Quiz generation failed")
        st.session_state.generation_notice = (
            "error", "Could not create the quiz. Check that Ollama is running and the configured model is installed.",
        )
        st.rerun()

    if round_number == 1:
        cache = quiz_cache()
        cache.pop(settings, None)
        if len(cache) >= QUIZ_CACHE_LIMIT:
            del cache[next(iter(cache))]
        cache[settings] = (time.monotonic(), questions)

    start_quiz(questions, *settings, round_number)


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
    "topic_focus": "",
    "difficulty": "Easy",
    "count": 5,
    "question_type": MIXED,
    "round_number": 1,
    "show_fuzzy": False,
    "restart_pending": False,
    "generation": None,
    "generation_notice": None,
    "generation_progress": "",
    "setup_draft": None,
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
    topic_focus="",
    round_number=1,
):
    st.session_state.setup_draft = None
    st.session_state.questions = questions
    st.session_state.source_text = source_text
    st.session_state.source_type = source_type
    st.session_state.topic_focus = topic_focus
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

    answers = [*st.session_state.answers, student_answer]
    times = [*st.session_state.response_times, elapsed]

    if index + 1 < len(st.session_state.questions):
        st.session_state.answers = answers
        st.session_state.response_times = times
        st.session_state.question_index += 1
        st.session_state.question_start = None
        st.rerun()
    else:
        result = evaluate_quiz(
            st.session_state.questions,
            answers,
            times,
        )
        fuzzy_result = recommend_difficulty(
            result["accuracy"], result["average_time"]
        )
        st.session_state.answers = answers
        st.session_state.response_times = times
        st.session_state.result = result
        st.session_state.fuzzy_result = fuzzy_result
        st.session_state.page = "results"
        st.rerun()


# -------------------- ANSWER WIDGETS PER TYPE --------------------

def multiple_choice_answer(question):
    """One radio button per choice. Returns the selected answer."""

    options = question["options"]

    answer = st.radio(
        "Select your answer",
        options=range(4),
        format_func=lambda i: f"{chr(65 + i)}. {options[i]}",
        index=None,
        key=_widget_key("mc"),
    )

    return answer


def true_or_false_answer(question):
    """True / False buttons. Returns the selected answer."""

    choice = st.radio(
        "Select your answer",
        options=[True, False],
        format_func=lambda value: "True" if value else "False",
        index=None,
        horizontal=True,
        key=_widget_key("tf"),
    )

    return choice


def matching_answer(question):
    """Show one dropdown per matching item."""
    left_items, right_options, _ = matching_columns(question)
    choices = [f"{chr(65 + i)}. {option}" for i, option in enumerate(right_options)]

    st.caption("Choose one option for each item. Use each option once.")
    return [
        st.selectbox(
            f"{i + 1}. {item}",
            options=range(len(choices)),
            format_func=choices.__getitem__,
            index=None,
            placeholder="Choose a match",
            key=_widget_key(f"match_{i}"),
        )
        for i, item in enumerate(left_items)
    ]


def identification_answer(question):
    """One text box. Returns the selected answer."""

    typed = st.text_input(
        "Type your answer",
        placeholder="Type the word or short phrase",
        key=_widget_key("id"),
    )

    return typed.strip() or None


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

    st.image(png_bytes, width="stretch")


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
generating = st.session_state.generation is not None
notice = st.session_state.generation_notice
if notice:
    level, message = notice
    if level == "error":
        st.error(message)
    else:
        st.info(message)


# -------------------- CREATE QUIZ --------------------
if st.session_state.page == "setup":
    if st.session_state.setup_draft is not None:
        for key, value in st.session_state.setup_draft.items():
            st.session_state[key] = value
        if not generating:
            st.session_state.setup_draft = None

    st.subheader("Create a quiz")
    st.caption("Enter a topic or upload a lesson, then choose your quiz settings.")

    source_choice = st.radio(
        "Study material",
        ["Topic", "Upload lesson"],
        horizontal=True,
        key="setup_source",
        disabled=generating,
    )

    source_text = ""
    source_type = "topic"
    topic_focus = ""

    if source_choice == "Topic":
        topic_col1, topic_col2 = st.columns([1, 1])
        with topic_col1:
            main_topic = st.text_input(
                "Topic", placeholder="e.g. Python or cell biology",
                key="setup_topic", disabled=generating
            )
        with topic_col2:
            subtopic = st.text_input(
                "Focus (optional)",
                placeholder="e.g. Functions and loops",
                key="setup_focus",
                disabled=generating,
            )
        source_text = main_topic.strip()
        topic_focus = subtopic.strip()
    else:
        source_type = "lesson"
        uploaded_file = st.file_uploader(
            "Choose a lesson file", type=["pdf", "docx", "txt"],
            max_upload_size=10, key="setup_lesson", disabled=generating
        )
        if uploaded_file is not None and not generating:
            try:
                source_text = extract_text(uploaded_file)
                st.success("Lesson ready")
            except Exception as error:
                st.error(f"Unable to read file: {error}")

    type_labels = [TYPE_LABELS[key] for key in [MIXED] + ALL_TYPES]

    question_type_label = st.selectbox(
        "Question type",
        type_labels,
        help="Mixed uses all four question types. Matching earns one point when all pairs are correct.",
        key="setup_type",
        disabled=generating,
    )
    question_type = type_to_key(question_type_label)

    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox(
            "Difficulty", ["Easy", "Medium", "Hard"],
            key="setup_difficulty", disabled=generating,
        )
    with col2:
        count = st.selectbox(
            "Number of questions",
            [5, 10],
            key="setup_count", disabled=generating,
        )

    fresh = st.checkbox(
        "Generate fresh questions",
        help="When unchecked, the same settings can reuse a quiz from this session for up to one hour.",
        key="setup_fresh", disabled=generating,
    )
    if st.button("Generate quiz", type="primary", width="stretch", disabled=generating):
        if not source_text.strip():
            st.warning("Enter a topic or upload a lesson first.")
        else:
            try:
                if source_type == "topic":
                    validate_topic(source_text)
                    if topic_focus:
                        validate_topic(topic_focus, focus=True)
            except InvalidTopicError as error:
                st.warning(str(error))
            else:
                setup_keys = ("setup_source", "setup_topic", "setup_focus",
                              "setup_type", "setup_difficulty", "setup_count", "setup_fresh")
                st.session_state.setup_draft = {
                    key: st.session_state[key] for key in setup_keys if key in st.session_state
                }
                begin_generation(
                    source_text, source_type, difficulty, count, question_type, topic_focus, fresh=fresh,
                )

    if generating:
        generation_status()


# -------------------- TAKE QUIZ --------------------
elif st.session_state.page == "quiz":
    questions = st.session_state.questions
    index = st.session_state.question_index
    question = questions[index]
    current_type = type_of(question)

    if st.session_state.question_start is None:
        st.session_state.question_start = time.perf_counter()

    st.subheader(f"Question {index + 1} of {len(questions)}")
    st.caption(
        f"{label_for_type(current_type)} ? {st.session_state.difficulty} ? "
        f"Round {st.session_state.round_number}"
    )
    st.progress(index / len(questions))

    widget = ANSWER_WIDGETS[current_type]
    with st.form(key=f"question_{st.session_state.round_number}_{index}"):
        st.write(question["question"])
        answer = widget(question)
        button_text = "Finish quiz" if index == len(questions) - 1 else "Next question"
        submitted = st.form_submit_button(
            button_text, type="primary", width="stretch", disabled=st.session_state.restart_pending,
        )

    if submitted:
        if answer_is_empty(current_type, answer):
            message = ("Choose a match for every item." if current_type == MATCHING
                       else "Enter or select an answer to continue.")
            st.warning(message)
        elif current_type == MATCHING and len(set(answer)) != len(answer):
            st.warning("Use each matching option once.")
        else:
            submit_answer(answer)

    if st.session_state.restart_pending:
        st.warning("Restart this quiz? Your progress in this round will be lost.")
        keep_col, restart_col = st.columns(2)
        if keep_col.button("Keep taking quiz", type="primary", width="stretch"):
            st.session_state.restart_pending = False
            st.rerun()
        if restart_col.button("Restart and return to setup", width="stretch"):
            reset_quiz()
    elif st.button("Restart quiz"):
        st.session_state.restart_pending = True
        st.rerun()


# -------------------- RESULTS --------------------
elif st.session_state.page == "results":
    result = st.session_state.result
    fuzzy_result = st.session_state.fuzzy_result

    st.subheader("Your results")
    st.caption(f"Round {st.session_state.round_number}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{result['score']} / {result['total_questions']}")
    col2.metric("Accuracy", f"{result['accuracy']}%")
    col3.metric("Avg. time", f"{result['average_time']}s")

    st.caption("Each question is worth one point. All pairs in a matching question must be correct.")
    next_difficulty = fuzzy_result["difficulty"]
    st.info(f"Recommended difficulty for your next quiz: **{next_difficulty}**")
    next_col, setup_col = st.columns(2)
    if next_col.button("Generate next quiz", type="primary", width="stretch", disabled=generating):
        begin_generation(
            st.session_state.source_text, st.session_state.source_type,
            next_difficulty, st.session_state.count, st.session_state.question_type,
            topic_focus=st.session_state.topic_focus,
            round_number=st.session_state.round_number + 1,
        )
    if setup_col.button("Create a new quiz", width="stretch", disabled=generating):
        reset_quiz()
    if generating:
        generation_status()

    # ---------- FUZZY WORKING ----------
    if st.button(
        "Hide difficulty details" if st.session_state.show_fuzzy else "How was difficulty calculated?",
        disabled=generating,
        width="stretch",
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
            f"Easy below {steps['band_cutoffs'][0]}. Medium from {steps['band_cutoffs'][0]} "
            f"to below {steps['band_cutoffs'][1]}. Hard from {steps['band_cutoffs'][1]}."
        )

    st.divider()

    st.subheader("Answer review")
    for i, review in enumerate(result["answer_review"], start=1):
        question = st.session_state.questions[i - 1]
        question_type = review["type"]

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
