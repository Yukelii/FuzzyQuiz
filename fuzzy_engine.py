
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# STEP 1: Define input and output ranges

accuracy = ctrl.Antecedent(
    np.arange(0, 101, 1),
    "accuracy"
)

response_time = ctrl.Antecedent(
    np.arange(0, 61, 1),
    "response_time"
)

difficulty = ctrl.Consequent(
    np.arange(0, 101, 1),
    "difficulty",
    defuzzify_method="centroid"
)


# STEP 2: Define accuracy membership functions

accuracy["low"] = fuzz.trapmf(
    accuracy.universe, [0, 0, 20, 50]
)

accuracy["medium"] = fuzz.trimf(
    accuracy.universe, [30, 60, 90]
)

accuracy["high"] = fuzz.trapmf(
    accuracy.universe, [60, 90, 100, 100]
)


# STEP 3: Define response-time membership functions

response_time["fast"] = fuzz.trapmf(
    response_time.universe, [0, 0, 10, 25]
)

response_time["moderate"] = fuzz.trimf(
    response_time.universe, [15, 30, 45]
)

response_time["slow"] = fuzz.trapmf(
    response_time.universe, [35, 50, 60, 60]
)


# STEP 4: Define output membership functions

difficulty["easy"] = fuzz.trapmf(
    difficulty.universe, [0, 0, 20, 40]
)

difficulty["medium"] = fuzz.trimf(
    difficulty.universe, [30, 50, 70]
)

difficulty["hard"] = fuzz.trapmf(
    difficulty.universe, [60, 80, 100, 100]
)


# STEP 5: Create Mamdani fuzzy rules

rules = [
    ctrl.Rule(
        accuracy["low"] & response_time["fast"],
        difficulty["easy"]
    ),
    ctrl.Rule(
        accuracy["low"] & response_time["moderate"],
        difficulty["easy"]
    ),
    ctrl.Rule(
        accuracy["low"] & response_time["slow"],
        difficulty["easy"]
    ),
    ctrl.Rule(
        accuracy["medium"] & response_time["fast"],
        difficulty["medium"]
    ),
    ctrl.Rule(
        accuracy["medium"] & response_time["moderate"],
        difficulty["medium"]
    ),
    ctrl.Rule(
        accuracy["medium"] & response_time["slow"],
        difficulty["easy"]
    ),
    ctrl.Rule(
        accuracy["high"] & response_time["fast"],
        difficulty["hard"]
    ),
    ctrl.Rule(
        accuracy["high"] & response_time["moderate"],
        difficulty["hard"]
    ),
    ctrl.Rule(
        accuracy["high"] & response_time["slow"],
        difficulty["medium"]
    )
]


# The rule table above, spelled out as plain data so the app can show it
RULE_SPECS = [
    ("low", "fast", "easy"),
    ("low", "moderate", "easy"),
    ("low", "slow", "easy"),
    ("medium", "fast", "medium"),
    ("medium", "moderate", "medium"),
    ("medium", "slow", "easy"),
    ("high", "fast", "hard"),
    ("high", "moderate", "hard"),
    ("high", "slow", "medium"),
]


# STEP 6: Build the fuzzy control system

fuzzy_system = ctrl.ControlSystem(rules)


# STEP 7: Helpers

ACCURACY_TERMS = ["low", "medium", "high"]
TIME_TERMS = ["fast", "moderate", "slow"]
OUTPUT_TERMS = ["easy", "medium", "hard"]

BAND_CUTOFF_EASY = 40
BAND_CUTOFF_MEDIUM = 60


def difficulty_band(fuzzy_score):
    """Turn the defuzzified score into Easy / Medium / Hard."""

    if fuzzy_score < BAND_CUTOFF_EASY:
        return "Easy"
    if fuzzy_score < BAND_CUTOFF_MEDIUM:
        return "Medium"
    return "Hard"


def _check_inputs(accuracy_value, avg_time):
    if not 0 <= accuracy_value <= 100:
        raise ValueError(
            "Accuracy must be between 0 and 100."
        )

    if avg_time < 0:
        raise ValueError(
            "Response time cannot be negative."
        )


def membership_degrees(accuracy_value, avg_time):
    """How strongly each set holds this learner (fuzzification)."""

    _check_inputs(accuracy_value, avg_time)

    accuracy_membership = {
        term: float(
            fuzz.interp_membership(
                accuracy.universe, accuracy[term].mf, accuracy_value
            )
        )
        for term in ACCURACY_TERMS
    }

    time_membership = {
        term: float(
            fuzz.interp_membership(
                response_time.universe, response_time[term].mf, avg_time
            )
        )
        for term in TIME_TERMS
    }

    return accuracy_membership, time_membership


def rule_strengths(accuracy_value, avg_time):
    """Firing strength of each of the nine rules (Mamdani AND = min)."""

    accuracy_membership, time_membership = membership_degrees(
        accuracy_value, avg_time
    )

    firing = []

    for number, (accuracy_term, time_term, output_term) in enumerate(
        RULE_SPECS, start=1
    ):
        strength = min(
            accuracy_membership[accuracy_term],
            time_membership[time_term],
        )

        firing.append(
            {
                "number": number,
                "accuracy_term": accuracy_term,
                "time_term": time_term,
                "output_term": output_term,
                "strength": strength,
            }
        )

    return firing


def output_sets(accuracy_value, avg_time):
    """Clipped (min) and aggregated (max) output shapes."""

    firing = rule_strengths(accuracy_value, avg_time)

    # Each output set keeps the strongest rule that points at it
    term_strength = {term: 0.0 for term in OUTPUT_TERMS}

    for rule in firing:
        term_strength[rule["output_term"]] = max(
            term_strength[rule["output_term"]],
            rule["strength"],
        )

    clipped = {
        term: np.fmin(
            term_strength[term], difficulty[term].mf
        )
        for term in OUTPUT_TERMS
    }

    aggregated = np.fmax(
        clipped["easy"],
        np.fmax(clipped["medium"], clipped["hard"]),
    )

    return term_strength, clipped, aggregated


def explain_difficulty(accuracy_value, avg_time):
    """Every step of the fuzzy decision, as plain data for the app."""

    _check_inputs(accuracy_value, avg_time)

    capped_time = min(avg_time, 60)

    simulation = ctrl.ControlSystemSimulation(
        fuzzy_system
    )

    simulation.input["accuracy"] = accuracy_value
    simulation.input["response_time"] = capped_time

    simulation.compute()

    fuzzy_score = float(
        simulation.output["difficulty"]
    )

    accuracy_membership, time_membership = membership_degrees(
        accuracy_value, capped_time
    )

    term_strength, clipped, aggregated = output_sets(
        accuracy_value, capped_time
    )

    # Weighted average of the aggregated shape, i.e. the centroid
    total_area = float(np.sum(aggregated))

    if total_area > 0:
        centroid = float(
            np.sum(difficulty.universe * aggregated) / total_area
        )
    else:
        centroid = 0.0

    return {
        "accuracy": float(accuracy_value),
        "average_time": float(avg_time),
        "capped_time": float(capped_time),
        "time_was_capped": avg_time > 60,
        "accuracy_membership": accuracy_membership,
        "time_membership": time_membership,
        "rules": rule_strengths(accuracy_value, capped_time),
        "defuzzified": fuzzy_score,
        "centroid": round(centroid, 4),
        "band": difficulty_band(fuzzy_score),
        "band_cutoffs": (BAND_CUTOFF_EASY, BAND_CUTOFF_MEDIUM),
    }


# STEP 8: Function used by FuzzyQuiz

def recommend_difficulty(accuracy_value, avg_time):

    _check_inputs(accuracy_value, avg_time)

    # Values above 60 seconds are treated as 60
    avg_time = min(avg_time, 60)

    simulation = ctrl.ControlSystemSimulation(
        fuzzy_system
    )

    simulation.input["accuracy"] = accuracy_value
    simulation.input["response_time"] = avg_time

    simulation.compute()

    fuzzy_score = float(
        simulation.output["difficulty"]
    )

    # Convert numerical output to difficulty
    recommended = difficulty_band(fuzzy_score)

    return {
        "difficulty": recommended,
        "fuzzy_score": round(fuzzy_score, 2),
        "accuracy": round(accuracy_value, 2),
        "average_time": round(avg_time, 2)
    }
