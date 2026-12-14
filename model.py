from itertools import product
from typing import Mapping

from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD


SUBJECT_NODES = ("JavaClasses", "DataStructures", "SortingAndSearching")
SUBJECT_LABELS = {
    "JavaClasses": ("weak", "average", "strong"),
    "DataStructures": ("weak", "average", "strong"),
    "SortingAndSearching": ("weak", "average", "strong"),
}
STRENGTH_STATES = ("low", "medium", "high")
DISTANCE_STATES = ("near", "upcoming", "distant")
QUALITY_STATES = ("poor", "average", "good")
STRESS_STATES = ("low", "moderate", "high")
USEFUL_STATES = ("no", "yes")
#thresholds for days until exam and probability thresholds for recommendations
NEAR_EXAM_MAX_DAYS = 3
UPCOMING_EXAM_MAX_DAYS = 14
REST_DAY_PROBABILITY_THRESHOLD = 0.4
FIVE_HOUR_SESSION_PROBABILITY_THRESHOLD = 0.7


def build_model() -> DiscreteBayesianNetwork:
    edges = [
        (subject, "SubjectStrength")
        for subject in SUBJECT_NODES
    ] + [
        ("DistanceFromExam", "Stress"),
        ("SessionQuality", "Stress"),
        ("SubjectStrength", "SessionUseful"),
        ("Stress", "SessionUseful"),
    ]
    network = DiscreteBayesianNetwork(edges)

    # Rows are P(SubjectStrength=low/medium/high | subject ratings).
    subject_strength_cpd = TabularCPD(
        variable="SubjectStrength",
        variable_card=3,
        # columns are (JavaClasses, DataStructures, SortingAndSearching):
        # JavaClasses=weak:
        # (weak,weak,weak), (weak,weak,average), (weak,weak,strong),
        # (weak,average,weak), (weak,average,average), (weak,average,strong),
        # (weak,strong,weak), (weak,strong,average), (weak,strong,strong)
        # JavaClasses=average:
        # (average,weak,weak), (average,weak,average), (average,weak,strong),
        # (average,average,weak), (average,average,average), (average,average,strong),
        # (average,strong,weak), (average,strong,average), (average,strong,strong)
        # JavaClasses=strong:
        # (strong,weak,weak), (strong,weak,average), (strong,weak,strong),
        # (strong,average,weak), (strong,average,average), (strong,average,strong),
        # (strong,strong,weak), (strong,strong,average), (strong,strong,strong)
        
        # these probabilities were calculated from 
        # JavaClasses*1 + DataStructures*2 + SortingAndSearching*3
        # P(low)=0.5-0.0375*s, P(high)=0.2+0.05*s and
        # P(medium)=1-P(low)-P(high) 
        values=[
            # P(SubjectStrength=low | subject ratings)
            [
                0.5, 0.3875, 0.275, 0.425, 0.3125, 0.2, 0.35, 0.2375, 0.125,
                0.4625, 0.35, 0.2375, 0.3875, 0.275, 0.1625, 0.3125, 0.2, 0.0875,
                0.425, 0.3125, 0.2, 0.35, 0.2375, 0.125, 0.275, 0.1625, 0.05,
            ],
            # P(SubjectStrength=medium | subject ratings)
            [
                0.3, 0.2625, 0.225, 0.275, 0.2375, 0.2, 0.25, 0.2125, 0.175,
                0.2875, 0.25, 0.2125, 0.2625, 0.225, 0.1875, 0.2375, 0.2, 0.1625,
                0.275, 0.2375, 0.2, 0.25, 0.2125, 0.175, 0.225, 0.1875, 0.15,
            ],
            # P(SubjectStrength=high | subject ratings)
            [
                0.2, 0.35, 0.5, 0.3, 0.45, 0.6, 0.4, 0.55, 0.7,
                0.25, 0.4, 0.55, 0.35, 0.5, 0.65, 0.45, 0.6, 0.75,
                0.3, 0.45, 0.6, 0.4, 0.55, 0.7, 0.5, 0.65, 0.8,
            ],
        ],
        evidence=list(SUBJECT_NODES),
        evidence_card=[3] * len(SUBJECT_NODES),
        state_names={
            **{node: list(labels) for node, labels in SUBJECT_LABELS.items()},
            "SubjectStrength": list(STRENGTH_STATES),
        },
    )
    #hardest of the three, so heavier weight to not knowing it 
    java_classes_cpd = TabularCPD(
        variable="JavaClasses",
        variable_card=3,
        values=[[0.35], [0.5], [0.15]],
        state_names={"JavaClasses": list(SUBJECT_LABELS["JavaClasses"])},
    )
    #easiest subject of the three, so more common to be good at it
    data_structures_cpd = TabularCPD(
        variable="DataStructures",
        variable_card=3,
        values=[[0.25], [0.4], [0.35]],
        state_names={"DataStructures": list(SUBJECT_LABELS["DataStructures"])},
    )
    #slightly harder subject than data structures, so slightly rarer to be good at it
    sorting_and_searching_cpd = TabularCPD(
        variable="SortingAndSearching",
        variable_card=3,
        values=[[0.4], [0.45], [0.15]],
        state_names={
            "SortingAndSearching": list(SUBJECT_LABELS["SortingAndSearching"])
        },
    )

    # Rows are P(Stress=low/moderate/high); columns order DistanceFromExam
    # first and SessionQuality second, with SessionQuality changing fastest.
    stress_cpd = TabularCPD(
        variable="Stress",
        variable_card=3,
        values=[
            [0.00, 0.00, 0.00, 0.01, 0.06, 0.15, 0.27, 0.64, 0.82],
            [0.02, 0.08, 0.18, 0.29, 0.61, 0.69, 0.65, 0.35, 0.18],
            [0.98, 0.92, 0.82, 0.70, 0.33, 0.16, 0.08, 0.01, 0.00],
        ],
        evidence=["DistanceFromExam", "SessionQuality"],
        evidence_card=[3, 3],
        state_names={
            "DistanceFromExam": list(DISTANCE_STATES),
            "SessionQuality": list(QUALITY_STATES),
            "Stress": list(STRESS_STATES),
        },
    )

    # rows are strength colums are stress, low to high for both
    # as stress and strength increase, the probability of the session being useful decreases
    # stress is the more important factor (more stress is more closely correlated with worse usefuleness)
    usefulness_probabilities = (
        (0.90, 0.78, 0.65),
        (0.70, 0.55, 0.40),
        (0.45, 0.30, 0.15),
    )

    #helper that creates an inverse version of the above table for if the result is false (P(SessionUseful=no))
    usefulness_columns = [[], []]
    for strength, stress in product(range(3), repeat=2):
        probability_useful = usefulness_probabilities[strength][stress]
        usefulness_columns[0].append(1 - probability_useful)
        usefulness_columns[1].append(probability_useful)

    # Rows are P(SessionUseful=no/yes); columns order strength then stress.
    usefulness_cpd = TabularCPD(
        variable="SessionUseful",
        variable_card=2,
        values=usefulness_columns,
        evidence=["SubjectStrength", "Stress"],
        evidence_card=[3, 3],
        state_names={
            "SubjectStrength": list(STRENGTH_STATES),
            "Stress": list(STRESS_STATES),
            "SessionUseful": list(USEFUL_STATES),
        },
    )

    network.add_cpds(
        java_classes_cpd,
        data_structures_cpd,
        sorting_and_searching_cpd,
        TabularCPD(
            variable="DistanceFromExam",
            variable_card=3,
            # it's most likely that the exam is upcoming, then distant and near
            values=[[0.25], [0.5], [0.25]],
            state_names={"DistanceFromExam": list(DISTANCE_STATES)},
        ),
        TabularCPD(
            variable="SessionQuality",
            variable_card=3,
            # it's most likely that the session quality is average, then good and poor
            values=[[0.15], [0.5], [0.35]],
            state_names={"SessionQuality": list(QUALITY_STATES)},
        ),
        subject_strength_cpd,
        stress_cpd,
        usefulness_cpd,
    )
    network.check_model()
    return network


model = build_model()
_inference = VariableElimination(model)


def session_useful_probability(
    subject_ratings: Mapping[str, int],
    days_until_exam: int,
    session_quality: int,
) -> float:
    missing_subjects = set(SUBJECT_NODES) - subject_ratings.keys()
    if missing_subjects:
        raise ValueError(f"Missing subject ratings: {', '.join(sorted(missing_subjects))}")
    if any(subject_ratings[node] not in range(3) for node in SUBJECT_NODES):
        raise ValueError("Subject ratings must be integers from 0 (weak) to 2 (strong)")
    if session_quality not in range(3):
        raise ValueError("Session quality must be 0 (poor), 1 (average), or 2 (good)")

    days_until_exam = max(0, days_until_exam)
    distance = "near" if days_until_exam <= NEAR_EXAM_MAX_DAYS else (
        "upcoming" if days_until_exam <= UPCOMING_EXAM_MAX_DAYS else "distant"
    )
    quality = QUALITY_STATES[session_quality]
    evidence = {
        subject: SUBJECT_LABELS[subject][subject_ratings[subject]]
        for subject in SUBJECT_NODES
    }
    evidence.update({"DistanceFromExam": distance, "SessionQuality": quality})

    posterior = _inference.query(
        variables=["SessionUseful"],
        evidence=evidence,
        show_progress=False,
    )
    return float(posterior.get_value(SessionUseful="yes"))


def recommend_session_hours(
    subject_ratings: Mapping[str, int],
    days_until_exam: int,
    session_quality: int,
) -> int:
    probability = session_useful_probability(
        subject_ratings, days_until_exam, session_quality
    )
    if probability < REST_DAY_PROBABILITY_THRESHOLD:
        return 0
    if probability < FIVE_HOUR_SESSION_PROBABILITY_THRESHOLD:
        return 1
    return 5