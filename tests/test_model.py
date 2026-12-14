import unittest
from unittest.mock import patch

import model


class BayesianModelTests(unittest.TestCase):
    def test_network_has_requested_dependencies_and_valid_cpds(self):
        expected_edges = {
            ("JavaClasses", "SubjectStrength"),
            ("DataStructures", "SubjectStrength"),
            ("SortingAndSearching", "SubjectStrength"),
            ("DistanceFromExam", "Stress"),
            ("SessionQuality", "Stress"),
            ("SubjectStrength", "SessionUseful"),
            ("Stress", "SessionUseful"),
        }

        self.assertEqual(set(model.model.edges), expected_edges)
        self.assertTrue(model.model.check_model())

    def test_each_subject_has_its_own_prior_cpd(self):
        for subject in model.SUBJECT_NODES:
            with self.subTest(subject=subject):
                cpd = model.model.get_cpds(subject)
                self.assertEqual(cpd.variable, subject)
                self.assertEqual(cpd.get_evidence(), [])
                self.assertEqual(
                    cpd.state_names[subject],
                    list(model.SUBJECT_LABELS[subject]),
                )

    def test_weak_subjects_have_higher_usefulness_than_strong_subjects(self):
        weak_ratings = dict.fromkeys(model.SUBJECT_NODES, 0)
        strong_ratings = dict.fromkeys(model.SUBJECT_NODES, 2)

        weak_probability = model.session_useful_probability(weak_ratings, 30, 2)
        strong_probability = model.session_useful_probability(strong_ratings, 30, 2)

        self.assertGreater(weak_probability, strong_probability)

    def test_subject_strength_probabilities_reflect_difficulty_order(self):
        cpd = model.model.get_cpds("SubjectStrength")
        cases = (
            (("weak", "weak", "weak"), (0.5, 0.3, 0.2)),
            (("strong", "strong", "strong"), (0.05, 0.15, 0.8)),
        )
        for ratings, expected in cases:
            with self.subTest(ratings=ratings):
                probabilities = [
                    cpd.get_value(
                        SubjectStrength=state,
                        JavaClasses=ratings[0],
                        DataStructures=ratings[1],
                        SortingAndSearching=ratings[2],
                    )
                    for state in model.STRENGTH_STATES
                ]
                self.assertEqual(tuple(probabilities), expected)

        weak_ratings = ("weak", "weak", "weak")
        java_strong = ("strong", "weak", "weak")
        sorting_strong = ("weak", "weak", "strong")
        low_probabilities = lambda ratings: cpd.get_value(
            SubjectStrength="low",
            JavaClasses=ratings[0],
            DataStructures=ratings[1],
            SortingAndSearching=ratings[2],
        )
        self.assertGreater(
            low_probabilities(weak_ratings) - low_probabilities(sorting_strong),
            low_probabilities(weak_ratings) - low_probabilities(java_strong),
        )

    def test_stress_cpd_uses_explicit_probabilities(self):
        cpd = model.model.get_cpds("Stress")
        cases = (
            ("near", "poor", (0.00, 0.02, 0.98)),
            ("upcoming", "average", (0.06, 0.61, 0.33)),
            ("distant", "good", (0.82, 0.18, 0.00)),
        )
        for distance, quality, expected in cases:
            with self.subTest(distance=distance, quality=quality):
                actual = tuple(
                    cpd.get_value(
                        Stress=stress,
                        DistanceFromExam=distance,
                        SessionQuality=quality,
                    )
                    for stress in model.STRESS_STATES
                )
                self.assertEqual(actual, expected)

    def test_recommendation_thresholds(self):
        cases = (
            (model.REST_DAY_PROBABILITY_THRESHOLD - 0.0001, 0),
            (model.REST_DAY_PROBABILITY_THRESHOLD, 1),
            (model.FIVE_HOUR_SESSION_PROBABILITY_THRESHOLD - 0.0001, 1),
            (model.FIVE_HOUR_SESSION_PROBABILITY_THRESHOLD, 5),
        )
        with patch.object(model, "session_useful_probability") as probability:
            for value, expected_hours in cases:
                with self.subTest(probability=value):
                    probability.return_value = value
                    self.assertEqual(
                        model.recommend_session_hours({}, 14, 1), expected_hours
                    )

    def test_exam_distance_thresholds(self):
        ratings = dict.fromkeys(model.SUBJECT_NODES, 1)

        class Posterior:
            def get_value(self, **_kwargs):
                return 0.5

        cases = (
            (model.NEAR_EXAM_MAX_DAYS, "near"),
            (model.NEAR_EXAM_MAX_DAYS + 1, "upcoming"),
            (model.UPCOMING_EXAM_MAX_DAYS, "upcoming"),
            (model.UPCOMING_EXAM_MAX_DAYS + 1, "distant"),
        )
        with patch.object(model._inference, "query", return_value=Posterior()) as query:
            for days, expected_distance in cases:
                with self.subTest(days=days):
                    model.session_useful_probability(ratings, days, 1)
                    self.assertEqual(
                        query.call_args.kwargs["evidence"]["DistanceFromExam"],
                        expected_distance,
                    )

    def test_rejects_missing_subject_rating(self):
        with self.assertRaisesRegex(ValueError, "Missing subject ratings"):
            model.session_useful_probability({}, 14, 1)

    def test_rejects_out_of_range_ratings(self):
        ratings = dict.fromkeys(model.SUBJECT_NODES, 1)
        ratings["JavaClasses"] = 3
        with self.assertRaisesRegex(ValueError, "Subject ratings"):
            model.session_useful_probability(ratings, 14, 1)

        with self.assertRaisesRegex(ValueError, "Session quality"):
            model.session_useful_probability(
                dict.fromkeys(model.SUBJECT_NODES, 1), 14, 3
            )


if __name__ == "__main__":
    unittest.main()
