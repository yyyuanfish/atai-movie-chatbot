"""New request boundaries versus intentional conversational refinements."""

import unittest
from unittest.mock import patch
from tests import test_recommendations as fixtures
from movieqa.schema import WD


class RequestContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RecommendationTests.setUpClass()

    def setUp(self):
        self.f = fixtures.RecommendationTests()
        self.f.setUp()
        self.r = self.f.a.recommendations
        self.r.respond("Recommend a drama movie", "x")
        self.r.respond("90s and maximum 75 minutes, just one movie", "x")

    def test_explicit_new_request_clears_unstated_constraints(self):
        for message in [
            "New request: recommend a movie",
            "For a new recommendation, suggest movies directed by Mira Lane from the 2000s",
            "Different topic: recommend a cartoon",
        ]:
            with self.subTest(message=message):
                self.setUp()
                out = self.r.respond(message, "x")
                s = self.r.session("x")
                self.assertIsNone(s.runtime_max)
                self.assertEqual(s.count, 3)
                self.assertNotIn(WD.Q100, s.genres)
                self.assertEqual(out["status"], "clarification")
                self.assertEqual(s.year_min, 2000 if "2000s" in message else None)

    def test_complete_director_and_period_request_starts_fresh(self):
        self.r.respond("Recommend movies directed by Mira Lane from the 2000s", "x")
        s = self.r.session("x")
        self.assertFalse(s.genres)
        self.assertIsNone(s.runtime_max)
        self.assertEqual(s.people["director"], {WD.Q200})
        self.assertEqual((s.year_min, s.year_max), (2000, 2009))

    def test_actor_addition_keeps_existing_constraints(self):
        self.r.respond("Can you recommend movies featuring Lina West?", "x")
        s = self.r.session("x")
        self.assertEqual(s.genres, {WD.Q100})
        self.assertEqual(s.year_min, 1990)
        self.assertEqual(s.runtime_max, 75)
        self.assertEqual(s.people["cast"], {WD.Q203})

    def test_instead_and_more_keep_existing_bounds(self):
        for message, genre in [
            ("Could you recommend a comedy instead?", WD.Q101),
            ("Can you recommend another drama movie?", WD.Q100),
        ]:
            with self.subTest(message=message):
                self.setUp()
                self.r.respond(message, "x")
                s = self.r.session("x")
                self.assertEqual(s.genres, {genre})
                self.assertEqual(s.year_min, 1990)
                self.assertEqual(s.runtime_max, 75)

    def test_new_request_reextracts_without_old_model_context(self):
        contexts = []

        def extraction(llm, message, context):
            contexts.append(context)
            return {"runtime_max": 75} if context["current_runtime_range"][1] else {}

        with patch("movieqa.recommendations.extract_update", side_effect=extraction):
            self.r.respond("New request: recommend a movie", "x")
        self.assertGreaterEqual(len(contexts), 2)
        self.assertEqual(contexts[-1]["current_runtime_range"], [None, None])
        self.assertEqual(contexts[-1]["last_recommendations"], [])
        self.assertIsNone(self.r.session("x").runtime_max)

    def test_new_request_preserves_seen_but_full_reset_clears_history(self):
        s = self.r.session("x")
        s.seen.add(WD.Q1)
        s.disliked.add(WD.Q2)
        self.r.respond("New request: recommend a movie", "x")
        s = self.r.session("x")
        self.assertIn(WD.Q1, s.seen)
        self.assertIn(WD.Q2, s.disliked)
        self.r.respond("start over", "x")
        s = self.r.session("x")
        self.assertFalse(s.seen | s.disliked)

    def test_rooms_do_not_share_constraints(self):
        self.r.respond("Recommend a cartoon", "y")
        s = self.r.session("y")
        self.assertEqual(s.genres, {WD.Q102})
        self.assertIsNone(s.runtime_max)
        self.assertIsNone(s.year_min)
        self.assertEqual(self.r.session("x").runtime_max, 75)

    def test_another_with_repeated_genre_never_repeats_shown_movies(self):
        s = self.r.session("x")
        shown = set(s.last)
        self.assertTrue(shown)
        out = self.r.respond("Can you recommend another drama movie?", "x")
        returned = {r["uri"] for r in out["recommendations"]}
        self.assertFalse(returned & {str(n) for n in shown})
        self.assertTrue(returned)
        self.assertEqual(s.genres, {WD.Q100})
        self.assertEqual(s.runtime_max, 75)
        exhausted = self.r.respond("Can you recommend another drama movie?", "x")
        self.assertEqual(exhausted["status"], "clarification")
        self.assertFalse(exhausted["recommendations"])
