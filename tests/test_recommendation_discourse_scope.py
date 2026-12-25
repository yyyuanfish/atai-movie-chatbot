"""Ambiguous feedback is resolved before it changes recommendation constraints."""

import unittest
from unittest.mock import patch
from tests import test_recommendation_generalization as fixtures
from movieqa.schema import WD


class DiscourseScopeTests(unittest.TestCase):
    def engine(self):
        return fixtures.GeneralizationTests().engine()

    def test_all_before_recommendations_confirms_scope_for_any_crew_role(self):
        for phrase, name, role in [
            ("directed by", "Mira Lane", "director"),
            ("scored by", "Rowan Music", "composer"),
            ("shot by", "Dana Lens", "cinematographer"),
        ]:
            for feedback in [
                "I already watched all of them.",
                "I've seen them all",
                "I've watched every one of those",
            ]:
                with self.subTest(role=role, feedback=feedback):
                    r = self.engine()
                    r.respond(f"Recommend movies {phrase} {name} from the 2000s", "x")
                    out = r.respond(feedback, "x")
                    s = r.session("x")
                    self.assertEqual(out["status"], "clarification")
                    self.assertFalse(out["recommendations"])
                    self.assertFalse(s.seen)
                    self.assertIn(name, out["text"])
                    self.assertIn("2000", out["text"])
                    self.assertEqual(out["text"].count("?"), 1)
                    out = r.respond("Yes, all of them.", "x")
                    self.assertTrue(s.seen)
                    self.assertEqual((s.year_min, s.year_max), (2000, 2009))
                    self.assertTrue(all(r.catalog[n]["features"][role] for n in s.seen))

    def test_praise_does_not_confirm_watched_scope(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("I watched all of them", "x")
        out = r.respond("yes, he is good!", "x")
        s = r.session("x")
        self.assertFalse(s.seen)
        self.assertFalse(out["recommendations"])
        self.assertIn("Rowan Music", out["text"])
        self.assertIn("seen", out["text"])

    def test_rejecting_all_scope_accepts_specific_seen_title_without_liking_it(self):
        r = self.engine()
        r.respond("Recommend movies directed by Mira Lane from the 2000s", "x")
        r.respond("I already watched all of them", "x")
        r.respond("No, only some.", "x")
        out = r.respond("Seed Alpha", "x")
        s = r.session("x")
        self.assertIn(WD.Q1001, s.seen)
        self.assertNotIn(WD.Q1001, s.liked)
        self.assertNotIn(str(WD.Q1001), [x["uri"] for x in out["recommendations"]])

    def test_generic_all_without_list_asks_for_seen_titles(self):
        r = self.engine()
        r.respond("Recommend horror movies", "x")
        out = r.respond("I've seen all of them. Recommend something different", "x")
        self.assertFalse(out["recommendations"])
        self.assertIn("seen", out["text"])
        out = r.respond("Seed Beta", "x")
        self.assertIn(WD.Q1002, r.session("x").seen)
        self.assertFalse(r.session("x").liked)
        self.assertTrue(out["recommendations"])

    def test_explicit_entire_composer_filmography_excludes_unshown_films(self):
        for feedback in [
            "I've watched all his films",
            "I have seen her entire filmography",
            "I've seen every film he scored",
        ]:
            with self.subTest(feedback=feedback):
                r = self.engine()
                r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
                r.respond("Any genre is fine", "x")
                r.respond(feedback, "x")
                s = r.session("x")
                self.assertTrue(r.inverse[("composer", WD.Q203)] <= s.seen)
                self.assertNotIn(WD.Q1006, s.seen)

    def test_person_praise_uses_current_person_and_keeps_constraints(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        out = r.respond("yes, he is good!", "x")
        self.assertEqual(out["status"], "clarification")
        self.assertIn("Rowan Music", out["text"])
        self.assertIn("composer", out["text"])
        out = r.respond("Yes", "x")
        self.assertTrue(out["recommendations"])
        self.assertEqual(r.session("x").people["composer"], {WD.Q203})
        self.assertTrue(all(2000 <= x["year"] <= 2009 for x in out["recommendations"]))

    def test_title_in_answer_to_person_question_needs_intent(self):
        r = self.engine()
        r.respond("Recommend movies directed by Mira Lane from the 2000s", "x")
        r.respond("yes, he is good!", "x")
        out = r.respond("Seed Alpha", "x")
        s = r.session("x")
        self.assertEqual(out["status"], "clarification")
        self.assertFalse(s.liked | s.seen)
        self.assertIn("Seed Alpha", out["text"])
        out = r.respond("I enjoyed it and want something similar", "x")
        self.assertIn(WD.Q1001, s.liked)
        self.assertTrue(out["recommendations"])
        self.assertNotIn(str(WD.Q1001), [x["uri"] for x in out["recommendations"]])

    def test_title_can_be_marked_watched_without_being_a_positive_seed(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("yes, he is good!", "x")
        r.respond("Seed Alpha", "x")
        r.respond("I've seen it but didn't like it", "x")
        s = r.session("x")
        self.assertIn(WD.Q1001, s.disliked)
        self.assertNotIn(WD.Q1001, s.liked)

    def test_bare_yes_does_not_choose_title_intent(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("yes, he is good!", "x")
        r.respond("Seed Alpha", "x")
        out = r.respond("yes", "x")
        self.assertFalse(out["recommendations"])
        self.assertFalse(r.session("x").liked | r.session("x").seen)

    def test_new_request_clears_pending_scope_and_person_reference(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("I already watched all of them", "x")
        r.respond("Recommend horror movies", "x")
        out = r.respond("yes, he is good!", "x")
        s = r.session("x")
        self.assertNotIn("Rowan Music", out["text"])
        self.assertFalse(s.people)
        self.assertFalse(s.seen)
        self.assertIsNone(s.year_min)

    def test_model_cannot_invent_all_watched_from_person_praise(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        with patch(
            "movieqa.recommendations.extract_update",
            return_value={"watched_all": True, "accept_focus": True},
        ):
            out = r.respond("I think he is really good", "x")
        self.assertFalse(out["recommendations"])
        self.assertFalse(r.session("x").seen)

    def test_no_seen_feedback_still_recommends_and_all_after_list_still_pivots(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        out = r.respond("I have not seen any of them", "x")
        self.assertTrue(out["recommendations"])
        old = set(r.session("x").last)
        out = r.respond("I've already seen all of them", "x")
        self.assertTrue(old <= r.session("x").seen)
        self.assertIn("Lina West", out["text"])
        out = r.respond("``` yes, she is good! ```", "x")
        self.assertTrue(out["recommendations"])
        self.assertFalse(old & set(r.session("x").last))

    def test_named_whole_filmography_claim_works_without_a_previous_list(self):
        r = self.engine()
        r.respond("Recommend drama movies from the 2000s", "x")
        r.respond("I have seen every movie scored by Rowan Music", "x")
        self.assertTrue(r.inverse[("composer", WD.Q203)] <= r.session("x").seen)

    def test_person_question_can_resolve_a_film_credit(self):
        r = self.engine()
        r.respond("Recommend drama movies", "x")
        r.respond("yes, she is good", "x")
        r.respond("Seed Alpha", "x")
        out = r.respond("I meant its actor", "x")
        self.assertIn("Lina West", out["text"])
        self.assertFalse(r.session("x").liked)
        out = r.respond("Yes", "x")
        self.assertTrue(out["recommendations"])
        self.assertEqual(r.session("x").people["cast"], {WD.Q202})

    def test_no_unrelated_relaxation_is_accepted_by_person_confirmation(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music maximum 5 minutes", "x")
        r.respond("yes, he is good", "x")
        r.respond("yes", "x")
        self.assertEqual(r.session("x").runtime_max, 5)
        self.assertEqual(r.session("x").people["composer"], {WD.Q203})

    def test_pending_scope_is_isolated_between_rooms(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("I watched all of them", "x")
        r.respond("Recommend horror movies", "y")
        out = r.respond("Any era is fine", "y")
        self.assertTrue(out["recommendations"])
        self.assertFalse(r.session("y").seen)
        self.assertFalse(r.session("x").seen)

    def test_ambiguous_title_keeps_intent_pending_after_year_resolution(self):
        from rdflib import Literal
        from rdflib.namespace import RDFS
        from movieqa import FactualMovieQA
        from movieqa.recommendations import Recommendations
        from movieqa.schema import WDT

        r = self.engine()
        g = r.graph
        g.remove((WD.Q1006, RDFS.label, None))
        g.add((WD.Q1006, RDFS.label, Literal("Seed Alpha", lang="en")))
        g.remove((WD.Q1006, WDT.P577, None))
        g.add((WD.Q1006, WDT.P577, Literal("1994-01-01")))
        r = Recommendations(FactualMovieQA(g, entity_backend="rules"), r.llm)
        r.respond("Recommend movies scored by Rowan Music", "x")
        r.respond("yes, he is good", "x")
        out = r.respond("Seed Alpha", "x")
        self.assertIn("Which version", out["text"])
        out = r.respond("1994", "x")
        self.assertIn("enjoy", out["text"])
        self.assertFalse(r.session("x").liked | r.session("x").seen)
        r.respond("I liked it", "x")
        self.assertIn(WD.Q1006, r.session("x").liked)

    def test_scope_confirmation_paraphrases(self):
        for reply in [
            "Yes, I have watched all of them",
            "Exactly",
            "I have seen them all",
            "All of them",
        ]:
            with self.subTest(reply=reply):
                r = self.engine()
                r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
                r.respond("I watched all of them", "x")
                r.respond(reply, "x")
                self.assertTrue(r.inverse[("composer", WD.Q203)] <= r.session("x").seen)

    def test_partial_seen_confirmation_does_not_exclude_everything(self):
        r = self.engine()
        r.respond("Recommend movies scored by Rowan Music from the 2000s", "x")
        r.respond("I watched all of them", "x")
        out = r.respond("I have seen only some of them, not all", "x")
        self.assertFalse(r.session("x").seen)
        self.assertFalse(out["recommendations"])

    def test_watched_named_seeds_is_not_an_all_watched_claim(self):
        from movieqa.recommendation_discourse import resolve_feedback

        for text in [
            "I watched Seed Alpha and Seed Beta and really liked them. Recommend similar movies.",
            "I have seen Seed Alpha and enjoyed those films.",
        ]:
            with self.subTest(text=text):
                r = self.engine()
                r._load()
                s = r.session("x", True)
                u = r._parse(text, s)
                resolve_feedback(r, s, text, u)
                self.assertFalse(u["watched_all"])
                self.assertIsNone(s.dialogue)

    def test_all_inside_a_film_title_does_not_mean_entire_filmography(self):
        from movieqa.recommendation_discourse import resolve_feedback

        r = self.engine()
        r._load()
        s = r.session("x", True)
        u = r._parse("I watched Seed Alpha and enjoyed it", s)
        with patch.object(r, "_title", return_value="All Those Days"):
            resolve_feedback(r, s, "I watched All Those Days and enjoyed it", u)
        self.assertFalse(u["watched_all"])
        self.assertIsNone(s.dialogue)
