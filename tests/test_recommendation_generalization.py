"""Unseen synthetic entities test mechanisms, not classroom answer strings."""

import unittest
from unittest.mock import patch
from rdflib import Graph, Literal
from rdflib.namespace import RDFS
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT
from movieqa.llm import OpenWeightLLM
from movieqa.recommendations import Recommendations


class GeneralizationTests(unittest.TestCase):
    def engine(self):
        g = Graph()
        labels = {
            11424: "film",
            100: "drama film",
            101: "horror film",
            200: "Mira Lane",
            201: "Arun Reed",
            202: "Lina West",
            203: "Rowan Music",
            204: "Testland",
            205: "Otherland",
            206: "Testish",
            207: "Otherish",
            208: "Dana Lens",
        }
        for q, label in labels.items():
            g.add((WD[f"Q{q}"], RDFS.label, Literal(label, lang="en")))
        for q in (100, 101):
            g.add((WD[f"Q{q}"], WDT.P279, WD.Q11424))
        for i, title in enumerate(
            [
                "Seed Alpha",
                "Seed Beta",
                "Seed Gamma",
                "Complete Candidate",
                "Partial Candidate",
                "Actor Pivot Candidate",
            ],
            1,
        ):
            n = WD[f"Q{1000+i}"]
            g.add((n, RDFS.label, Literal(title, lang="en")))
            for p, o in [
                (WDT.P31, WD.Q11424),
                (WDT.P577, Literal("2004-01-01")),
                (WDT.P136, WD.Q100),
                (WDT.P136, WD.Q101),
                (WDT.P161, WD.Q202),
                (WDT.P2047, Literal(90)),
                (WDT.P495, WD.Q204),
                (WDT.P364, WD.Q206),
            ]:
                g.add((n, p, o))
            if i < 6:
                g.add((n, WDT.P57, WD.Q200))
            if i <= 4:
                for p, o in [
                    (WDT.P58, WD.Q201),
                    (WDT.P495, WD.Q205),
                    (WDT.P86, WD.Q203),
                    (WDT.P344, WD.Q208),
                ]:
                    g.add((n, p, o))
        return Recommendations(
            FactualMovieQA(g, entity_backend="rules"), OpenWeightLLM(use_model=False)
        )

    def seed(self, r):
        return r.respond(
            "I liked Seed Alpha, Seed Beta, and Seed Gamma. Can you recommend movies?",
            "x",
        )

    def test_all_shared_relations_and_both_countries(self):
        r = self.engine()
        self.seed(r)
        out = r.respond("Yes, keep those connections", "x")
        self.assertEqual(
            [i["title"] for i in out["recommendations"]], ["Complete Candidate"]
        )

    def test_diverse_seed_countries_languages_crews_and_years_only_share_horror(self):
        from movieqa.recommendation_policy import shared_constraints

        r = self.engine()
        g = r.graph
        for i, q in enumerate((1001, 1002, 1003)):
            n = WD[f"Q{q}"]
            for p in (
                WDT.P57,
                WDT.P58,
                WDT.P86,
                WDT.P344,
                WDT.P495,
                WDT.P364,
                WDT.P577,
                WDT.P136,
            ):
                g.remove((n, p, None))
            g.add((n, WDT.P136, WD.Q101))
            g.add((n, WDT.P577, Literal(f"{1980+i*20}-01-01")))
            for j, p in enumerate(
                (WDT.P57, WDT.P58, WDT.P86, WDT.P344, WDT.P495, WDT.P364)
            ):
                g.add((n, p, WD[f"Q{3000+i*10+j}"]))
        self.seed(r)
        self.assertEqual(shared_constraints(r, r.session("x")), {"genre": {WD.Q101}})
        out = r.respond("Any era is fine", "x")
        self.assertTrue(out["recommendations"])
        self.assertTrue(
            all(
                r.has_genre(WD[x["uri"].rsplit("/", 1)[-1]], WD.Q101)
                for x in out["recommendations"]
            )
        )
        self.assertIsNone(r.session("x").year_min)
        self.assertIsNone(r.session("x").year_max)

    def test_clarification_asks_one_missing_preference_without_connection_template(
        self,
    ):
        r = self.engine()
        out = self.seed(r)
        self.assertEqual(out["text"].count("?"), 1)
        self.assertNotIn("connection", out["text"])
        self.assertIn("Mira Lane", out["text"])

    def test_single_candidate_confirms_taste_instead_of_asking_useless_length(self):
        r = self.engine()
        out = self.seed(r)
        self.assertIn("worked on together", out["text"])
        self.assertNotIn("time", out["text"])
        self.assertNotIn("decade", out["text"])
        self.assertEqual(
            [x["title"] for x in r.respond("Yes please", "x")["recommendations"]],
            ["Complete Candidate"],
        )

    def test_same_person_multiple_credits_is_named_once(self):
        r = self.engine()
        for q in (1001, 1002, 1003, 1004):
            n = WD[f"Q{q}"]
            r.graph.remove((n, WDT.P58, None))
            r.graph.add((n, WDT.P58, WD.Q200))
            r.graph.add((n, WDT.P162, WD.Q200))
        out = self.seed(r)
        self.assertEqual(out["text"].count("Mira Lane"), 1)
        self.assertIn("wrote, directed and produced", out["text"])
        self.assertIn("Rowan Music", out["text"])
        self.assertEqual(
            [x["title"] for x in r.respond("Yes please", "x")["recommendations"]],
            ["Complete Candidate"],
        )

    def test_co_writer_is_named_without_repeating_director(self):
        r = self.engine()
        for q in (1001, 1002, 1003, 1004):
            r.graph.add((WD[f"Q{q}"], WDT.P58, WD.Q200))
        out = self.seed(r)
        self.assertIn("co-wrote them with Arun Reed", out["text"])
        self.assertEqual(out["text"].count("Mira Lane"), 1)

    def test_question_topics_and_wording_do_not_repeat_across_searches(self):
        from movieqa.recommendation_policy import (
            clarification_question,
            shared_constraints,
        )

        r = self.engine()
        self.seed(r)
        s = r.session("x")
        # Add a genuinely different decade among eligible candidates.
        r.catalog[WD.Q1005]["features"] = r.catalog[WD.Q1004]["features"].copy()
        r.catalog[WD.Q1005]["year"] = 1984
        ranked = r._rank(s)
        shared = shared_constraints(r, s)
        questions = []
        for _ in range(4):
            q = clarification_question(r, s, shared, ranked)
            questions.append(q)
            s.question_history.append("Verified introduction. " + q)
        self.assertEqual(len(set(questions)), 4)
        self.assertIn("decade", questions[0])
        self.assertNotIn("decade", questions[1])
        self.assertNotIn("era", questions[1])
        self.assertIn("era", questions[2])
        self.assertTrue(all(q.count("?") == 1 for q in questions))

    def test_first_reply_only_mentions_credits_shared_by_every_seed(self):
        r = self.engine()
        r.graph.remove((WD.Q1003, WDT.P86, WD.Q203))
        out = self.seed(r)
        self.assertNotIn("Rowan Music", out["text"])
        self.assertIn("Dana Lens", out["text"])
        self.assertEqual(out["text"].count("?"), 1)

    def test_costume_question_uses_correct_role_and_no_dangling_plural(self):
        r = self.engine()
        for q in (1001, 1002, 1003, 1004):
            n = WD[f"Q{q}"]
            for p in (WDT.P57, WDT.P58, WDT.P86, WDT.P344):
                r.graph.remove((n, p, None))
            r.graph.add((n, WDT.P162, WD.Q200))
        # The course schema uses P2515 for costume designer.
        for q in (1001, 1002, 1003, 1004):
            r.graph.add((WD[f"Q{q}"], WDT.P2515, WD.Q208))
        out = self.seed(r)
        self.assertIn("costume designer", out["text"])
        self.assertNotIn("they worked", out["text"])

    def test_short_title_at_end_of_list_is_not_silently_dropped(self):
        r = self.engine()
        r.graph.remove((WD.Q1003, RDFS.label, None))
        r.graph.add((WD.Q1003, RDFS.label, Literal("Xi", lang="en")))
        # Rebuild the index after changing a label, as it would be on startup.
        r = Recommendations(
            FactualMovieQA(r.graph, entity_backend="rules"),
            OpenWeightLLM(use_model=False),
        )
        out = r.respond(
            "I like Seed Alpha, Seed Beta, and Xi. Can you recommend movies?", "x"
        )
        self.assertEqual(r.session("x").liked, {WD.Q1001, WD.Q1002, WD.Q1003})
        self.assertIn("all three", out["text"])
        self.assertEqual(
            [x["title"] for x in r.respond("Yes please", "x")["recommendations"]],
            ["Complete Candidate"],
        )

    def test_short_movie_alias_does_not_capture_pronouns_or_runtime(self):
        r = self.engine()
        for label in ["It", "Us", "90", "AI"]:
            r.graph.add((WD.Q1003, RDFS.label, Literal(label, lang="en")))
        r = Recommendations(
            FactualMovieQA(r.graph, entity_backend="rules"),
            OpenWeightLLM(use_model=False),
        )
        r._load()
        for message in [
            "I like it",
            "Recommend something for us",
            "I like drama, maximum 90 minutes",
            "I like AI tools. Recommend a drama movie",
        ]:
            with self.subTest(message=message):
                self.assertFalse(
                    any(WD.Q1003 in nodes for _, _, _, nodes in r._mentions(message))
                )

    def test_collective_like_covers_entire_watched_title_group(self):
        r = self.engine()
        r.respond(
            "I watched Seed Alpha and Seed Beta and I really liked them, what other similar movies could I watch?",
            "x",
        )
        self.assertEqual(r.session("x").liked, {WD.Q1001, WD.Q1002})

    def test_keep_preferences_does_not_accept_pending_relaxation(self):
        r = self.engine()
        r.respond("Recommend drama movies maximum 5 minutes", "x")
        r.respond("Yes, keep those preferences", "x")
        self.assertEqual(r.session("x").runtime_max, 5)

    def test_direct_shared_genre_precedes_extra_inherited_tags(self):
        r = self.engine()
        g = r.graph
        g.add((WD.Q102, RDFS.label, Literal("crime film", lang="en")))
        for q in (110, 111, 112):
            g.add((WD[f"Q{q}"], RDFS.label, Literal(f"subtype {q} film", lang="en")))
            g.add((WD[f"Q{q}"], WDT.P279, WD.Q102))
        for movie, genre in [(1001, 110), (1002, 111), (1003, 112)]:
            g.add((WD[f"Q{movie}"], WDT.P136, WD[f"Q{genre}"]))
        self.seed(r)
        self.assertEqual(
            [
                i["title"]
                for i in r.respond("Yes, keep those connections", "x")[
                    "recommendations"
                ]
            ],
            ["Complete Candidate"],
        )

    def test_shared_subgenre_retains_its_recognizable_parent(self):
        from movieqa.recommendation_policy import shared_constraints

        r = self.engine()
        g = r.graph
        g.add((WD.Q110, RDFS.label, Literal("unusual horror subtype film", lang="en")))
        g.add((WD.Q110, WDT.P279, WD.Q101))
        for q in (1001, 1002, 1003):
            g.remove((WD[f"Q{q}"], WDT.P136, None))
            g.add((WD[f"Q{q}"], WDT.P136, WD.Q110))
        self.seed(r)
        self.assertIn(WD.Q101, shared_constraints(r, r.session("x"))["genre"])

    def test_crew_role_paraphrases(self):
        for phrase, role, name in [
            ("scored by", "composer", "Rowan Music"),
            ("with music by", "composer", "Rowan Music"),
            ("composed by", "composer", "Rowan Music"),
            ("shot by", "cinematographer", "Dana Lens"),
            ("with cinematography by", "cinematographer", "Dana Lens"),
        ]:
            with self.subTest(phrase=phrase):
                r = self.engine()
                r.respond(f"Recommend movies {phrase} {name} from the 2000s", "x")
                out = r.respond("Any genre is fine", "x")
                self.assertTrue(out["recommendations"])
                nodes = r._resolve(name)
                self.assertTrue(nodes.intersection(r.session("x").people[role]))
                for item in out["recommendations"]:
                    self.assertTrue(
                        nodes.intersection(
                            r.catalog[WD[item["uri"].rsplit("/", 1)[-1]]]["features"][
                                role
                            ]
                        )
                    )

    def test_new_composer_request_releases_previous_topic(self):
        r = self.engine()
        r.respond("Recommend horror movies from the 90s", "x")
        r.respond("maximum 60 minutes", "x")
        r.respond(
            "I like movies scored by Rowan Music from the 2000s, can you recommend something to watch?",
            "x",
        )
        s = r.session("x")
        self.assertFalse(s.genres)
        self.assertIsNone(s.runtime_max)
        self.assertEqual((s.year_min, s.year_max), (2000, 2009))
        self.assertEqual(s.people["composer"], {WD.Q203})

    def test_standalone_person_request_without_year_releases_previous_topic(self):
        r = self.engine()
        r.respond("Recommend horror movies from the 90s", "x")
        r.respond("maximum 60 minutes", "x")
        r.respond("Can you recommend movies with music by Rowan Music?", "x")
        s = r.session("x")
        self.assertFalse(s.genres)
        self.assertIsNone(s.runtime_max)
        self.assertIsNone(s.year_min)
        self.assertIsNone(s.year_max)
        self.assertEqual(s.people["composer"], {WD.Q203})
        self.assertTrue(r.respond("Any era is fine", "x")["recommendations"])

    def test_concession_allows_old_and_other_genres(self):
        for phrase in [
            "even if they are not drama movies",
            "they do not have to be drama movies",
            "not necessarily drama movies",
        ]:
            with self.subTest(phrase=phrase):
                r = self.engine()
                self.seed(r)
                with patch(
                    "movieqa.recommendations.extract_update",
                    return_value={"excluded_genres": ["drama"]},
                ):
                    out = r.respond(
                        "That is ok, I like movies he worked on " + phrase, "x"
                    )
                s = r.session("x")
                self.assertIn("genres", s.relaxed)
                self.assertFalse(s.excluded_genres)
                self.assertTrue(out["recommendations"])

    def test_composer_and_genre_pivots_preserve_period_and_seen(self):
        for request in [
            "Recommend horror movies from the 2000s",
            "Recommend movies scored by Rowan Music from the 2000s",
        ]:
            with self.subTest(request=request):
                r = self.engine()
                r.respond(request, "x")
                out = r.respond("These preferences are enough", "x")
                seen = {x["uri"] for x in out["recommendations"]}
                pivot = r.respond("I already watched all of them", "x")
                self.assertEqual(r.session("x").focus, ("cast", WD.Q202))
                out = r.respond("yes, she is good", "x")
                self.assertTrue(out["recommendations"])
                self.assertFalse(
                    seen.intersection(x["uri"] for x in out["recommendations"])
                )
                for x in out["recommendations"]:
                    self.assertTrue(2000 <= x["year"] <= 2009)

    def test_pronoun_cannot_drop_unrelated_constraint(self):
        r = self.engine()
        r.respond("Recommend drama movies", "x")
        r.respond("maximum 5 minutes", "x")
        out = r.respond("yes, he is good", "x")
        self.assertEqual(r.session("x").runtime_max, 5)
        self.assertFalse(out["recommendations"])
        self.assertIn("Which actor", out["text"])

    def test_clear_seed_request_does_not_require_model(self):
        r = self.engine()
        with patch(
            "movieqa.recommendations.extract_update",
            side_effect=AssertionError("unnecessary extraction"),
        ):
            self.seed(r)
        self.assertEqual(len(r.session("x").liked), 3)

    def test_recommendation_typo_is_still_in_scope(self):
        r = self.engine()
        self.assertTrue(r.scope("recommand me a movie", "fresh"))

    def test_no_random_fallback_when_shared_intersection_empty(self):
        r = self.engine()
        self.seed(r)
        r.respond("Yes please", "x")
        out = r.respond("I have watched Complete Candidate", "x")
        self.assertFalse(out["recommendations"])
        self.assertEqual(out["status"], "clarification")

    def test_multi_facet_relaxation_preserves_explicit_genre_and_waits_for_consent(
        self,
    ):
        r = self.engine()
        for q in (1001, 1002, 1003):
            r.graph.add((WD[f"Q{q}"], WDT.P162, WD.Q200))
            r.graph.add((WD[f"Q{q}"], WDT.P272, WD.Q209))
        self.seed(r)
        out = r.respond("I prefer horror movies", "x")
        self.assertFalse(out["recommendations"])
        self.assertEqual(r.session("x").relax, ("producer", "studio"))
        self.assertNotIn("producer", r.session("x").relaxed)
        self.assertIn("production company", out["text"])
        out = r.respond("Yes, relax those restrictions", "x")
        self.assertEqual(
            [i["title"] for i in out["recommendations"]], ["Complete Candidate"]
        )
        self.assertEqual(r.session("x").genres, {WD.Q101})
        self.assertTrue({"producer", "studio"}.issubset(r.session("x").relaxed))


if __name__ == "__main__":
    unittest.main()
