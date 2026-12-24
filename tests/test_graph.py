# ABOUTME: Tests for the wiki-link graph that enables relationship-aware boosting.
# ABOUTME: Validates bidirectional links and multi-hop neighbor discovery.

import pytest

from vault_recommender.graph import LinkGraph, build_graph
from vault_recommender.parser import ParsedNote, parse_note


class TestLinkGraph:
    """Test the wiki-link graph structure and traversal."""

    def _make_graph(self) -> LinkGraph:
        """Build a small test graph: A -> B -> C, A -> D."""
        graph = LinkGraph()
        graph.add_note("notes/a.md", ["notes/b", "notes/d"])
        graph.add_note("notes/b.md", ["notes/c"])
        graph.add_note("notes/c.md", [])
        graph.add_note("notes/d.md", [])
        return graph

    def test_direct_link_detected(self):
        graph = self._make_graph()
        assert graph.are_linked("notes/a.md", "notes/b.md")

    def test_reverse_link_detected(self):
        graph = self._make_graph()
        # B doesn't link to A, but A links to B — should still be "linked"
        assert graph.are_linked("notes/b.md", "notes/a.md")

    def test_unlinked_notes(self):
        graph = self._make_graph()
        assert not graph.are_linked("notes/c.md", "notes/d.md")

    def test_1hop_neighbors(self):
        graph = self._make_graph()
        neighbors = graph.neighbors("notes/a.md", max_hops=1)
        assert "notes/b" in neighbors
        assert "notes/d" in neighbors
        assert neighbors["notes/b"] == 1

    def test_2hop_neighbors(self):
        graph = self._make_graph()
        neighbors = graph.neighbors("notes/a.md", max_hops=2)
        # C is 2 hops from A (through B)
        assert "notes/c" in neighbors
        assert neighbors["notes/c"] == 2

    def test_build_graph_from_parsed_notes(self):
        notes = [
            ParsedNote(path="x.md", body="", wiki_links=["y"]),
            ParsedNote(path="y.md", body="", wiki_links=["z"]),
        ]
        graph = build_graph(notes)
        assert graph.are_linked("x.md", "y.md")
        assert not graph.are_linked("x.md", "z.md")


class TestLinkResolution:
    """Links resolve to the note they name, wherever it is in the vault."""

    def _linked_from(self, source: str, link: str, *others: str) -> set[str]:
        """Return which of the other notes the source note ends up linked to."""
        notes = [parse_note(f"[[{link}]]", path=source)]
        notes += [parse_note("", path=path) for path in others]
        graph = build_graph(notes)
        return {path for path in others if graph.are_linked(source, path)}

    @pytest.mark.parametrize(
        "link",
        [
            "b",
            "b.md",
            "B",
            "deep/b",
            "areas/deep/b",
            "b#Heading",
            "b#^block-id",
            "b|shown as",
            "b\\|shown in a table",
        ],
    )
    def test_link_reaches_note_in_subdirectory(self, link):
        linked = self._linked_from("journal/a.md", link, "areas/deep/b.md")
        assert linked == {"areas/deep/b.md"}

    def test_partial_path_must_match_whole_folder_names(self):
        assert self._linked_from("a.md", "deep/b", "too-deep/b.md") == set()

    @pytest.mark.parametrize(
        ("others", "expected"),
        [
            (("B.md", "b.md"), "b.md"),
            (("b.md", "areas/b.md"), "b.md"),
            (("a/b.md", "areas/b.md"), "areas/b.md"),
            (("x/y/b.md", "z/b.md"), "z/b.md"),
            (("y/b.md", "x/b.md"), "x/b.md"),
        ],
        ids=["exact-case", "exact-path", "same-folder", "shallowest", "alphabetical"],
    )
    def test_shared_filename_resolves_to_one_note(self, others, expected):
        assert self._linked_from("areas/a.md", "b", *others) == {expected}

    def test_heading_link_within_a_note_is_not_a_connection(self):
        graph = build_graph(
            [
                parse_note("[[#Intro]]", path="x/a.md"),
                parse_note("[[#Intro]]", path="y/c.md"),
            ]
        )
        assert graph.neighbors("x/a.md") == {}

    def test_notes_sharing_an_unwritten_link_are_two_hops_apart(self):
        notes = [
            parse_note("[[unwritten]]", path="x/a.md"),
            parse_note("[[unwritten]]", path="y/c.md"),
        ]
        assert build_graph(notes).neighbors("x/a.md")["y/c"] == 2
