"""Compare's cards on a thinking model, offline: each card's reasoning in a closed disclosure
above its answer, as in the thread, and the pair's note when two replies' reasoning differs.

The fake backend writes made-up replies in gpt-oss's shape on a made-up tokenizer that holds
its markers (tests/conftest.py).
"""

from __future__ import annotations

import re

from tests.test_web_reasoning import HARMONY, ICONS, chat_with, result, served
from tests.test_web_shell import get_view


def compared(client, regen: str = "same") -> tuple[dict, str]:
    """Two replies to one message, the second under another temperature with the same seed
    (or, with `regen=""`, another seed and the same settings): Compare's result and view."""
    result(client, "say", "Hello")
    if regen:
        result(client, "set", "temperature 1.2")  # above the default 1.0: the made order
    result(client, "regen", regen)
    found = result(client, "compare")
    return found, get_view(client, f"compare?call={found['replies'][-1]['call_id']}")


def card(fragment: str, call: str) -> str:
    """A card's markup by its call, up to the next card, as the server sends it (escaped)."""
    start = fragment.index(f'data-call="{call}"')
    end = fragment.find('<div class="card"', start)
    return fragment[start : end if end > 0 else None]


def disclosure(reasoning: str, tokens: int) -> str:
    return (
        f'<details class="reasoning"><summary>{ICONS}Reasoning '
        f'<span class="n">· {tokens} tokens</span></summary>'
        f'<div class="rsn">{reasoning}</div></details>'
    )


def test_a_card_has_its_reply_s_reasoning_closed_above_its_answer(fetched_root, harmony_tokenizer):
    first = HARMONY.format(reasoning="Made-up <b>way</b>\x07.", answer="Made-up answer.")
    second = HARMONY.format(reasoning="Made-up <b>way</b>\x07.", answer="Made-up answers.")
    with served(fetched_root, harmony_tokenizer, [first, second]) as client:
        chat_with(client)
        found, fragment = compared(client)
        turns = {t["call_id"]: t for t in result(client, "state")["turns"] if t.get("call_id")}
    assert 'class="cmp-grid"' in fragment  # matched seeds: the cards line up in a row
    assert len(found["replies"]) == 2
    for reply in found["replies"]:
        # Compare's result holds what the thread's turn holds.
        assert reply.get("reasoning") == "Made-up <b>way</b>\x07."
        assert (reply.get("reasoning_tokens") or 0) > 0
        if reply["call_id"] in turns:
            assert reply["reasoning_tokens"] == turns[reply["call_id"]]["reasoning_tokens"]
        drawn = card(fragment, reply["call_id"])
        shown = disclosure("Made-up &lt;b&gt;way&lt;/b&gt;⟨U+0007⟩.", reply["reasoning_tokens"])
        assert shown in drawn  # closed: no `open`; the text escaped, its controls shown
        assert drawn.index(shown) < drawn.index('<div class="msg">')
    # The answers part after "Made-up answer": the cut is in the answer, as before.
    assert 'Made-up answer<span class="split">' in fragment


def test_a_grid_card_shows_its_own_reply_s_reasoning(fetched_root, harmony_tokenizer):
    """Matched seeds line the cards up in a row; each column's disclosure is its own reply's,
    not the first column's."""
    first = HARMONY.format(reasoning="One way.", answer="Made-up answer.")
    second = HARMONY.format(reasoning="Two ways.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [first, second]) as client:
        chat_with(client)
        found, fragment = compared(client)
    assert 'class="cmp-grid"' in fragment
    drawn = [
        (
            reply["reasoning"],
            f'<div class="rsn">{reply["reasoning"]}</div>' in card(fragment, reply["call_id"]),
        )
        for reply in found["replies"]
    ]
    assert drawn == [("One way.", True), ("Two ways.", True)]


def test_a_card_s_answer_shows_its_controls(fetched_root, harmony_tokenizer):
    """In the grid, where the answers part, and in the cards, as in the thread."""
    first = HARMONY.format(reasoning="One way.", answer="Made-up\u202e answer.")
    second = HARMONY.format(reasoning="One way.", answer="Made-up\u202e answers\u202e.")
    drawn = []
    for regen, layout in (("same", "cmp-grid"), ("", "cmp-cards")):
        with served(fetched_root, harmony_tokenizer, [first, second]) as client:
            chat_with(client)
            _, fragment = compared(client, regen)
        drawn.append((layout in fragment, "\u202e" in fragment, fragment.count("Made-up⟨U+202E⟩")))
    assert drawn == [(True, False, 2), (True, False, 2)]


def test_cards_that_only_the_seed_tells_apart_show_their_reasoning(fetched_root, harmony_tokenizer):
    first = HARMONY.format(reasoning="One way.", answer="Made-up answer.")
    second = HARMONY.format(reasoning="Two ways.", answer="Another answer.")
    with served(fetched_root, harmony_tokenizer, [first, second]) as client:
        chat_with(client)
        found, fragment = compared(client, regen="")
    assert 'class="cmp-cards"' in fragment
    for reply, reasoning in zip(found["replies"], ("One way.", "Two ways."), strict=True):
        drawn = card(fragment, reply["call_id"])
        assert disclosure(reasoning, reply.get("reasoning_tokens", 0)) in drawn


def test_a_card_without_reasoning_has_no_disclosure(fetched_root, gemma_tokenizer):
    with served(fetched_root, gemma_tokenizer, ["Made-up answer.", "Another answer."]) as client:
        chat_with(client)
        found, fragment = compared(client, regen="")
    for reply in found["replies"]:
        assert not {"reasoning", "reasoning_tokens"} & reply.keys()
    assert "Reasoning" not in fragment and "<details" not in fragment


def test_a_pair_whose_reasoning_differs_says_so_by_whether_the_answers_match(
    fetched_root, harmony_tokenizer
):
    same = (
        HARMONY.format(reasoning="One way.", answer="Made-up answer."),
        HARMONY.format(reasoning="Two ways.", answer="Made-up answer."),
    )
    other = (
        HARMONY.format(reasoning="One way.", answer="Made-up answer."),
        HARMONY.format(reasoning="Two ways.", answer="Another answer."),
    )
    for replies, note in (
        (same, "the same answer; the reasoning differs"),
        (other, "the reasoning differs, so the answers aren’t marked"),
    ):
        with served(fetched_root, harmony_tokenizer, list(replies)) as client:
            chat_with(client)
            found, fragment = compared(client)
        (pair,) = found["pairs"]
        assert pair["reasoning_differs"] is True and pair["first_different_char"] is None
        assert f'<span class="note">{note}</span>' in card(fragment, pair["b"])
        assert "split" not in card(fragment, pair["b"])  # nothing is cut


def test_a_pair_sorted_against_its_made_order_keeps_its_note_and_cut(
    fetched_root, harmony_tokenizer
):
    """At a lower temperature the later reply heads the first column; the earlier one, in the
    second, carries the pair's note, or its answer is cut where the answers part."""
    one = HARMONY.format(reasoning="One way.", answer="Made-up answer.")
    for second, shown in (
        (HARMONY.format(reasoning="Two ways.", answer="Made-up answer."), "the reasoning differs"),
        (HARMONY.format(reasoning="One way.", answer="Made-up answers."), "split"),
    ):
        with served(fetched_root, harmony_tokenizer, [one, second]) as client:
            chat_with(client)
            result(client, "say", "Hello")
            result(client, "set", "temperature 0.1")
            result(client, "regen", "same")
            found = result(client, "compare")
            fragment = get_view(client, f"compare?call={found['replies'][0]['call_id']}")
        (pair,) = found["pairs"]
        heads = re.findall(r'<span class="colh" role="columnheader">([^<]*)<', fragment)
        made_first = found["groups"][0]["settings"]["temperature"]
        assert heads == ["Temperature 0.1", f"Temperature {made_first!r}"]
        assert shown in card(fragment, pair["a"]) and shown not in card(fragment, pair["b"])


def test_a_card_with_reasoning_and_no_answer_says_why(fetched_root, harmony_tokenizer):
    """The thread's no-answer box, under the card's empty answer; the foot still says how it
    stopped."""
    reply = HARMONY.format(reasoning="Made-up reasoning.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply, reply]) as client:
        chat_with(client, max_tokens=40)
        found, fragment = compared(client, regen="")
    box = '<p class="noanswer">The reply stopped at the token limit before its answer began.</p>'
    for reply in found["replies"]:
        assert (reply["text"], reply["stop_type"]) == ("", "limit")
        drawn = card(fragment, reply["call_id"])
        assert '<div class="msg"></div>' + box in drawn
        assert "stopped at the token limit" in drawn.split(box)[1]  # the foot, as before
