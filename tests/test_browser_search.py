"""Search it, Replace and the Searching chooser in a real browser, each
sending its command and drawing the result from /state. Made-up documents only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import json
import shutil

import pytest

from clarity_chat.documents import library_add, library_documents
from tests.test_browser import fits_above, open_clarity, pick, settled, until
from tests.test_browser_attach import choose, clarity  # noqa: F401

pytestmark = pytest.mark.browser

GLOSSARY = b"## Wren\nThe wren is a small brown bird.\n\n## Dipper\nIt walks under water.\n"


def chat(page, redirect) -> None:
    open_clarity(page, redirect)
    pick(page, "chat")
    page.wait_for_selector("#thread .intro")


def test_search_it_adds_the_file_and_searches_it(clarity, page, fetched_root):  # noqa: F811
    redirect, _ = clarity
    chat(page, redirect)
    choose(page, "herons.md", b"## Heron\nTall.\n\n## Egret\nWhite.\n")
    page.wait_for_selector("#attach-search")
    page.click("#attach-search")
    assert page.inner_text("[data-action=attach-add]") == "Search it"
    page.click("[data-action=attach-add]")
    page.wait_for_selector("#notice:has-text('from your next message')")
    assert "This chat searches herons from your next message." in page.inner_text("#notice")
    assert [d["name"] for d in library_documents(fetched_root)] == ["herons"]
    assert "Searching: 1 document" in page.inner_text("#search-button")
    page.click("#search-button")
    page.wait_for_selector("#search-menu:not([hidden])")
    assert page.get_attribute("#search-menu [data-name=herons]", "aria-checked") == "true"


def test_a_taken_name_is_replaced(clarity, page, fetched_root):  # noqa: F811
    library_add(fetched_root, GLOSSARY, "glossary.md")
    redirect, _ = clarity
    chat(page, redirect)
    choose(page, "glossary.md", b"## Owl\nMade-up.\n")
    page.wait_for_selector("#attach-search")
    page.click("#attach-search")
    assert "A document that already has that name is replaced." in page.inner_text(
        "#attach-search-note"
    )
    page.click("[data-action=attach-add]")
    page.wait_for_selector("#notice:has-text('from your next message')")
    assert page.inner_text("#notice").strip() == (  # said again after Add, as a status: no "!"
        "Clarity replaced glossary in your documents with this file. This chat searches "
        "glossary from your next message."
    )
    (doc,) = library_documents(fetched_root)
    assert doc["original"] == "glossary.md" and doc["parts"] == 1


def test_a_name_typed_in_the_box_keeps_both(clarity, page, fetched_root):  # noqa: F811
    library_add(fetched_root, GLOSSARY, "glossary.md")
    redirect, _ = clarity
    chat(page, redirect)
    choose(page, "glossary.md", b"## Owl\nMade-up.\n")
    page.wait_for_selector("#attach-search")
    page.click("#attach-search")
    assert page.input_value("#attach-search-name") == "glossary"  # filled in
    page.fill("#attach-search-name", "owls")
    page.click("[data-action=attach-add]")
    page.wait_for_selector("#notice:has-text('This chat searches owls')")
    assert "replaced" not in page.inner_text("#notice")
    assert sorted(d["name"] for d in library_documents(fetched_root)) == ["glossary", "owls"]


def test_unticking_a_missing_document_lets_send_go(clarity, page, fetched_root):  # noqa: F811
    library_add(fetched_root, GLOSSARY, "glossary.md")
    path = fetched_root / "profiles" / "chat.toml"
    path.write_text(path.read_text(encoding="utf-8") + '\nsearch = ["glossary"]\n')
    redirect, backend = clarity
    chat(page, redirect)
    shutil.rmtree(fetched_root / "local/documents/glossary")
    page.fill("#message", "Tell me about the wren")
    page.click("#send")
    page.wait_for_selector("#thread .problem")
    page.click("#search-button")
    page.wait_for_selector("#search-menu:not([hidden])")
    assert "! Missing" in page.inner_text("#search-menu")
    page.click("#search-menu [data-name=glossary]")
    page.wait_for_selector("#search-button:has-text('Searching: no documents')")
    page.keyboard.press("Escape")
    page.fill("#message", "Tell me again")
    page.click("#send")
    page.wait_for_selector("#thread .turn.assistant")
    assert backend.calls


def searching_chat(page, redirect, fetched_root) -> None:
    library_add(fetched_root, GLOSSARY, "glossary.md")
    path = fetched_root / "profiles" / "chat.toml"
    path.write_text(path.read_text(encoding="utf-8") + '\nsearch = ["glossary"]\n')
    chat(page, redirect)


def test_from_documents_opens_its_list_and_details(clarity, page, fetched_root):  # noqa: F811
    redirect, backend = clarity
    searching_chat(page, redirect, fetched_root)
    backend.replies, backend.piece_delay = [" Slowly," * 8], 0.3
    page.fill("#message", "Tell me about the wren")
    page.click("#send")
    # The parts are found before the call: the line shows while the reply is written.
    page.wait_for_selector(".writing-found [data-action=found]")
    page.click(".writing-found [data-action=found]")  # opened while written, kept open after
    reply = "#thread .turn.assistant:not(.writing-found)"
    page.wait_for_selector(f"{reply} .found .parts:not([hidden])")
    line = page.locator(f"{reply} [data-action=found]")
    # A flex row: innerText puts its items on lines of their own.
    assert " ".join(line.inner_text().split()).startswith("From documents · 1 part · ")
    assert 'glossary · "Wren"' in page.inner_text("#thread .found .parts")
    page.click("#thread .found [data-section=documents]")
    page.wait_for_selector("#panel details[data-key=documents][open]")
    assert "Words searched" in page.inner_text("#panel details[data-key=documents]")


def test_a_refused_send_s_stop_searching_it_lets_send_go(clarity, page, fetched_root):  # noqa: F811
    redirect, backend = clarity
    searching_chat(page, redirect, fetched_root)
    shutil.rmtree(fetched_root / "local/documents/glossary")
    page.fill("#message", "Tell me about the wren")
    page.click("#send")
    page.wait_for_selector("#thread .problem.refused")
    assert page.inner_text("#thread .problem.refused").startswith("! Nothing was sent.")
    page.click("#thread .problem.refused [data-action=refused-stop]")
    page.wait_for_selector("#thread .problem.refused", state="detached")
    page.fill("#message", "Tell me again")
    page.click("#send")
    page.wait_for_selector("#thread .turn.assistant")
    assert backend.calls


def test_new_chat_with_these_documents_starts_one_that_searches_them(clarity, page, fetched_root):  # noqa: F811
    """Search it, a big attachment and its reply,
    a long message refused for the context, then the button. The new chat searches the
    documents, and no "Not kept" notice says otherwise."""
    redirect, backend = clarity
    chat(page, redirect)  # the profile searches nothing: the chat's list is Search it's
    choose(page, "glossary.md", GLOSSARY)
    page.wait_for_selector("#attach-search")
    page.click("#attach-search")
    page.click("[data-action=attach-add]")
    page.wait_for_selector("#notice:has-text('from your next message')")
    choose(page, "big.md", b"".join(b"Made-up line %d.\n" % n for n in range(60)))
    page.wait_for_selector("#attach-sheet [role=radiogroup]")
    page.click("[data-action=attach-add]")
    page.wait_for_selector("#chips .chip")
    page.fill("#message", "Tell me about the wren")
    page.click("#send")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    backend._n_ctx = 60  # the next message doesn't fit
    page.fill("#message", "Tell me about the dipper " * 4)
    page.click("#send")
    page.wait_for_selector("[data-action=new-with-documents]")
    backend._n_ctx = None  # the new chat starts with the usual context
    before = page.evaluate("clarity.command('state')")["result"]["conversation_id"]
    page.click("[data-action=new-with-documents]")

    def started_and_searching() -> bool:  # the button's two commands, both done
        state = page.evaluate("clarity.command('state')")["result"]
        names = [d["name"] for d in state["searching"]]
        return state["conversation_id"] != before and names == ["glossary"]

    until(page, started_and_searching, what="the new chat, searching glossary")
    settled(page)
    assert "Searching: 1 document" in page.inner_text("#search-button")
    assert "Not kept" not in page.inner_text("#notice")  # the list is kept


def test_a_long_searching_list_opens_inside_a_short_window(clarity, page, fetched_root):  # noqa: F811
    """The Searching list opens up from the message box, as the picker does."""
    names = [f"notes{n:02}" for n in range(14)]
    for name in names:
        library_add(fetched_root, GLOSSARY, f"{name}.md")
    path = fetched_root / "profiles" / "chat.toml"
    path.write_text(path.read_text(encoding="utf-8") + f"\nsearch = {json.dumps(names)}\n")
    page.set_viewport_size({"width": 1280, "height": 420})
    redirect, _ = clarity
    chat(page, redirect)
    page.click("#search-button")
    page.wait_for_selector("#search-menu:not([hidden])")
    fits_above(page, "#search-menu")


def test_a_chooser_whose_read_fails_says_so_and_shows_the_list_read_last(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    redirect, _ = clarity
    searching_chat(page, redirect, fetched_root)
    page.route(
        "**/view/picker?*", lambda route: route.fulfill(status=500, body="A made-up refusal.")
    )
    page.click("#search-button")
    page.wait_for_selector("#search-menu:not([hidden])")
    said = page.text_content("#search-menu .pk-reading")
    assert (
        said
        == "The documents couldn't be read again, so this is the list read last: A made-up refusal."
    )
    assert "glossary" in page.inner_text("#search-menu")
