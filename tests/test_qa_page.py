"""Search it's sentence about the copy Clarity keeps. Shown before the click, it names no
folder from the default name, since the box can hold any name. Two browser checks of this
feature are in test_browser_search.py: a new chat with these documents shows no "Not kept"
notice, and the notice for a replaced document is a status, with no "!". Made-up documents,
scratch roots."""

from __future__ import annotations

from tests.test_web_search_it import get, make, root, search_option, text_of  # noqa: F401
from tests.test_web_upload import upload

COPY = (
    "Clarity keeps a copy in local/documents/, under the name in the box. A document that "
    "already has that name is replaced."
)


def test_the_copy_sentence_names_no_folder_from_the_default_name(root, make):  # noqa: F811
    client, _ = make()
    said = []
    for name in ("herons.md", "glossary.md"):  # a free name, then a taken one
        upload_id = upload(client, b"## Heron\nTall.\n", name).json()["upload"]
        said.append(text_of(search_option(get(client, "attach", upload=upload_id))))
    for sentence in said:
        assert COPY in sentence, sentence
        assert "local/documents/herons/" not in sentence
        assert "local/documents/glossary/" not in sentence
