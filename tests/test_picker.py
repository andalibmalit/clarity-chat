"""The picker's two screens, drawn from /profiles on the shipped files: the model list, with
the models' sizes and the mark, and a model's screen, its profiles, with the filter box,
the fetch notice and the profiles that don't load. The page's keys and focus are in
tests/test_browser_picker.py."""

import copy
import html
import re
import shutil
from pathlib import Path

import pytest

from clarity_chat import profiles, web
from clarity_chat.models import profiles_result
from tests.test_shortlist import shipped_root, with_yours

GB8 = 8 * 1024**3  # an 8 GB Mac's memory
GPU = 11_453_251_584  # Metal's limit on a 16 GB Mac (11.5 GB)
WIDE = 64 * 1024**3  # more than any shipped model


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    """/profiles on the shipped files with profiles of yours, every model fetched, and
    memory that marks nothing: each test copies it and changes what it needs."""
    root = with_yours(shipped_root(tmp_path_factory.mktemp("root")))
    result = profiles_result(root)
    shutil.rmtree(root)
    for row in result["profiles"]:
        row["fetched"] = row["error"] is None
    result["memory_bytes"], result["gpu_limit_bytes"] = WIDE, None
    return result


@pytest.fixture
def frame(shipped):
    return copy.deepcopy(shipped)


def models_of(result, current=None):
    return {
        m["key"]: m for s in web.picker_screens(result, current)["sections"] for m in s["models"]
    }


def model(result, key, current=None):
    found = models_of(result, current)
    assert key in found, sorted(found)
    return found[key]


def find(pattern: str, text: str, group: int = 0) -> str:
    match = re.search(pattern, text)
    assert match, pattern
    return match.group(group)


def menu(result, current=None):
    return web.templates.get_template("pickmenu.html").render(
        **web.picker_view(result, current, in_chat=current is not None)
    )


def screen(fragment: str, screen_id: str) -> str:
    """One screen's markup."""
    assert f'id="{screen_id}"' in fragment, screen_id
    start = fragment.index(f'id="{screen_id}"')
    end = fragment.find('<div class="pk-screen"', start)
    return fragment[start : end if end > 0 else None]


def unfetch(result, *names):
    for row in result["profiles"]:
        if row["name"] in names or (not names and row["error"] is None):
            row["fetched"] = False


def rows_of(model):
    return [r for g in model["groups"] for r in g["rows"]]


# --- the model list


def test_the_model_list_gives_the_models_in_order_with_their_sizes(frame):
    screens = web.picker_screens(frame)
    found = [
        (s["heading"], [(m["name"], m["size"]) for m in s["models"]]) for s in screens["sections"]
    ]
    assert found == [
        (
            None,
            [
                ("Gemma 4 E4B", "4.6 to 16.0 GB"),
                ("OLMo 3 7B", "14.6 GB"),
                ("Llama 3.1 8B", "16.1 GB"),
                ("Qwen3 8B", "16.4 GB"),
                ("gpt-oss-20b", "13.8 GB"),
            ],
        ),
        ("Your models", [("wren-7b-chat", None)]),  # its size isn't in a lock
        ("Test model", [("SmolLM2 135M", "0.3 GB")]),
    ]
    fragment = screen(menu(frame), "pk-models")
    assert re.findall(r'<span class="pk-size">([^<]*)</span>', fragment) == [
        "4.6 to 16.0 GB",
        "14.6 GB",
        "16.1 GB",
        "16.4 GB",
        "13.8 GB",
        "0.3 GB",
    ]
    assert re.findall(r'<div class="pk-sec" aria-hidden="true">([^<]*)</div>', fragment) == [
        "Your models",
        "Test model",
    ]


def test_a_model_is_marked_only_when_every_profile_is(frame):
    frame["memory_bytes"] = GB8
    found = {key: m["marked"] for key, m in models_of(frame).items()}
    # Against GB8, an 8 GB Mac's memory (8.6 GB): Gemma's Q4_0 profiles (4.6 GB) fit, so the
    # model isn't marked, though its official ones (16.0 GB) are.
    assert found == {
        "gemma-4-e4b": False,
        "olmo-3-7b": True,
        "llama-3.1-8b": True,
        "qwen3-8b": True,
        "gpt-oss-20b": True,
        "wren-7b-chat": False,  # no size, no mark
        "smollm2-135m": False,
    }
    gemma = rows_of(model(frame, "gemma-4-e4b"))
    assert [(r["name"], r["marked"]) for r in gemma] == [
        ("gemma-4-e4b-official", True),
        ("gemma-4-e4b-official-think", True),
        ("gemma-4-e4b", False),
        ("gemma-4-e4b-think", False),
    ]
    mark = "larger than this computer&#39;s memory"
    unit = (
        '<span class="pk-sz"><span class="pk-size">14.6 GB</span>'
        f'<span class="stag big">{mark}</span></span>'
    )
    models = screen(menu(frame), "pk-models")
    assert unit in models and models.count('class="stag big"') == 4  # OLMo, Llama, Qwen, gpt-oss


def test_with_the_gpu_limit_the_mark_names_it(frame):
    frame["memory_bytes"], frame["gpu_limit_bytes"] = 16 * 1024**3, GPU
    found = {key: m["marked"] for key, m in models_of(frame).items()}
    assert [key for key, is_marked in found.items() if is_marked] == [
        "olmo-3-7b",
        "llama-3.1-8b",
        "qwen3-8b",
        "gpt-oss-20b",
    ]
    fragment = menu(frame)
    assert (
        '<span class="stag big">larger than Metal&#39;s recommended maximum for this Mac&#39;s '
        "GPU</span>"
    ) in fragment
    assert "larger than this computer" not in fragment


def test_nothing_is_marked_where_neither_limit_is_known(frame):
    frame["memory_bytes"] = frame["gpu_limit_bytes"] = None
    assert model(frame, "olmo-3-7b")["size"]  # sizes still show, unmarked
    assert not any(m["marked"] for m in models_of(frame).values())
    assert 'class="stag big"' not in menu(frame)


def test_the_memory_line_says_when_torch_won_t_import(frame):
    frame["torch_error"] = "No module named 'torch._C'"
    lines = re.findall(r'<p class="pk-mem">([^<]*)</p>', menu(frame))
    assert lines and {html.unescape(line).split(", so")[0] for line in lines} == {
        "Clarity couldn't import torch (No module named 'torch._C')"
    }


def test_the_model_list_counts_profiles_and_yours(frame):
    assert model(frame, "olmo-3-7b")["count"] == "11 profiles, 1 of them yours"
    assert model(frame, "gemma-4-e4b")["count"] == "4 profiles"
    assert model(frame, "gpt-oss-20b")["count"] == "1 profile"
    # On a model of your own every profile is yours, so the count doesn't say it.
    wren = next(r for r in frame["profiles"] if r["name"] == "wren-chat")
    frame["profiles"].append({**wren, "name": "wren-chat-think"})
    assert model(frame, "wren-7b-chat")["count"] == "2 profiles"
    assert "yours" not in screen(menu(frame), "pk-models").split("Your models")[1]


def test_a_model_with_one_profile_starts_it_from_the_model_list(frame):
    fragment = screen(menu(frame), "pk-models")
    button = find(r'<button [^>]*data-model="gpt-oss-20b"[^>]*>.*?</button>', fragment, 0)
    assert 'data-profile="gpt-oss-20b"' in button and "data-screen" not in button
    text = html.unescape(re.sub(r"<[^>]+>", "", button))
    assert text == (
        "gpt-oss-20b"
        + model(frame, "gpt-oss-20b")["why"]
        + "Starts gpt-oss-20b · 13.8 GB"
        + "llama.cppMXFP4, as releasedchatthinks, alwayson NDIF, checked 2026-12-06"
    )
    # The tags and the NDIF date have a line of their own, so the first line stays short:
    # "Starts NAME · size · not on this computer yet".
    starts = find(r'<span class="cnt">(.*?)</span><span class="pk-tags">', button, 1)
    assert "stag" not in starts and "NDIF" not in starts
    assert "runs on" not in fragment
    assert 'id="pk-m4"' not in menu(frame)  # no screen of its own


def test_a_one_profile_row_shows_every_value_as_profiles_does(frame):
    """A press on it starts the profile, so its row is the only place its values show
    before it starts: each one /profiles prints, as a tag. A row with a profile list leaves
    the tags to that list."""
    for row in frame["profiles"]:
        if row["name"] == "wren-chat":
            row["weights"] = "Q5_K_M, quantized"
    fragment = screen(menu(frame), "pk-models")
    tags = {}
    for key in ("gpt-oss-20b", "wren-7b-chat", "olmo-3-7b"):
        button = find(rf'<button [^>]*data-model="{key}"[^>]*>.*?</button>', fragment)
        tags[key] = [html.unescape(t) for t in re.findall(r'<span class="stag">([^<]*)<', button)]
    assert tags == {
        "gpt-oss-20b": ["llama.cpp", "MXFP4, as released", "chat", "thinks, always"],
        "wren-7b-chat": ["llama.cpp", "Q5_K_M, quantized", "chat", 'think_mode = "off"'],
        "olmo-3-7b": [],  # a profile list, so no tags here
    }


def test_a_model_with_nothing_fetched_is_greyed_and_says_so_once(frame):
    unfetch(frame, "gpt-oss-20b", "smol-chat", "smol-text")
    fragment = menu(frame)
    models = screen(fragment, "pk-models")
    smol = find(r'<button [^>]*data-model="smollm2-135m"[^>]*>', models, 0)
    gemma = find(r'<button [^>]*data-model="gemma-4-e4b"[^>]*>', models, 0)
    assert 'class="mi pk-model nf"' in smol and " nf" not in gemma
    assert models.count("<b>not on this computer yet</b>") == 2
    # The model's screen says it in the notice, not on every row.
    test_model = screen(fragment, "pk-m6")
    assert "not on this computer yet" not in test_model
    assert "isn&#39;t on this computer yet" in test_model


def test_with_nothing_fetched_the_model_rows_leave_it_to_the_note(frame):
    """The note above the list says no model is here; each row saying it again, greyed,
    made eight lines of one fact and left no row to stand out."""
    unfetch(frame)
    models = screen(menu(frame), "pk-models")
    assert 'id="picker-none"' in models
    assert "not on this computer yet" not in models
    rows = re.findall(r'class="(mi pk-model[^"]*)" data-model', models)
    assert rows == ["mi pk-model"] * len(models_of(frame))


# --- a model's screen


def test_a_model_s_screen_says_shared_values_once_without_a_caveat(frame):
    assert model(frame, "gemma-4-e4b")["shared"] == ["Instruct", "chat"]
    # Tags, as the rows draw them: a value with a comma reads as one.
    smol = ["llama.cpp", "official weights, converted to bf16"]
    assert model(frame, "smollm2-135m")["shared"] == smol
    assert model(frame, "olmo-3-7b")["shared"] is None  # backends and weights differ
    fragment = menu(frame)
    assert "unless" not in fragment
    shared = (
        '<p class="pk-common">All of these: <span class="pk-tags"><span class="stag">Instruct'
        '</span><span class="stag">chat</span></span></p>'
    )
    assert shared in screen(fragment, "pk-m0")


def test_a_model_s_screen_groups_profiles_by_checkpoint_then_yours(frame):
    olmo = model(frame, "olmo-3-7b")
    found = [(g["heading"], g["ndif"], [r["name"] for r in g["rows"]]) for g in olmo["groups"]]
    checked = "2026-12-06"
    assert [(heading, ndif) for heading, ndif, _ in found] == [
        ("Instruct", checked),
        ("Base", checked),
        ("Think", checked),
        ("Yours · 1", None),
    ]
    assert found[-1][2] == ["short-answers"]
    assert olmo["groups"][0]["line"] == "Tuned to follow instructions in a chat."
    heading = find(r'<span class="ckn">Instruct.*?</span></span>', screen(menu(frame), olmo["id"]))
    assert re.sub("<[^>]+>", "", heading) == f"Instruct · on NDIF, checked {checked}"
    gemma = model(frame, "gemma-4-e4b")
    assert [g["heading"] for g in gemma["groups"]] == [None]  # one checkpoint: no heading


def test_an_ndif_date_with_no_checkpoint_heading_shows_in_the_screens_head(frame):
    """Gemma's rows have no heading to carry a date, so its screen's head says it, as the
    terminal's model line does. OLMo's headings each carry theirs."""
    gemma = next(f for f in frame["families"] if f["family"] == "gemma-4-e4b")
    for entry in gemma["entries"]:
        entry["ndif_checked"] = "2026-12-01"
    fragment = menu(frame)
    heads = {}
    for key in ("gemma-4-e4b", "olmo-3-7b"):
        part = screen(fragment, model(frame, key)["id"])
        heads[key] = re.findall(r"On NDIF[^<]*", part[: part.index('<div class="pk-list">')])
    assert heads == {"gemma-4-e4b": ["On NDIF, checked 2026-12-01."], "olmo-3-7b": []}


def test_a_profile_row_ends_with_its_size_and_mark_as_one_unit(frame):
    frame["memory_bytes"] = GB8
    fragment = screen(menu(frame), "pk-m0")
    row = find(r'<button [^>]*data-profile="gemma-4-e4b-official"[^>]*>.*?</button>', fragment)
    name_line = find(r'<span class="pk-nm">(.*)</span></span>', row, 1)
    assert name_line.startswith(
        '<span class="pname">gemma-4-e4b-official</span><span class="pk-tags">'
    )
    assert name_line.endswith(
        '<span class="pk-sz"><span class="pk-size">16.0 GB</span>'
        '<span class="stag big">larger than this computer&#39;s memory</span></span>'
    )
    css = (Path(web.__file__).parent / "web_static" / "app.css").read_text(encoding="utf-8")
    assert re.search(r"\.pk-sz \{[^}]*white-space: nowrap", css)


def test_a_partly_fetched_model_says_which_profiles_are_missing(frame):
    unfetch(frame, "gemma-4-e4b-official", "gemma-4-e4b-official-think")
    gemma = model(frame, "gemma-4-e4b")
    assert gemma["greyed"] is False
    assert [(r["name"], r["fetched"], r["not_here"]) for r in rows_of(gemma)] == [
        ("gemma-4-e4b-official", False, True),
        ("gemma-4-e4b-official-think", False, True),
        ("gemma-4-e4b", True, False),
        ("gemma-4-e4b-think", True, False),
    ]
    fragment = screen(menu(frame), "pk-m0")
    classes = re.findall(r'<button type="button" class="([^"]*)" data-profile', fragment)
    assert classes == ["mi pk-p nf", "mi pk-p nf", "mi pk-p", "mi pk-p"]
    assert fragment.count('<span class="pk-nf">not on this computer yet</span>') == 2


def test_a_partly_fetched_model_s_screen_says_how_to_fetch_what_is_missing(frame):
    """The rows marked "not on this computer yet" can't start: the screen says how to fetch
    their weights, and only theirs, as a model with nothing fetched does."""
    unfetch(frame, "gemma-4-e4b-official", "gemma-4-e4b-official-think")
    notice = model(frame, "gemma-4-e4b")["notice"]
    assert notice == {
        "lead": None,
        "text": "The profiles marked “not on this computer yet” can't start until their weights "
        "are fetched. To fetch them, in a new terminal window, in Clarity's folder, run this "
        "line. Then open this list again.",
        "lines": [
            {"label": "official weights", "line": "uv run clarity fetch gemma-4-e4b-official"}
        ],
    }
    assert '<div class="pk-warn">' in screen(menu(frame), "pk-m0")
    assert model(frame, "olmo-3-7b")["notice"] is None  # everything fetched


def test_a_partly_fetched_model_s_screen_asks_for_no_fetch_a_start_would_refuse(frame):
    """On a 16 GB Mac, Gemma's official weights are larger than Metal's limit, so a start
    refuses them once fetched too: the screen gives no line to fetch them. A line stays when
    one profile it would fetch fits, and with only the memory known, since a larger row may
    still start."""
    unfetch(frame, "gemma-4-e4b-official", "gemma-4-e4b-official-think")
    frame["memory_bytes"], frame["gpu_limit_bytes"] = 16 * 1024**3, GPU
    gemma = model(frame, "gemma-4-e4b")
    assert all(r["marked"] for r in rows_of(gemma) if not r["fetched"])
    assert gemma["notice"] is None
    assert '<div class="pk-warn">' not in screen(menu(frame), "pk-m0")
    official = {"label": "official weights", "line": "uv run clarity fetch gemma-4-e4b-official"}
    rows = {row["name"]: row for row in frame["profiles"]}
    size = rows["gemma-4-e4b-official"]["size_bytes"]
    rows["gemma-4-e4b-official"]["size_bytes"] = GPU // 2  # this one starts once fetched
    assert (model(frame, "gemma-4-e4b")["notice"] or {}).get("lines") == [official]
    rows["gemma-4-e4b-official"]["size_bytes"] = size
    frame["memory_bytes"], frame["gpu_limit_bytes"] = 8 * 1024**3, None
    lines = model(frame, "gemma-4-e4b")["notice"]["lines"]
    assert lines == [official]


def test_the_fetch_notice_gives_a_line_per_checkpoint(frame):
    unfetch(frame)
    qwen = model(frame, "qwen3-8b")["notice"]
    assert qwen["lead"] is None  # nothing is marked
    assert qwen["text"] == (
        "Qwen3 8B isn't on this computer yet, so these can't start. To fetch it, in a new "
        "terminal window, in Clarity's folder, run the line for the checkpoint you want. "
        "Then open this list again."
    )
    assert qwen["lines"] == [
        {"label": "Post-trained", "line": "uv run clarity fetch qwen3-8b"},
        {"label": "Base", "line": "uv run clarity fetch qwen3-8b-base"},
    ]
    gemma = model(frame, "gemma-4-e4b")["notice"]
    assert "run the line for the weights you want" in gemma["text"]
    assert [c["label"] for c in gemma["lines"]] == ["official weights", "Q4_0, quantized"]
    smol = model(frame, "smollm2-135m")["notice"]
    assert "run this line." in smol["text"]
    assert smol["lines"] == [{"label": None, "line": "uv run clarity fetch smollm2-135m-instruct"}]


def test_the_fetch_notice_names_the_folder_when_it_knows_it(frame, tmp_path):
    unfetch(frame)
    profiles.set_hint_folder(tmp_path)
    try:
        notice = model(frame, "smollm2-135m")["notice"]
    finally:
        profiles.set_hint_folder(None)
    assert notice["text"].startswith(
        "SmolLM2 135M isn't on this computer yet, so these can't start. To fetch it, in a "
        "new Terminal window, run this line."
    )
    assert (
        notice["lines"][0]["line"] == f"cd {tmp_path} && uv run clarity fetch smollm2-135m-instruct"
    )


def test_the_notice_says_first_when_every_profile_is_marked(frame):
    unfetch(frame)
    frame["memory_bytes"] = GB8
    found = {key: model(frame, key) for key in ("qwen3-8b", "gemma-4-e4b")}
    assert found["qwen3-8b"]["notice"]["lead"] == (
        "Every profile here is larger than this computer's memory. They might not start, even "
        "once fetched."
    )
    assert found["gemma-4-e4b"]["notice"]["lead"] is None  # its Q4_0 profiles (4.6 GB) fit
    frame["gpu_limit_bytes"] = GPU
    assert model(frame, "qwen3-8b")["notice"]["lead"] == (
        "Every profile here is larger than Metal's recommended maximum for this Mac's GPU. "
        "Clarity won't start any of them on the GPU, even once fetched."
    )
    fragment = screen(menu(frame), "pk-m3")
    parts = [
        '<p class="pk-lead">',
        "Qwen3 8B isn&#39;t",
        "<code>uv run clarity fetch qwen3-8b</code>",
    ]
    assert all(part in fragment for part in parts)
    lead, text = fragment.index(parts[0]), fragment.index(parts[1])
    assert lead < text < fragment.index("<code>uv run clarity fetch qwen3-8b</code>")


# --- the filter


def test_the_filter_box_shows_past_eight_profiles(frame):
    mine = next(r for r in frame["profiles"] if r["name"] == "qwen3-8b")
    assert model(frame, "qwen3-8b")["filter"] is False  # six
    frame["profiles"] += [{**mine, "name": f"mine-{n}", "local": True} for n in range(2)]
    assert model(frame, "qwen3-8b")["filter"] is False  # eight
    frame["profiles"].append({**mine, "name": "mine-2", "local": True})
    assert model(frame, "qwen3-8b")["filter"] is True  # nine
    fragment = screen(menu(frame), "pk-m3")
    assert '<label for="pk-m3-filter">Filter profiles</label>' in fragment
    assert '<input type="search" id="pk-m3-filter"' in fragment
    assert "data-clear>Clear the filter</button>" in fragment
    # The box sits above the scrolling list, not in it, so it never covers a row.
    assert fragment.index('class="pk-filter"') < fragment.index('class="pk-list"')
    assert model(frame, "olmo-3-7b")["filter"] is True  # OLMo ships ten


def test_each_rows_words_hold_its_name_description_checkpoint_and_every_value(frame):
    """What the filter box searches: a row's words, with the values its model's profiles
    share, which the screen says once above the list. The page's matching is held in
    tests/test_browser_picker.py."""
    gemma = rows_of(model(frame, "gemma-4-e4b"))
    assert all("instruct" in r["words"] and "chat" in r["words"] for r in gemma)  # shared

    def kept(typed: str) -> list[str]:
        return [r["name"] for r in gemma if all(w in r["words"] for w in typed.lower().split())]

    assert kept("thinking off") == [
        "gemma-4-e4b-official",
        "gemma-4-e4b-official-think",
        "gemma-4-e4b",
    ]
    assert kept("transformers") == ["gemma-4-e4b-official", "gemma-4-e4b-official-think"]
    assert kept("Q4_0 thinking on") == ["gemma-4-e4b-think"]
    fragment = screen(menu(frame), "pk-m0")
    words = find(r'data-profile="gemma-4-e4b-think" data-words="([^"]*)"', fragment, 1)
    assert words == gemma[3]["words"].replace("'", "&#39;")


def test_a_profile_of_yours_is_found_by_the_word_on_its_heading(frame):
    """A profile of yours sits under "Yours", so typing "yours" finds it, and only it."""
    olmo = rows_of(model(frame, "olmo-3-7b"))
    assert [r["name"] for r in olmo if "yours" in r["words"].split()] == ["short-answers"]


# --- what doesn't load, a chat, nothing at all, and hostile text


def test_profiles_that_dont_load_have_their_own_screen(frame):
    fragment = menu(frame)
    models = screen(fragment, "pk-models")
    assert "Profiles that don't load (1)" in models and 'data-screen="pk-broken"' in models
    broken = screen(fragment, "pk-broken")
    # Plain text, not a button: a press could only say the same error again.
    rows = broken.split('<div class="pk-list">')[1]
    assert "<button" not in rows and "data-profile" not in rows
    assert '<div class="pk-bad">' in rows and '<span class="pname">old-draft</span>' in rows
    assert "model 'wren-6b' isn't in models.toml" in html.unescape(broken)


def test_in_a_chat_the_picker_shows_the_chats_profile(frame):
    fragment = menu(frame, current="olmo-3-7b-chat")
    assert 'aria-label="Start a new chat with"' in fragment
    models = screen(fragment, "pk-models")
    olmo = find(r'<button [^>]*data-model="olmo-3-7b"[^>]*>.*?</button>', models, 0)
    assert (
        'aria-current="true"' in olmo
        and 'In this chat: <span class="pname">olmo-3-7b-chat</span>' in olmo
    )
    assert models.count('aria-current="true"') == 1
    olmo_screen = screen(fragment, "pk-m1")
    current = re.findall(
        r'data-profile="([^"]*)" data-words="[^"]*" aria-current="true"', olmo_screen
    )
    assert current == ["olmo-3-7b-chat"]
    assert "Your current chat stays as it is." in olmo_screen
    assert "aria-current" not in menu(frame)


def test_in_a_chat_on_a_one_profile_model_its_row_names_the_profile_once(frame):
    models = screen(menu(frame, current="gpt-oss-20b"), "pk-models")
    button = find(r'<button [^>]*data-model="gpt-oss-20b"[^>]*>.*?</button>', models, 0)
    text = html.unescape(re.sub(r"<[^>]+>", "", button)).removeprefix("gpt-oss-20b")
    assert text == (
        model(frame, "gpt-oss-20b")["why"]
        + "In this chat: gpt-oss-20b · 13.8 GB"
        + "llama.cppMXFP4, as releasedchatthinks, alwayson NDIF, checked 2026-12-06✓"
    )


def test_with_no_profiles_the_picker_says_where_they_come_from(frame):
    frame["profiles"], frame["families"] = [], []
    fragment = menu(frame)
    assert (
        "There are no profiles to start. Clarity reads them from profiles/ and local/profiles/."
        in fragment
    )
    assert "data-model" not in fragment


def test_the_picker_shows_hostile_text_as_text(frame):
    hostile = '<img src=x onerror="alert(1)">'
    gemma = next(f for f in frame["families"] if f["family"] == "gemma-4-e4b")
    gemma["why"] = gemma["name"] = hostile
    row = next(r for r in frame["profiles"] if r["name"] == "gemma-4-e4b")
    row["description"] = hostile
    fragment = menu(frame)
    assert "<img" not in fragment and "&lt;img src=x" in fragment
