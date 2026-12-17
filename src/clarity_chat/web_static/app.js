// Clarity's page. The core: the secret, the requests, the event stream,
// the page load and the live tab. The shell: the top bar, the Clarity menu, the
// picker and the row under the message box, the first screen and a model starting, About,
// Quit, and the plain pages. The thread: sending, writing and Stop, Edit, the
// counter, Copy, Regenerate, marks and notes, and failed and refused calls. Later screens
// build on `clarity` below; THREAD holds most controls' handlers, by their data-action.
//
// Rules this file keeps (tests/test_web.py checks the first):
// - Server HTML goes into the page only through swap(); text only through textContent.
// - The page never measures text: it joins a reply by the numbers the server sends (`at`,
//   `end`, `reply_end`), since JavaScript counts UTF-16 units and the server code points.
"use strict";

const KEY_NAME = "clarity-key";
const TAB = crypto.randomUUID(); // in memory only: a duplicated tab is a new tab
const CRASH = "Clarity stopped after an unexpected error: ";

const clarity = {
  key: null, // the start's secret
  live: false,
  state: null, // the latest /state
  foundOpen: new Set(), // the "From documents" lists left open, kept on redraws
  reasoningOpen: new Set(), // the replies whose Reasoning is open, by turn ID, kept on redraws
  start: null, // the first /state's `start`: this Clarity's start
  // The reply being written, joined by numbers, and its parts on a model with a thinking
  // format; `closed` once its Reasoning has closed, when the answer started.
  writing: { k: null, text: "", end: 0, parts: null, closed: false },
  listeners: [], // screens' event handlers
  buffer: null, // events held while the page loads; null once it has
  sending: false, // this page waits for a command that writes or starts
  failedCall: null, // the last failed call's ID, from its record on the stream
  focusBox: false, // a start from the picker or New chat is running: focus to the box
  alerted: new Set(), // sentences already announced, so a redraw doesn't repeat them
  noEmbedder: false, // the last /set chose meaning without bge-m3
  following: false, // the thread follows the reply being written
  panelDrawn: null, // the open panel's last redraw, not awaited by the page's (tests await it)
  sweepPlace: null, // a running sweep's last sweep_value event: its replies aren't drawn
  sweepN: null, // how many values this page's sweep set out to make, for where it ended
  addingSeed: false, // Compare's Add a seed runs: its seed line says where
  seedStopped: false, // Stop (the seed line's or the thread's) was pressed during this Add a seed
};
window.clarity = clarity;

function $(id) {
  return document.getElementById(id);
}

function readKey() {
  // A key in the link's fragment wins over a stored one, then leaves the address bar.
  const match = /^#key=([A-Za-z0-9_-]+)$/.exec(location.hash);
  if (match) {
    try {
      sessionStorage.setItem(KEY_NAME, match[1]);
    } catch (e) {
      // storage blocked: the key lives in memory, and a reload needs the link again
    }
    history.replaceState(null, "", location.pathname);
    return match[1];
  }
  try {
    return sessionStorage.getItem(KEY_NAME);
  } catch (e) {
    return null;
  }
}

function noKey() {
  // No secret, or one from an earlier start.
  try {
    sessionStorage.removeItem(KEY_NAME);
  } catch (e) {
    // storage blocked: no key was stored, so there's none to remove
  }
  clarity.key = null;
  document.body.dataset.page = "no-key";
}

function stopped(reason) {
  // Quit, a lost connection, or an unexpected error, shown whole.
  document.body.dataset.page = "stopped";
  const crash = Boolean(reason);
  $("stopped-plain").hidden = crash;
  $("stopped-why").hidden = crash;
  $("stopped-crash").hidden = !crash;
  $("stopped-error").hidden = !crash;
  if (crash) $("stopped-error").textContent = reason.startsWith(CRASH) ? reason.slice(CRASH.length) : reason;
}

async function request(path, init = {}) {
  const response = await fetch(path, {
    ...init,
    headers: { ...(init.headers || {}), Authorization: `Bearer ${clarity.key}` },
  });
  if (response.status === 401) {
    noKey();
    throw handled("no key");
  }
  return response;
}

function handled(message) {
  // A refusal the page has already acted on (the no-key or not-live page): callers'
  // unanswered() leaves it alone, so it isn't also shown as a dropped connection.
  const error = new Error(message);
  error.handled = true;
  return error;
}

async function command(name, args = "") {
  const response = await request("/command", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command: name, args, id: Date.now(), tab: TAB }),
  });
  if (response.status === 409) {
    notLive();
    throw handled("not the live tab");
  }
  // A refusal before the command table (a body too big, a 500) is plain text, not JSON.
  const text = await response.text();
  let answer;
  try {
    answer = JSON.parse(text);
  } catch {
    answer = { error: text || `Clarity answered ${response.status}.`, type: "Refused" };
  }
  if (answer.stopped) stopped(answer.error);
  return answer;
}

function sameStart(state) {
  // Another start's value means another program answers on this port (Clarity stopped and
  // something took the port): the page stops, and draws or loads nothing it sends.
  if (!state || typeof state.start !== "string") return false;
  if (clarity.start === null) clarity.start = state.start;
  return state.start === clarity.start;
}

function unanswered(error) {
  // A command whose request failed (a dropped connection): an answer the callers can show,
  // marked `dropped`. One command() already acted on (handled) is only `handled`: the
  // caller stops, showing nothing.
  if (error.handled) return { handled: true };
  return { error: `Clarity didn't answer (${error.message}).`, type: "Refused", dropped: true };
}

async function view(name, params = {}) {
  const query = new URLSearchParams(params).toString();
  const response = await request(`/view/${name}${query ? `?${query}` : ""}`);
  if (!response.ok) throw new Error(await response.text());
  return response.status === 204 ? null : response.text(); // null: a redraw that would wait
}

// The page's one Trusted Types policy: the CSP lets nothing else make HTML from a string.
const POLICY = window.trustedTypes
  ? window.trustedTypes.createPolicy("clarity", { createHTML: (html) => html })
  : null;

function swap(element, html, prepare = null, keep = null) {
  // The one place server HTML enters the page: parsed, then its nodes moved in. `prepare`
  // sees the parsed nodes first (to set attributes, never to add HTML). `keep`, a box you're
  // typing in, stays in the page if the new HTML has it, holding the same value, in the same
  // place: taken out and put back, it would lose a selection made in it, which a script can't
  // read or restore on a number box. Returns whether it was kept.
  const parsed = new DOMParser().parseFromString(POLICY ? POLICY.createHTML(html) : html, "text/html");
  if (prepare) prepare(parsed.body);
  const twin = keep && parsed.getElementById(keep.id);
  let [old, now] = [keep, twin];
  while (now && now !== parsed.body && old !== element && now.tagName === old.tagName) {
    [old, now] = [old.parentNode, now.parentNode];
  }
  if (!twin || old !== element || now !== parsed.body || twin.defaultValue !== keep.defaultValue) {
    element.replaceChildren(...parsed.body.childNodes);
    return false;
  }
  // Each element from the box up takes its new copy's attributes (but a section stays open or
  // closed as you left it) and, around it, its new copy's other nodes.
  for ([old, now] = [keep, twin]; old !== element; [old, now] = [old.parentNode, now.parentNode]) {
    for (const attr of [...old.attributes]) if (!now.hasAttribute(attr.name) && attr.name !== "open") old.removeAttribute(attr.name);
    for (const attr of [...now.attributes]) if (old.getAttribute(attr.name) !== attr.value && attr.name !== "open") old.setAttribute(attr.name, attr.value);
    const around = [...now.parentNode.childNodes];
    for (const node of [...old.parentNode.childNodes]) if (node !== old) node.remove();
    old.before(...around.slice(0, around.indexOf(now)));
    old.after(...around.slice(around.indexOf(now) + 1));
  }
  return true;
}

async function download() {
  // Saved under the file's own name, from the response's Content-Disposition.
  const response = await request("/export");
  if (!response.ok) return response.text();
  const blob = await response.blob();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  const named = /filename="?([^";]+)"?/.exec(response.headers.get("Content-Disposition") || "");
  link.download = named ? named[1] : "export.jsonl";
  link.click();
  URL.revokeObjectURL(link.href);
  return null;
}

function notLive() {
  // Another tab is live; this one can take over.
  clarity.live = false;
  document.body.dataset.page = "not-live";
}

async function useHere() {
  await request("/tab", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tab: TAB }),
  });
  load().catch(loadFailed);
}

// A control character shows as ⟨U+001B⟩, as the thread's `controls` filter shows it (Python's
// SHOWN_CONTROLS: a test holds the two together).
const CONTROLS = /[\0-\x08\x0B-\x1F\x7F-\x9F\u2028\u2029\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;
const controls = (text) =>
  text.replace(CONTROLS, (c) => `⟨U+${c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}⟩`);

function startWriting(k, text = "", end = 0, parts = null) {
  // A reply's Reasoning is open while it reasons, and closes once, when the answer starts;
  // after that it's yours. A reload draws it open or closed by the parts so far.
  clarity.writing = { k, text, end, parts, closed: Boolean(parts && parts.answer) };
  $("writing-reasoning").open = !clarity.writing.closed;
  showWritten();
}

function showWritten() {
  const { text, parts } = clarity.writing;
  // The answer so far, its controls shown as the thread shows them once the reply is done;
  // in continuation mode, at the end of the document.
  ($("doc-writing") || $("writing")).textContent = controls(parts ? parts.answer : text);
  $("writing-reasoning").hidden = !parts || !parts.reasoning;
  if (!parts) return;
  $("writing-rsn").textContent = controls(parts.reasoning);
  $("writing-label").textContent = parts.answer ? "Reasoning" : "Reasoning…";
  if (parts.answer && !clarity.writing.closed) {
    clarity.writing.closed = true;
    $("writing-reasoning").open = false;
  }
}

function apply(event) {
  // Join the reply being written by numbers; hand everything to the screens.
  if (clarity.buffer !== null) {
    clarity.buffer.push(event);
    return;
  }
  if (event.event === "reply_start") {
    startWriting(event.k);
  } else if (event.event === "text") {
    const writing = clarity.writing;
    if (event.at >= writing.end) {
      writing.text += event.text;
      writing.end = event.end;
      if (event.part) {
        writing.parts = writing.parts || { reasoning: "", answer: "" };
        writing.parts[event.part] += event.text;
      }
    }
    showWritten();
    follow();
  } else if (event.event === "record" && event.record.type === "call") {
    document.body.dataset.lastCall = event.record.call_id;
  } else if (event.event === "record" && event.record.type === "turn" && event.record.role === "assistant") {
    // Opened again after the answer started, it stays open in the thread.
    if (clarity.writing.closed && $("writing-reasoning").open) clarity.reasoningOpen.add(event.record.turn_id);
  } else if (event.event === "not_live") {
    if (event.live !== TAB) notLive();
  } else if (event.event === "stopped") {
    stopped(event.reason);
  }
  for (const listener of clarity.listeners) listener(event);
}

async function stream(onHello) {
  // The event stream: JSON lines over fetch (EventSource can't send the secret).
  const controller = new AbortController();
  clarity.dropStream = () => controller.abort(); // as a dropped connection does (tests)
  const response = await request(`/events?tab=${encodeURIComponent(TAB)}`, { signal: controller.signal });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.event === "hello") onHello();
      else if (event.event !== "heartbeat") apply(event);
    }
  }
}

async function load() {
  // The stream first, so nothing sent while the page reads is lost; then /state; then
  // the events buffered meanwhile, joined by their numbers; then the screens.
  clarity.buffer = [];
  notice(null, null); // a sentence from before the reload, or before the connection dropped
  await new Promise((resolve) => connect(resolve));
  const answer = await command("state"); // caught by load's callers: loadFailed
  if (answer.stopped) return; // command() showed why, the error whole: not another start
  const state = answer.result;
  if (!sameStart(state)) {
    stopped();
    return;
  }
  clarity.state = state;
  clarity.live = true;
  const k = state.running ? state.running.k : null;
  startWriting(k, state.reply_so_far, state.reply_end, state.reply_parts);
  const buffered = clarity.buffer;
  clarity.buffer = null;
  for (const event of buffered) apply(event);
  await refresh();
  document.body.dataset.page = "ready";
  if (making(clarity.state.running) || steers(clarity.state.running)) {
    await openPairs(null); // a make or one click runs: its view, not the first screen
  } else if (!clarity.state.conversation_id && clarity.state.model !== "starting") {
    showMenu($("picker-button")); // the first screen: choose a profile to start
  }
}

let retry = 0;
function connect(onHello) {
  stream(() => {
    retry = 0;
    onHello();
  })
    .then(() => reconnect())
    .catch((error) => {
      if (clarity.key && error.message !== "no key") reconnect();
    });
}

function reconnect() {
  // A dropped stream: try again, waiting longer each time, then load the page again. After
  // 3 tries the page says Clarity isn't answering and keeps asking (lost()).
  // A tab showing the not-live page waits for "Use it here": polling would take over when the live tab
  // drops its stream for a moment (a reload). Checked again when the wait is over, since a
  // tab learns it isn't live from a command's answer, after its stream has closed.
  const waiting = () => !clarity.key || ["stopped", "not-live"].includes(document.body.dataset.page);
  if (waiting()) return;
  retry += 1;
  if (retry > 3) {
    lost();
    return;
  }
  setTimeout(() => {
    if (waiting()) return;
    load().catch(loadFailed);
  }, 250 * 2 ** retry);
}

function loadFailed(error) {
  // A refusal shows its own page (no key, not live), and a dropped stream reconnects. Any
  // other failure, a request that failed alone or an error in the page's own code, is said:
  // above the message box if the page was drawn, else on a page of its own.
  if (error.handled) return;
  if (document.body.dataset.page === "ready") {
    // A message's own period, not two; a cut message's ellipsis stays, with no period after.
    const said = error.message.replace(/\.$/, "");
    const end = said.endsWith("…") ? "" : ".";
    notice("!", `The page didn't finish loading: ${said}${end} Reload it to try again.`);
    return;
  }
  document.body.dataset.page = "failed";
  $("failed-error").textContent = error.message;
}

function lost() {
  // Clarity isn't answering: say so and keep asking quietly, every 2 seconds. Once it
  // answers, load the page again. "Clarity has stopped" is only for Quit, or a server
  // that says it stopped.
  document.body.dataset.page = "lost";
  setTimeout(async () => {
    if (document.body.dataset.page !== "lost") return;
    const answer = await command("state").catch(() => null);
    if (answer && answer.result) {
      if (sameStart(answer.result)) location.reload();
      else stopped();
    }
    else if (answer && answer.stopped) stopped(answer.error);
    else if (document.body.dataset.page === "lost") lost();
  }, 2000);
}

// --- The shell

let drawn = 0;
let newest = null; // the newest redraw's promise
let shownThread = null; // the chat and thread view last drawn, as the server sent them
function refresh() {
  // Redraw from reads. The newest redraw wins: an older one still waiting (a view whose read
  // queued just before a reply started waits for the whole reply) is dropped when it lands,
  // and ends once the newest has drawn, so what's awaited is on the page.
  drawn += 1;
  newest = draw(drawn).catch((error) => {
    // On the first load too: the notice shows once the page is ready.
    if (!error.handled) notice("!", error.message);
  });
  return newest;
}

function drawStarts(state) {
  // "Replies start with:" while the chat has a prefill, its text on one line with line
  // breaks shown, and Clear, which waits while the chat changes, as Settings' rows do.
  const value = state.prefill ? state.prefill.value : "";
  $("starts").hidden = !value;
  $("starts-text").textContent = controls(value).replaceAll("\n", "↵");
  $("starts-text").title = value;
  const clear = $("starts").querySelector("[data-action=prefill-clear]");
  const waits = changing(state.running) ? waitsFor(state.running) : "";
  clear.title = waits;
  if (waits) clear.setAttribute("aria-disabled", "true");
  else clear.removeAttribute("aria-disabled");
}

async function draw(number) {
  const answer = await command("state"); // caught by refresh: a notice
  if (!answer.result) return;
  if (!sameStart(answer.result)) {
    stopped();
    return;
  }
  const [thread, row, chips] = await Promise.all([view("thread"), view("picker"), view("pending")]);
  if (number !== drawn) return newest;
  const otherChat = answer.result.conversation_id !== clarity.state?.conversation_id;
  if (otherChat) {
    // A refusal under a row and the bge-m3 notice belong to the chat they came from.
    clarity.rowRefused = null;
    clarity.noEmbedder = false;
    // Another chat: show it. Not when a make ended this one: the view stays on its result.
    // Nor while one click runs, or the view hasn't yet drawn its end.
    const steering = clarity.steering || $("steer")?.dataset.running !== undefined;
    if (!$("pairs").hidden && clarity.state && answer.result.conversation_id && !steering) closePairs(false);
  }
  clarity.state = answer.result;
  if (openMenu && openMenu.menu.id === "picker-menu") hideMenu(false);
  // A thread the same as the one shown stays as it is, with what you opened in it (an edit,
  // a popover, the Replies pop-out): a reply's last redraw can land just after you open one
  // (CI runs 46847012284, 46867587840).
  const shown = `${answer.result.conversation_id}\n${thread}`;
  if (shown !== shownThread) {
    shownThread = shown;
    openPop = null; // the thread's popovers are drawn again, closed
    const kept = openList; // the Replies pop-out stays open, under its reply's new toolbar
    const keptFocus = kept && kept.box.contains(document.activeElement) ? document.activeElement : null;
    openList = null;
    swap($("thread"), thread, alertOnce);
    for (const reasoning of $("thread").querySelectorAll("details.reasoning")) {
      reasoning.open = clarity.reasoningOpen.has(reasoning.closest("li").dataset.turn);
    }
    rove($("thread"));
    if (kept) keepReplies(kept.box, keptFocus);
    if ($("doc-writing")) showWritten(); // the text so far, in the document drawn again
  }
  follow();
  if (clarity.differOpen) showDiffer(true);
  for (const key of clarity.foundOpen) showFound(key, true);
  shade(); // the thread is new: shade its reply again if Probabilities is open
  swap($("composer-row"), row);
  swap($("chips"), chips);
  $("chips").hidden = !$("chips").querySelector(".chip");
  drawStarts(clarity.state);
  const state = clarity.state;
  const starting = state.model === "starting";
  const chat = Boolean(state.conversation_id) && !starting;
  // The same chat's model starting again: Start the model again, or a new ctx_size.
  const again = starting && state.running && ["resume", "set", "sweep"].includes(state.running.command);
  // Nothing to rename or export before the first message.
  const said = state.turns.some((turn) => turn.role === "user");
  $("message").placeholder = state.mode === "continuation" ? DOCUMENT_BOX : "Message";
  $("title").hidden = (!chat && !again) || !said || clarity.renaming;
  if (changing(state.running)) $("title").setAttribute("aria-disabled", "true");
  else $("title").removeAttribute("aria-disabled");
  // Its reason, shown when pressed while it waits; hidden again on each redraw.
  $("title-waits").textContent = changing(state.running) ? waitsFor(state.running) : "";
  $("title-waits").classList.add("vh");
  $("title-text").textContent = controls(state.title || "New chat");
  $("title").classList.toggle("fresh", !state.title);
  $("message").disabled = !chat && !starting; // you can type while a model starts
  if (clarity.focusBox && starting) {
    clarity.focusBox = false; // once: a later redraw mustn't take the focus back
    $("message").focus(); // a start from the picker
  }
  $("send").disabled = !chat && !starting;
  $("clip").disabled = !chat && !starting; // starting, it waits and says why (showWriting)
  // While a model starts, Send waits and says why (a stopped server isn't a wait: Send then
  // fails with the backend's sentence, and the failed line offers to start it again).
  $("send-waits").textContent = starting ? "Waits until the model has started." : "";
  if (!starting) $("send-waits").classList.add("vh"); // shown only while it waits
  if (starting) $("send").setAttribute("aria-disabled", "true");
  else $("send").removeAttribute("aria-disabled");
  const waits = $("picker-button").getAttribute("aria-disabled") === "true";
  $("new-chat").setAttribute("aria-disabled", String(waits));
  showWriting(state.running);
  readingLine(state);
  // /settings waits behind a model start, so the panel waits here until it's over.
  // Details shows a call of the chat on screen, so another chat closes it.
  if (panelOf && otherChat && panelOf.name === "details") closePanel();
  else if (panelOf && starting && panelOf.name === "settings") settingsWait();
  else if (panelOf) clarity.panelDrawn = showPanel(panelOf.name, panelOf.params);
  if (!$("drawer").hidden) await showDrawer();
  countBranches(chat);
  if (state.unanswered && clarity.filled !== state.unanswered.turn_id) {
    clarity.filled = state.unanswered.turn_id; // your failed message, back in the box once
    // One that starts with "/" goes back with one more, as the terminal's give_back does,
    // so sending the draft sends the same message.
    if (!$("message").value) $("message").value = state.unanswered.text.replace(/^\//, "//");
  }
  saveWaits();
  makeWaits();
  if ($("pairs-make")?.dataset.making !== undefined && !making(state.running) && !clarity.sending) {
    await madeHere(); // a make this page didn't send (a reload) has ended: its result
  }
  steerWaits();
  if ($("steer")?.dataset.running !== undefined && !steers(state.running) && !clarity.sending) {
    await steered(); // likewise for one click
  }
  clearTimeout(clarity.poll);
  if (changing(state.running) && !clarity.sending) clarity.poll = setTimeout(waitForEnd, 1000);
  const commit = state.clarity.commit || "";
  const ref = /^[0-9a-f]{40}$/.test(commit) ? commit : `v${state.clarity.version}`;
  $("help").href = `${$("help").dataset.base}${ref}/docs`; // the docs at this version
  clarity.docs = `${$("help").dataset.base}${ref}/docs/`;
}

// Commands that only read: one waiting its turn doesn't change the chat (commands.READS).
const READS = new Set(["history", "branches", "compare", "prompt", "probs", "settings"]);
const changing = (running) => Boolean(running) && !READS.has(running.command);

async function waitForEnd(failed = 0) {
  // After a reload mid-reply, nothing tells this page the command ended: read /state alone
  // each second, and redraw everything once it has. A read that fails is tried again; after
  // three, the page says it stopped checking.
  const answer = await command("state").catch(unanswered);
  if (answer.handled || answer.stopped) return; // the page already says why
  if (!answer.result) {
    if (failed < 2) clarity.poll = setTimeout(() => waitForEnd(failed + 1), 1000);
    else {
      notice("!", `${answer.error} The page stopped checking whether the reply has ended, so the reply shown may be out of date. Reload it to see.`);
    }
    return;
  }
  if (changing(answer.result.running)) {
    showWriting(answer.result.running);
    clarity.poll = setTimeout(waitForEnd, 1000);
  } else {
    refresh();
  }
}

function alertOnce(body) {
  // A start warning or a failed line is announced when it first appears, not again on each
  // redraw (a mark, a note, a switch).
  for (const line of body.querySelectorAll("[data-alert]")) {
    if (clarity.alerted.has(line.textContent)) continue;
    clarity.alerted.add(line.textContent);
    line.setAttribute("role", "alert");
  }
}

function sayBox(strong, text) {
  // One line in a box: an alert when something failed (strong, said first in bold), else a
  // status.
  const line = document.createElement("p");
  line.setAttribute("role", strong ? "alert" : "status");
  if (strong) {
    const bold = document.createElement("strong");
    bold.textContent = strong;
    line.append(bold, " ");
  }
  line.append(text);
  const box = document.createElement("div");
  box.className = strong ? "problem" : "status";
  box.append(line);
  return box;
}

function notice(strong, text, action = null, label = "", call = null) {
  // A refusal's sentence, whole, above the message box, with the one thing
  // to do next, if any. A status, not an alert, when nothing failed (strong null).
  if (text === null) {
    $("notice").replaceChildren();
    return;
  }
  const box = sayBox(strong, text);
  if (call) {
    box.dataset.call = call;
    const details = document.createElement("button");
    details.type = "button";
    details.className = "linkbtn";
    details.dataset.action = "details";
    details.textContent = "Details";
    box.append(details);
  }
  if (action) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn";
    button.dataset.action = action;
    button.textContent = label;
    box.append(button);
  }
  $("notice").replaceChildren(box);
  return box;
}

async function start(name, args, keepsSearch = false) {
  // A new chat: with a profile from the picker, or the same profile (New chat). With
  // `keepsSearch`, the next command keeps the search list, so /new's "Not kept" for it is
  // false and isn't shown (dropped attachments still are).
  const label = name === "profile" ? args : clarity.state.profile;
  closeDrawer(false);
  notice(null, null);
  clarity.sending = true;
  clarity.focusBox = true; // the box takes text while the model starts: focus goes there
  const answer = await command(name, args)
    .catch(unanswered)
    .finally(() => {
      clarity.sending = false;
      clarity.focusBox = false;
    });
  if (answer.handled) return answer;
  await refresh(); // first: a redraw that fails says so, and the sentence below stays
  if (!answer.error) {
    notKept(keepsSearch ? { ...answer.result, search_not_kept: null } : answer.result);
    $("message").focus();
  } else if (!answer.stopped) {
    // A model that isn't fetched yet: nothing failed, and the sentence says how to fetch it.
    if (answer.type === "NotFetched") notice(null, answer.error);
    else notice(`! ${label} didn’t start.`, answer.error);
    $("picker-button").focus(); // to choose again
  }
  return answer;
}

async function about() {
  swap($("about-body"), await view("about"));
  $("about").showModal();
}

async function quit() {
  // A reply being written stops first, and its part is kept, as Stop does.
  await command("cancel").catch(unanswered); // quit's own answer says if Clarity is gone
  const answer = await command("quit").catch(unanswered);
  if (answer.error) notice("!", answer.error);
  if (!answer.result) return;
  stopped();
  const dropped = answer.result.dropped || [];
  $("stopped-kept").textContent = dropped.length ? notKeptSentence(dropped) : "";
  $("stopped-kept").hidden = !dropped.length;
}

function notKeptSentence(dropped) {
  // "Not kept: NAMES, …", SENTENCES' words as the terminal prints them.
  const names = dropped.map((a) => a.name).join(", ");
  return $("notice").dataset.notKept.replace("{names}", () => names);
}

function preparing(name, total) {
  // session.py's sentence, filled as preparing_line fills it.
  const parts = `${total.toLocaleString("en-US")} part${total === 1 ? "" : "s"}`;
  return $("notice").dataset.preparing.replaceAll("{name}", () => name).replace("{parts}", () => parts);
}

function notKept(result) {
  // New chat, a profile, a chat or Start the model again dropped what was waiting: say so.
  const said = [];
  if (result && result.dropped && result.dropped.length) said.push(notKeptSentence(result.dropped));
  if (result && result.search_not_kept) said.push(result.search_not_kept); // a search list the new chat doesn't keep
  if (said.length) notice(null, said.join(" "));
}

function waits(control, line, why) {
  // A control waits with its reason in `line`, read by a screen reader and shown when
  // pressed; one that runs has no reason, so its describedby and its line are cleared.
  control.setAttribute("aria-disabled", String(Boolean(why)));
  if (why) control.setAttribute("aria-describedby", line.id);
  else control.removeAttribute("aria-describedby");
  line.textContent = why;
  if (!why) line.classList.add("vh");
}

function act(element) {
  if (element.getAttribute("aria-disabled") === "true") {
    if (element.id === "clip") $("clip-waits").textContent = element.dataset.why || "";
    // A control that waits with a screen-reader reason shows it when pressed.
    const why = $(element.getAttribute("aria-describedby") || "");
    if (why) why.classList.remove("vh");
    if (element.id === "steer-go" && why?.textContent === $("steer-name").dataset.rule) {
      $("steer-change").open = true; // Name, folded behind Change, is why Steer waits
    }
    return;
  }
  if (element.dataset.profile !== undefined) {
    start("profile", element.dataset.profile);
    return;
  }
  const action = element.dataset.action;
  if (action === "new") {
    if (clarity.state.conversation_id) start("new", "");
    else newWithoutAChat();
  } else if (action === "about") {
    about();
  } else if (action === "quit") {
    quit();
  } else if (THREAD[action]) {
    THREAD[action](element, element.closest("[data-call]")?.dataset.call);
  }
}

// Menus (the Clarity menu, the picker): a button with aria-haspopup and aria-controls
// opens its menu; arrows, Home and End move, Escape closes and returns to the button, Tab
// or a click elsewhere closes it. The picker is a dialog of two screens, models and then
// one model's profiles: there Tab moves freely, and focus leaving it and its button closes it.
let openMenu = null;
const OPENS_MENU = '[aria-haspopup="menu"], #picker-button';

function itemsOf(menu) {
  if (menu.id !== "picker-menu") return [...menu.querySelectorAll('[role^="menuitem"]')];
  const rows = menu.querySelectorAll(".pk-screen:not([hidden]) button.mi");
  return [...rows].filter((row) => !row.closest("[hidden]"));
}

function pickerReset(menu) {
  // Each open starts on the models, with every filter empty and every screen as tall as its
  // rows again (filterRows holds a screen's height for the rest of the open).
  for (const box of menu.querySelectorAll(".pk-filter input")) {
    box.value = "";
    filterRows(box);
  }
  for (const screen of menu.querySelectorAll(".pk-screen")) screen.style.height = "";
  showScreen(menu, "pk-models");
}

// However short the window, a screen's list keeps room for a few rows (its whole height
// when it's shorter), and the screen scrolls instead: its title, filter box and memory line
// then can't squeeze the list to nothing and leave no place to show a row.
const PICKER_LIST_MIN = 160;

function showScreen(menu, id) {
  for (const screen of menu.querySelectorAll(".pk-screen")) screen.hidden = screen.id !== id;
  menu.setAttribute("aria-label", $(id).dataset.label);
  const list = $(id).querySelector(".pk-list");
  list.style.minHeight = ""; // measured without the last minimum
  list.style.minHeight = `${Math.min(list.scrollHeight, PICKER_LIST_MIN)}px`;
  fitShort(menu);
}

function fitShort(menu) {
  // When even the list's least height doesn't fit beside the title and the memory note, the
  // note follows the last row and the screen scrolls the three as one, so the note doesn't
  // hold its place and cut the rows to a sliver.
  menu.classList.remove("short");
  const screen = menu.querySelector(".pk-screen:not([hidden])");
  if (screen && screen.scrollHeight > screen.clientHeight + 1) menu.classList.add("short");
}

function openScreen(menu, id) {
  // A model's profiles: focus on the chat's profile, else the first that's on this
  // computer, else the first; a screen with nothing to press (profiles that don't load)
  // focuses its way back. A short screen opens at its top, so its way back shows, even when
  // the focused row then shows only in part: there the head and a row can be taller than the
  // screen, and the arrows scroll to the rest. Only a focused row wholly out of sight (the
  // chat's profile further down) is brought into view.
  showScreen(menu, id);
  const rows = itemsOf(menu);
  const target =
    rows.find((row) => row.getAttribute("aria-current") === "true") ||
    rows.find((row) => !row.classList.contains("nf")) ||
    rows[0] ||
    $(id).querySelector(".pk-back");
  if (!target) return;
  if (!menu.classList.contains("short")) return target.focus();
  target.focus({ preventScroll: true });
  const screen = $(id);
  screen.scrollTop = 0;
  const foot = screen.getBoundingClientRect().bottom;
  if (target.getBoundingClientRect().top >= foot) target.scrollIntoView({ block: "nearest" });
}

function backToModels(menu) {
  const from = menu.querySelector(".pk-screen:not([hidden])").id;
  showScreen(menu, "pk-models");
  menu.querySelector(`[data-screen="${from}"]`)?.focus();
}

function filterRows(box) {
  // Every typed word must be part of a row's words (name, description, values), so "off"
  // also finds "official"; a checkpoint's group hides when none of its rows is left, and
  // "Yours · N" counts the rows left.
  const screen = box.closest(".pk-screen");
  const words = box.value.toLowerCase().split(/\s+/).filter(Boolean);
  // The picker opens up from the message box, so a screen that shrank with its list would
  // move the box you're typing in: it keeps the height it first held until the picker opens
  // again, going back and forth between screens included.
  // The exact height: offsetHeight rounds, and a fractional layout (Firefox) then moves the box.
  if (words.length && !screen.style.height) {
    screen.style.height = `${screen.getBoundingClientRect().height}px`;
  }
  const rows = [...screen.querySelectorAll(".pk-p")];
  for (const row of rows) row.hidden = !words.every((word) => row.dataset.words.includes(word));
  for (const group of screen.querySelectorAll(".pk-list .pk-grp")) {
    const left = group.querySelectorAll(".pk-p:not([hidden])").length;
    group.hidden = !left;
    if (group.dataset.yours !== undefined) {
      group.setAttribute("aria-label", `Yours · ${left}`);
      group.querySelector(".ckn").textContent = `Yours · ${left}`;
    }
  }
  const shown = rows.filter((row) => !row.hidden).length;
  // The status line says either, so a screen reader hears an empty result too.
  const status = screen.querySelector(".pk-shown");
  if (!words.length) status.textContent = "";
  else if (shown) status.textContent = `Showing ${shown} of ${rows.length}`;
  else status.textContent = `No profiles match “${box.value.trim()}”.`;
  screen.querySelector(".pk-none").hidden = !words.length || shown > 0;
}

function pickerPress(target) {
  const menu = openMenu.menu;
  if (target.dataset.screen) {
    openScreen(menu, target.dataset.screen);
  } else if (target.matches(".pk-back")) {
    backToModels(menu);
  } else if (target.dataset.clear !== undefined) {
    const box = target.closest(".pk-screen").querySelector(".pk-filter input");
    box.value = "";
    filterRows(box);
    box.focus();
  } else if (target.dataset.profile !== undefined) {
    hideMenu(true);
    act(target);
  }
}

function pickerKey(event) {
  const menu = openMenu.menu;
  const onModels = !$("pk-models").hidden;
  const box = event.target.closest(".pk-filter") && event.target;
  if (event.key === "Escape") {
    // Escape in the filter box empties it; otherwise it goes back to the models, then
    // closes. On a search box it would also clear the text itself, so it's handled here alone.
    event.preventDefault();
    if (box && box.value) {
      box.value = "";
      filterRows(box);
    } else if (!onModels) backToModels(menu);
    else hideMenu(true);
    return;
  }
  const items = itemsOf(menu);
  if (box) {
    if (event.key === "ArrowDown" && items.length) {
      event.preventDefault();
      items[0].focus();
    }
    return;
  }
  const at = items.indexOf(event.target);
  const to = { ArrowDown: at + 1, ArrowUp: at < 0 ? -1 : at - 1, Home: 0, End: -1 }[event.key];
  const filter = menu.querySelector(".pk-screen:not([hidden]) .pk-filter input");
  if (event.key === "ArrowUp" && at === 0 && filter) {
    event.preventDefault(); // the mirror of ArrowDown from the box
    filter.focus();
  } else if (to !== undefined && items.length) {
    event.preventDefault();
    // A short picker scrolls its screen as one: Home and End go to its ends, so the back
    // button and the memory note show whole, not only the row. That scroll is the only one:
    // when the focus scrolled to the row as well, WebKit kept the back button out of sight.
    const screen = menu.classList.contains("short") && menu.querySelector(".pk-screen:not([hidden])");
    const toEnd = screen && (event.key === "Home" || event.key === "End");
    items[(to + items.length) % items.length].focus({ preventScroll: Boolean(toEnd) });
    if (toEnd) screen.scrollTop = event.key === "Home" ? 0 : screen.scrollHeight;
  } else if (event.key === "ArrowLeft" && !onModels) {
    event.preventDefault();
    backToModels(menu);
  } else if (event.key === "ArrowRight" && event.target.dataset.screen) {
    event.preventDefault();
    openScreen(menu, event.target.dataset.screen);
  }
}

function fitAbove(menu) {
  // The picker and the Searching list open up from the message box, whose height varies, so
  // each fits the room above it, however little; a screen too short for the picker's list
  // then scrolls. A window resized while one is open moves the box, so it fits again.
  if (!menu.matches(".pickmenu, .searchmenu")) return;
  const room = menu.offsetParent.getBoundingClientRect().top - 8;
  menu.style.maxHeight = `${Math.max(room, 0)}px`;
  if (menu.id === "picker-menu") fitShort(menu);
}
window.addEventListener("resize", () => openMenu && fitAbove(openMenu.menu));

// A thread that changes size (the window narrowed, say) keeps the control you're on in view:
// otherwise a key such as Space acts on a button you can't see.
new ResizeObserver(() => {
  const on = document.activeElement;
  if (on && on !== document.body && $("threadarea").contains(on)) on.scrollIntoView({ block: "nearest" });
}).observe($("threadarea"));

function showMenu(button, which = "first", focusRow = true) {
  // focusRow false: the menu takes the focus itself, as the picker does when a key was
  // pressed while it read its profiles, so the focus doesn't jump to a row.
  hideMenu(false);
  const menu = button && $(button.getAttribute("aria-controls"));
  if (!menu) return;
  menu.hidden = false;
  fitAbove(menu);
  button.setAttribute("aria-expanded", "true");
  openMenu = { button, menu };
  if (menu.id === "picker-menu") pickerReset(menu);
  const items = itemsOf(menu);
  const ticked = items.find(
    (item) => item.getAttribute("aria-checked") === "true" || item.hasAttribute("aria-current"),
  );
  const target = which === "last" ? items[items.length - 1] : ticked || items[0];
  if (!focusRow) menu.focus();
  else if (target) target.focus();
}

let pickerRead = 0; // counts the picker's opens, so only the last one's read draws it
let pickerWaiting = false; // an open waits up to 300 ms for its read before it shows

function pickerBusy(menu, busy) {
  // While the picker's row is read, the rows drawn last can't be focused or pressed. The
  // screens are marked busy, not the dialog: a screen reader may hold back what changes inside
  // a busy element, and the dialog holds the status line that says it's reading.
  for (const screen of menu.querySelectorAll(".pk-screen")) {
    screen.inert = busy;
    if (busy) screen.setAttribute("aria-busy", "true");
    else screen.removeAttribute("aria-busy");
  }
  menu.querySelector(".pk-reading").textContent = busy ? "Reading the profiles…" : "";
}

async function openPicker(which = "first") {
  // The picker's row is read again on each open, so a profile saved since the last redraw is
  // listed. A read back within 300 ms, the usual, opens the picker filled, with focus on its
  // usual row. A slower read opens it then, busy, with focus on the dialog and "Reading the
  // profiles…" in its status line, and fills it when the read returns. Closed meanwhile, it
  // stays closed. A key pressed meanwhile keeps the focus on the dialog, and an arrow pressed
  // meanwhile is answered there once the rows can take it. A press on the button while it
  // waits starts no second read; a press elsewhere, or Escape, cancels the open. If the read
  // fails, the list drawn last opens.
  if (pickerWaiting) return;
  pickerWaiting = true;
  const read = ++pickerRead;
  let menu = $("picker-menu");
  const pressed = []; // the keys pressed while it reads, not counting a modifier alone
  const press = (event) => {
    if (!["Shift", "Control", "Alt", "Meta"].includes(event.key)) pressed.push(event.key);
  };
  let shown = false;
  // Until it shows, a press elsewhere or Escape cancels the open, as either closes the picker.
  // Not focus moving: code opens the picker from elsewhere. An earlier open's picker may show
  // busy meanwhile; its read's return is dropped now, so the cancel ends its busy mark.
  const cancel = () => {
    pickerRead += 1;
    clearTimeout(slow);
    pickerWaiting = false;
    watch(false);
    pickerBusy($("picker-menu"), false);
  };
  const outside = (event) => $("picker-button").contains(event.target) || cancel();
  const escape = (event) => event.key === "Escape" && cancel();
  const watch = (on) => {
    const listen = on ? "addEventListener" : "removeEventListener";
    document[listen]("pointerdown", outside, true);
    document[listen]("keydown", escape, true);
  };
  watch(true);
  const slow = setTimeout(() => {
    watch(false);
    // Read here, not before the wait: a redraw meanwhile replaces the button and the dialog.
    const button = $("picker-button");
    menu = $("picker-menu");
    pickerWaiting = false;
    if (button.getAttribute("aria-disabled") === "true") return;
    shown = true;
    pickerBusy(menu, true);
    menu.addEventListener("keydown", press);
    showMenu(button, which, false);
  }, 300);
  let failed = null;
  const row = await view("picker").catch((error) => {
    failed = error;
    return null;
  });
  clearTimeout(slow);
  watch(false);
  menu.removeEventListener("keydown", press);
  if (read !== pickerRead) return; // a later open reads again, and its guard stays
  pickerWaiting = false;
  if (shown && openMenu?.menu !== menu) return void pickerBusy(menu, false); // closed meanwhile
  if (failed?.handled) return; // the page already says why
  if (row !== null) swap($("composer-row"), row);
  else pickerBusy(menu, false);
  if (failed) $("picker-menu").querySelector(".pk-reading").textContent = readLast("profiles", failed);
  if ($("picker-button").getAttribute("aria-disabled") === "true") {
    // It waits now (a start or a reply began meanwhile): it says why, as a press on a button
    // that waits does, and shuts if it was shown.
    $("picker-waits")?.classList.remove("vh");
    if (shown) hideMenu(false);
    // The new list replaced whatever held the focus, the dialog or the button.
    if (document.activeElement === document.body) $("picker-button").focus();
    return;
  }
  showMenu($("picker-button"), which, !pressed.length);
  for (const key of pressed.filter((key) => ["ArrowDown", "ArrowUp", "Home", "End"].includes(key))) {
    pickerKey({ key, target: document.activeElement, preventDefault() {} });
  }
}

function hideMenu(returnFocus) {
  if (!openMenu) return;
  const { button, menu } = openMenu;
  openMenu = null;
  menu.hidden = true;
  button.setAttribute("aria-expanded", "false");
  if (returnFocus) button.focus();
}

document.addEventListener("click", (event) => {
  const button = event.target.closest(OPENS_MENU);
  if (button) {
    if (button.getAttribute("aria-disabled") === "true") {
      // A menu that waits says why on screen, not only to a screen reader.
      const why = $(button.getAttribute("aria-describedby") || "");
      if (why) why.classList.remove("vh");
      return;
    }
    if (openMenu && openMenu.button === button) hideMenu(false);
    else if (button.id === "picker-button") openPicker();
    else showMenu(button);
    return;
  }
  if (openMenu && openMenu.menu.id === "picker-menu" && openMenu.menu.contains(event.target)) {
    const pressed = event.target.closest("button");
    if (pressed) pickerPress(pressed);
    return;
  }
  const item = event.target.closest('[role^="menuitem"]');
  if (item && openMenu && openMenu.menu.contains(item)) {
    hideMenu(true);
    act(item);
    return;
  }
  if (openMenu && !openMenu.menu.contains(event.target)) hideMenu(false);
  if (openPop && !openPop.contains(event.target) && !event.target.closest(".bm")) hidePop(false);
  if (openList && !openList.box.contains(event.target) && event.target !== openList.button) {
    closeReplies(false);
  }
  const version = event.target.closest("[data-switch]");
  if (version) {
    if (!$("compare").hidden) closeCompare(); // picking a reply in Compare goes back to it
    const turn = version.dataset.reveal;
    command("switch", version.dataset.switch)
      .catch(unanswered)
      .then(async (answer) => {
        if (answer.handled) return;
        await refresh();
        if (answer.error) notice("!", answer.error);
        else if (turn) reveal(turn);
      });
    return;
  }
  const token = event.target.closest(TOKENS);
  if (token) {
    pickToken(token);
    return;
  }
  const pane = event.target.closest("#panel .seg [data-pane]");
  if (pane) return void showPane(pane);
  const plain = event.target.closest("#panel .seg [data-plain]");
  if (plain) return void showPlain(plain);
  const set = event.target.closest("[data-set]");
  if (set) {
    const row = set.closest("#panel .srow"); // a row's button: its refusal goes under it
    if (set.getAttribute("aria-disabled") !== "true") setting(set.dataset.set, row);
    return;
  }
  const unmark = event.target.closest("[data-unmark]");
  if (unmark) {
    annotate("unmark", unmark.closest("[data-call]").dataset.call, unmark.dataset.unmark);
    return;
  }
  const row = event.target.closest("[data-resume]");
  if (row) {
    openChat(row);
    return;
  }
  const copy = event.target.closest("[data-copy]");
  if (copy) {
    const status = copy.nextElementSibling;
    navigator.clipboard.writeText(copy.dataset.copy).then(
      () => (status.textContent = "Copied"),
      () => (status.textContent = "Couldn’t copy"),
    );
    setTimeout(() => (status.textContent = ""), 1600);
    return;
  }
  const control = event.target.closest("[data-action]");
  if (control) act(control);
});

document.addEventListener("keydown", (event) => {
  const button = event.target.closest && event.target.closest(OPENS_MENU);
  if (button && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
    if (button.getAttribute("aria-disabled") === "true") return;
    event.preventDefault();
    const which = event.key === "ArrowUp" ? "last" : "first";
    if (button.id === "picker-button") openPicker(which);
    else showMenu(button, which);
    return;
  }
  if (event.key === "Escape" && openPop && openPop.contains(event.target)) {
    // An open box closes first, then the popover.
    if (event.target.closest("[data-note], [data-other]")) popBox(openPop, null);
    else hidePop(true);
    return;
  }
  if (event.key === "Escape" && openList && openList.box.contains(event.target)) {
    closeReplies(true);
    return;
  }
  const token = event.target.closest && event.target.closest(TOKENS);
  if (token && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault(); // the reply's tokens are spans: Enter and Space pick one, as on a button
    pickToken(token);
    return;
  }
  if (token && (event.key === "ArrowRight" || event.key === "ArrowLeft")) {
    event.preventDefault();
    const tokens = [...token.parentElement.querySelectorAll(".tok")];
    const at = tokens.indexOf(token) + (event.key === "ArrowRight" ? 1 : -1);
    if (tokens[at]) pickToken(tokens[at]);
    return;
  }
  if (event.key === "Escape" && $("panel").contains(event.target)) {
    closePanel();
    return;
  }
  if (event.key === "Escape" && $("drawer").contains(event.target)) {
    closeDrawer(true);
    return;
  }
  if (event.key === "Escape" && $("rename").contains(event.target)) {
    event.preventDefault();
    renaming(false, true);
    return;
  }
  if (event.key === "Escape" && $("keep-confirm")?.contains(event.target)) {
    keepCancel();
    return;
  }
  if (event.key === "Escape" && $("compare").contains(event.target)) {
    closeCompare();
    return;
  }
  if (event.key === "Escape" && $("pairs").contains(event.target)) {
    closePairs();
    return;
  }
  if (!openMenu || !openMenu.menu.contains(event.target)) return;
  // A click on the picker's text focuses the dialog itself (tabindex -1), so its keys work.
  if (openMenu.menu.id === "picker-menu") return void pickerKey(event);
  const items = itemsOf(openMenu.menu);
  const at = items.indexOf(event.target);
  const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1 }[event.key];
  if (to !== undefined) {
    event.preventDefault();
    items[(to + items.length) % items.length].focus();
  } else if (event.key === "Escape") {
    event.preventDefault();
    hideMenu(true);
  } else if (event.key === "Tab") {
    hideMenu(false);
  }
});

document.addEventListener("input", (event) => {
  if (event.target.closest && event.target.closest(".pk-filter")) filterRows(event.target);
});

document.addEventListener("input", (event) => {
  if (event.target.matches?.(".editbox textarea")) fit(event.target);
});

document.addEventListener("focusin", (event) => {
  // Tab moves freely in the picker; focus leaving it and its button closes it.
  const picker = openMenu && openMenu.menu.id === "picker-menu" && openMenu;
  if (picker && !picker.menu.contains(event.target) && event.target !== picker.button) {
    hideMenu(false);
  }
});

// --- The thread

const WRITES = new Set(["say", "regen", "edit", "continue"]);

function showWriting(running) {
  // "Writing…" or "Writing reply 2 of 3" in a status region (text only), the reply so far
  // beside it, and Stop where Send was. The reply's text itself is not announced. A sweep
  // (Try strengths) has Stop only: the thread's line says where it is. Its start back at the
  // chat's strength can't be stopped, so Stop hides while it runs.
  const on = Boolean(running) && WRITES.has(running.command);
  const sweeping = Boolean(running) && running.command === "sweep";
  $("writing-box").hidden = !on || clarity.state?.mode === "continuation"; // in the document
  $("send").hidden = on || sweeping;
  $("stop").hidden = (!on && !sweeping) || Boolean(sweeping && running.sweep?.back);
  const seedStop = $("cmp-seeds")?.querySelector("[data-action=stop-seed]");
  if (seedStop) seedStop.hidden = Boolean(sweeping && running.sweep?.back); // Add a seed's own
  if (!running) clarity.sweepPlace = null; // a sweep another tab ran has ended
  if (sweeping) {
    const place = running.sweep || clarity.sweepPlace;
    $("stop-label").textContent = place && place.k < place.n ? "Stop the rest" : "Stop";
  }
  // The paperclip waits while anything that changes the chat runs, and says why when
  // pressed (clipWhy).
  const why = clipWhy(running);
  $("clip").dataset.why = why;
  if (why) $("clip").setAttribute("aria-disabled", "true");
  else $("clip").removeAttribute("aria-disabled");
  $("clip-waits").textContent = why; // shown while it waits, not only when pressed
  if (!on) {
    $("writing-status").textContent = ""; // the region stays in the page, empty
    $("writing-dots").replaceChildren();
    return;
  }
  const several = running.n > 1;
  $("writing-status").textContent = several ? `Writing reply ${running.k} of ${running.n}` : "Writing…";
  $("stop-label").textContent = several && running.k < running.n ? "Stop the rest" : "Stop";
  const steps = [];
  for (let i = 1; several && i <= running.n; i += 1) {
    const step = document.createElement("span");
    if (i > running.k) step.className = "off";
    steps.push(step);
  }
  $("writing-dots").replaceChildren(...steps);
}

function failedShown() {
  const line = $("thread").querySelector("[data-failed]");
  return line ? line.dataset.failed : null;
}

async function write(name, args, keep = null, from = null) {
  // A command that writes replies. A failure the thread doesn't draw (it draws a failed
  // message from its call) shows here, with its sentence whole. Sent from the message box,
  // focus stays there; otherwise it goes to Stop while it writes, then to the new reply's
  // toolbar, on the button that started it (`from`).
  notice(null, null);
  closeReplies(false); // it lists the replies this changes
  const before = failedShown();
  clarity.sending = true;
  clarity.failedCall = null;
  startWriting(null);
  $("finished").textContent = "";
  showWriting({ command: name, k: 1, n: 1 });
  dropControls();
  clarity.following = true;
  follow();
  $(name === "say" ? "message" : "stop").focus(); // Send is hidden now: never drop the focus
  const answer = await command(name, args)
    .catch(unanswered)
    .finally(() => (clarity.sending = false));
  if (answer.handled) return;
  if (answer.dropped) showWriting(null); // not answered: the page can't wait on it
  if (!answer.error) finished();
  await refresh();
  clarity.following = false;
  if (answer.stopped) return;
  const failure = answer.error ? [answer.type, answer.error] : answer.result && answer.result.stopped ? ["", answer.result.stopped] : null;
  if (failure && failedShown() === before) refused(name, ...failure);
  if (answer.error && (name === "edit" || name === "continue")) reopenEdit(keep, name);
  else if (answer.error && keep !== null && !$("message").value) $("message").value = keep;
  // Focus still on Stop (now hidden, so on the page) goes to the new reply's toolbar; focus
  // you kept in the message box stays there.
  const toolbar = document.querySelector(".reply.last .tb");
  const button = toolbar && (toolbar.querySelector(`[data-action="${from}"]`) || toolbar.querySelector("button"));
  const left = document.activeElement === document.body || document.activeElement === $("stop");
  if (!answer.error && button && left) button.focus();
  else if (document.activeElement === document.body) $("message").focus();
}

function dropControls() {
  // The thread's actions go when a call starts, as Send does, not when the redraw at the
  // reply's start lands: Regenerate pressed meanwhile is refused, since a command runs, and
  // Edit opens a box on a reply about to change. That redraw draws the thread without them,
  // as the server draws it while a reply is written, and the one at its end draws them again.
  for (const bar of $("thread").querySelectorAll(".tb, .msgbar")) bar.remove();
}

function follow() {
  // While a reply is written, the thread keeps its end in view until your message reaches
  // the top, so you see both. Never scrolls up; scrolling it yourself stops it.
  if (!clarity.following) return;
  const area = $("threadarea");
  const mine = [...$("thread").querySelectorAll(".turn.user")].pop();
  const top = mine ? mine.getBoundingClientRect().top - area.getBoundingClientRect().top + area.scrollTop - 14 : Infinity;
  area.scrollTop = Math.max(area.scrollTop, Math.min(area.scrollHeight - area.clientHeight, top));
}

function finished() {
  // "Reply finished", for a screen reader only (sighted users see the reply and its
  // toolbar); gone after a few seconds.
  $("finished").textContent = "Reply finished";
  clearTimeout(clarity.finishedTimer);
  clarity.finishedTimer = setTimeout(() => ($("finished").textContent = ""), 4000);
}

function reopenEdit(text, name) {
  // A failed Edit, of your message or of the reply (Continue): its box again, with your
  // text, so Send or Continue tries again.
  const box = name === "edit" ? "[data-edit]" : "[data-continue]";
  const item = $("thread").querySelector(box)?.closest("li");
  if (!item) return;
  (name === "edit" ? editing : continuing)(item, true);
  item.querySelector(`${box} textarea`).value = text;
}

function refused(name, type, sentence) {
  const call = clarity.failedCall; // the failed call's record came on the stream
  if (type === "CancelledBeforeReply") notice(null, sentence);
  else if (type === "ContextError" || type === "ConfigError" || type === "Refused") notice("!", sentence);
  else if (clarity.state.model === "stopped") notice("! Failed:", sentence, "restart", "Start the model again", call);
  else if (name === "regen") notice("! Failed:", sentence, "regen", "Try again", call);
  else notice("! Failed:", sentence, null, "", call);
}

function send() {
  const text = $("message").value;
  // While a reply is written, Send is hidden (Stop is in its place) and Enter waits too.
  if ($("send").getAttribute("aria-disabled") === "true") {
    // It waits (a model starting, from the picker too, which is still sending its start):
    // the reason shows beside Send, not only to a screen reader, and the text stays for
    // Enter once it's ready. The redraw after the start hides it again.
    $("send-waits").classList.remove("vh");
    return;
  }
  if (clarity.sending || $("send").hidden) {
    // A reply being written, or a command this page sent (a Replay): said beside Send, and
    // the text stays. The redraw after it hides the line again.
    const what = $("send").hidden ? "reply" : "command";
    $("send-waits").textContent = `Waits until the ${what} is done.`;
    $("send-waits").classList.remove("vh");
    return;
  }
  if ($("send").disabled) return;
  // Continuation mode sends the box as it is: nothing, or spaces, and the model goes on.
  if (!text.trim() && clarity.state.mode !== "continuation") {
    // No text: the command table says why ("Type a message to send.", or with the waiting
    // attachments' names), beside Send, as its waits are; one sentence, the server's.
    command("say", "")
      .catch(unanswered)
      .then((answer) => {
        if (!answer.error) return;
        $("send-waits").textContent = answer.error;
        $("send-waits").classList.remove("vh");
      });
    return;
  }
  $("message").value = "";
  write("say", text, text);
}

let openPop = null;

function showPop(button, back = null, top = 0) {
  // Focus goes back to the control used (`back`), or to the first label, or the first button;
  // a set's list keeps its scroll, and the popover scrolls into view.
  hidePop(false);
  openPop = $(button.getAttribute("aria-controls"));
  fillLabels(openPop);
  openPop.hidden = false;
  button.setAttribute("aria-expanded", "true");
  const list = openPop.querySelector(".labels");
  if (list) list.scrollTop = top;
  const to = (back && openPop.querySelector(back)) || openPop.querySelector(".ltog");
  (to || openPop.querySelector("button")).focus();
  openPop.scrollIntoView({ block: "nearest" });
}

function fillLabels(pop) {
  // The set's rows are drawn once per view: a popover copies them in
  // when it first opens, each toggle pressed by this reply's marks, each definition with its
  // own id: def-CALL-N in the thread, cdef-CALL-N on a card.
  const list = pop.querySelector(".labels");
  if (!list || list.children.length) return;
  const chips = pop.querySelectorAll(".ph [data-unmark]");
  const marked = new Set([...chips].map((chip) => chip.dataset.unmark));
  list.append(document.importNode($(list.dataset.rows).content, true));
  const ids = pop.id.replace("pop-", "def-");
  list.querySelectorAll(".lset").forEach((row, i) => {
    const toggle = row.querySelector(".ltog");
    toggle.setAttribute("aria-pressed", String(marked.has(toggle.dataset.label)));
    const definition = row.querySelector(".ldef");
    if (!definition) return;
    definition.id = `${ids}-${i + 1}`;
    toggle.setAttribute("aria-describedby", definition.id);
  });
}

function hidePop(returnFocus) {
  if (!openPop) return;
  const button = openPop.closest("[data-call]").querySelector(".bm"); // a reply, or a card
  openPop.hidden = true;
  button.setAttribute("aria-expanded", "false");
  openPop = null;
  if (returnFocus) button.focus();
}

let annotating = false; // one at a time: a double click logs one mark

async function annotate(kind, call, text = "", back = null) {
  if (annotating) return;
  annotating = true;
  try {
    await annotated(kind, call, text, back);
  } finally {
    annotating = false;
  }
}

async function annotated(kind, call, text, back) {
  // /mark, /unmark or /note on this reply by its call ID; the popover opens again after,
  // in the thread or on its Compare card, which is drawn again too.
  const top = openPop?.querySelector(".labels")?.scrollTop || 0;
  const answer = await command(kind, `${call} ${text}`.trim()).catch(unanswered);
  if (answer.handled) return;
  await refresh();
  const comparing = !$("compare").hidden;
  if (comparing) await redrawCompare(compareFor);
  if (answer.error && comparing) compareSay("!", answer.error); // where you are
  else if (answer.error) notice("!", answer.error);
  const root = comparing ? $("compare") : $("thread");
  const button = root.querySelector(`[data-call="${CSS.escape(call)}"] .bm`);
  if (button) showPop(button, back, top);
}

const DOCUMENT_BOX = "Add to the document, or send nothing to continue";

function place(item) {
  // In continuation mode a part's actions float under the last line of its text, kept
  // inside the document, since its text can end anywhere on a line.
  const bar = item.querySelector(":scope > .float");
  const doc = item.closest(".doc");
  const rects = item.querySelector(":scope > .msg")?.getClientRects() || [];
  if (!bar || !doc || !rects.length) return;
  const end = rects[rects.length - 1];
  const box = doc.getBoundingClientRect();
  const room = Math.max(0, box.width - bar.offsetWidth);
  bar.style.left = `${Math.min(Math.max(0, end.left - box.left), room)}px`;
  bar.style.top = `${end.bottom - box.top + 2}px`;
}

for (const type of ["pointerover", "focusin"]) {
  document.addEventListener(type, (event) => {
    const item = event.target.closest?.(".doc > .turn");
    if (item) place(item);
  });
}

function editing(item, on) {
  item.querySelector(".msg").hidden = on;
  const bar = item.querySelector(".msgbar"); // gone while a call runs (dropControls)
  if (bar) bar.hidden = on;
  for (const line of item.querySelectorAll(":scope > .att")) line.hidden = on; // "Keeps" says it
  item.querySelector("[data-edit]").hidden = !on;
  const keeps = item.querySelector("[data-edit] .keeps");
  if (keeps && !on) {
    // Cancel brings every chip back.
    for (const chip of keeps.querySelectorAll(".chip")) chip.hidden = false;
    keeps.querySelector(".lead").textContent = keeps.dataset.lead;
    keeps.querySelector(".att:not(.lead)").hidden = false;
  }
  waiting(item.querySelector("[data-edit]"), false);
  if (on) {
    fit(item.querySelector("[data-edit] textarea"));
    item.querySelector("[data-edit] textarea").focus();
  } else item.querySelector('[data-action="edit"]').focus();
}

function continuing(item, on) {
  // Edit on the last reply: a box with its answer, in place of the answer and its toolbar.
  // Cancel puts the answer back as it was.
  const box = item.querySelector("[data-continue]");
  const text = box.querySelector("textarea");
  const msg = item.querySelector(":scope > .msg");
  box.hidden = !on;
  if (!on) text.value = text.defaultValue;
  waiting(box, false);
  msg.hidden = on;
  const bar = item.querySelector(":scope > .tb"); // gone while a call runs (dropControls)
  if (bar) bar.hidden = on;
  shade(); // a shaded copy of the reply goes while the box is open
  if (on) {
    fit(text);
    text.focus();
    text.setSelectionRange(text.value.length, text.value.length); // you go on from its end
  } else item.querySelector('[data-action="reply-edit"]').focus();
}

function waiting(box, on) {
  // Edit's box once its call starts: read-only, its buttons off, until the thread is drawn
  // again with the new reply (or the box opens again after a refusal).
  box.querySelector("textarea").readOnly = on;
  for (const button of box.querySelectorAll("button")) button.disabled = on;
}

function fit(text) {
  // Edit's box grows to its text, up to half the window; then it scrolls.
  text.style.height = "auto";
  text.style.height = `${Math.min(text.scrollHeight + 2, window.innerHeight * 0.5)}px`; // + its border
}

function popBox(pop, which) {
  // One box open at a time, "note" or "other" (another label), each in place of the line
  // that opened it; null closes it, with focus back on that line's button.
  const open = pop.querySelector("[data-note]:not([hidden]), [data-other]:not([hidden])");
  for (const line of pop.querySelectorAll("[data-view], [data-other-view]")) line.hidden = false;
  pop.querySelector("[data-note]").hidden = which !== "note";
  pop.querySelector("[data-other]").hidden = which !== "other";
  if (which) {
    pop.querySelector(which === "note" ? "[data-view]" : "[data-other-view]").hidden = true;
    pop.querySelector(`[data-${which}] textarea, [data-${which}] input`).focus();
  } else if (open) {
    pop.querySelector(open.matches("[data-note]") ? "[data-action=note-edit]" : "[data-action=other-open]").focus();
  }
}

// The replies pop-out and Compare, drawn by the `replies` and `compare` views.
let openList = null; // the open pop-out and the button that opened it
let compareFor = null; // the reply whose message Compare shows

async function openReplies(button) {
  // Opens below the reply's toolbar, with focus on its first control.
  const again = openList && openList.button === button;
  closeReplies(false);
  if (again) return;
  const call = button.closest("[data-call]").dataset.call;
  const box = document.createElement("div");
  box.className = "listpop";
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-label", "Replies to this message");
  box.dataset.call = call;
  try {
    swap(box, await view("replies", { call }));
  } catch (error) {
    notice("!", error.message);
    return;
  }
  rove(box);
  // A redraw while its view came took the button out of the page: use the one drawn now.
  if (!button.isConnected) button = repliesButton(call);
  if (!button) return;
  button.closest(".tb").after(box);
  button.setAttribute("aria-expanded", "true");
  openList = { button, box };
  box.scrollIntoView({ block: "nearest" }); // the thread scrolls to show all of it
  (box.querySelector(".go") || box.querySelector("#more-n") || box.querySelector("button")).focus();
}

function repliesButton(call) {
  // The Replies button of the reply with this call, as the thread is drawn now, or null.
  const buttons = $("thread").querySelectorAll("[data-action=replies]");
  return [...buttons].find((button) => button.closest("[data-call]").dataset.call === call) || null;
}

async function keepReplies(box, focus) {
  // After a redraw that changed the thread (a mark from another tab, say), the pop-out goes
  // back under its reply's toolbar, with the focus it had, then is drawn again, since its
  // list may have changed too. A count typed in More replies stays.
  // A reply no longer drawn (another one picked, or a command running) leaves it closed.
  const button = repliesButton(box.dataset.call);
  if (!button) return;
  button.closest(".tb").after(box);
  button.setAttribute("aria-expanded", "true");
  openList = { button, box };
  if (focus) focus.focus();
  let html;
  try {
    html = await view("replies", { call: box.dataset.call });
  } catch (error) {
    notice("!", error.message);
    return;
  }
  if (openList?.box !== box) return; // closed, or another one opened, meanwhile
  const at = box.contains(document.activeElement) ? document.activeElement : null;
  const typed = box.querySelector("#more-n");
  swap(box, html, null, typed);
  if (typed?.isConnected) $("more-make").textContent = `Make ${typed.value}`;
  rove(box);
  if (!at || at.isConnected) return;
  // The same control in the new list, or the first, as when the pop-out opened.
  const same = [...box.querySelectorAll("button")].find(
    (b) => (at.dataset.switch && b.dataset.switch === at.dataset.switch) || (at.dataset.action && b.dataset.action === at.dataset.action),
  );
  (same || box.querySelector(".go") || box.querySelector("#more-n") || box.querySelector("button")).focus();
}

function closeReplies(returnFocus) {
  if (!openList) return;
  const { button, box } = openList;
  openList = null;
  box.remove();
  button.setAttribute("aria-expanded", "false");
  if (returnFocus) button.focus();
}

// Compare scrolls sideways when its columns don't fit (beside Settings, say). The browser's
// own focus scrolling leaves a control that is partly in view where it is, so a control that
// gets the focus is scrolled into view whole. "nearest" moves it only by its hidden part, so a
// press on its shown part stays on it.
document.addEventListener("focusin", (event) => {
  if ($("compare").contains(event.target)) {
    event.target.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
});

async function openCompare(call) {
  // Compare takes the thread's place; Back to the chat (or Escape) returns to the thread,
  // to the replies button that led here.
  closeReplies(false);
  try {
    swap($("compare"), await view("compare", { call }));
  } catch (error) {
    notice("!", error.message);
    return;
  }
  compareFor = call;
  $("threadarea").hidden = $("cpwrap").hidden = true;
  $("compare").hidden = false;
  $("compare-back").focus();
}

function closeCompare() {
  $("compare").hidden = true;
  $("threadarea").hidden = $("cpwrap").hidden = false;
  const button = document.querySelector(`li[data-call="${CSS.escape(compareFor || "")}"] [data-action="replies"]`);
  (button || $("message")).focus();
}

// Steer a model: the `pairs` view in the thread's place, as
// Compare. Back or Escape returns to where it was opened from. Unsaved text stays while the
// page does: opening it again shows it as it was left, and only a reload loses it.
let pairsOpener = null;
let pairsProfile = null; // the profile whose prompts What the model reads shows

function pairsQuery(name) {
  // The file to open and its profile; and one click's choices, which a redraw keeps.
  const picks = $("steer") ? { drafter: steerPick("steer-drafter"), target: steerPick("steer-target") } : {};
  const query = { ...(name ? { name } : {}), ...(name && pairsProfile ? { profile: pairsProfile } : {}) };
  for (const [key, value] of Object.entries(picks)) if (value) query[key] = value;
  return query;
}

async function drawPairs(name = null) {
  // The view, with `name` open; false, with the sentence shown, when it can't be read. A
  // description typed for one click stays, as unsaved pairs do, unless the view brings one.
  // One changed after a click ended stays too, in place of that click's, and its end goes.
  const kept = $("steer-text") ? [$("steer-text").value, $("steer-name").value] : null;
  try {
    swap($("pairs"), await view("pairs", pairsQuery(name)));
    const box = $("steer-text");
    if (kept && box && !box.readOnly && (steerEdited || !box.value)) {
      [box.value, $("steer-name").value] = kept;
      if (steerEdited) $("steer-end").replaceChildren();
    }
  } catch (error) {
    notice("!", error.message);
    return false;
  }
  docsLinks($("pairs"));
  pairsBack();
  pairsChanged();
  return true;
}

async function drawReads(profile, chip = profile) {
  // What the model reads, for `profile`, from the saved file: the box keeps unsaved text.
  // `profile` null chooses none; the focus goes back to the chip pressed (`chip`).
  pairsProfile = profile;
  const drawn = document.createElement("div");
  try {
    swap(drawn, await view("pairs", pairsQuery($("pairs-name").defaultValue)));
  } catch (error) {
    notice("!", error.message);
    return;
  }
  const reads = drawn.querySelector("#pairs-reads"); // none once the file fails its check
  if (!reads) return void (await drawPairs($("pairs-name").defaultValue || null));
  $("pairs-reads").replaceWith(reads);
  pairsChanged();
  [...reads.querySelectorAll("[data-action=pairs-profile]")].find((b) => b.dataset.reads === chip)?.focus();
}

function pairsBack() {
  $("pairs-back-label").textContent = clarity.state?.conversation_id ? "Back to the chat" : "Back";
}

async function openPairs(opener, name = null) {
  // `name`: a file to open whatever the box holds (the done notice's Read the pairs).
  if (!$("compare").hidden) closeCompare();
  if (name || !$("pairs-text") || !pairsDirty()) {
    if (making(clarity.state?.running)) pairsProfile = clarity.state.running.args.split(" ")[2];
    const open = name || $("pairs-name")?.defaultValue;
    if (!(await drawPairs(open || null))) return;
  }
  pairsOpener = opener;
  pairsBack();
  $("threadarea").hidden = $("cpwrap").hidden = true;
  $("pairs").hidden = false;
  $("pairs-back").focus();
}

function closePairs(returnFocus = true) {
  $("pairs").hidden = true;
  $("threadarea").hidden = $("cpwrap").hidden = false;
  if ($("steer-end")?.querySelector("[data-action=steer-again]")) {
    // A draft that failed the check: its reply, not the top of the long prompt above it.
    document.querySelector("#thread .reply.last")?.scrollIntoView({ block: "start" });
  }
  if (returnFocus) (pairsOpener && pairsOpener.isConnected ? pairsOpener : $("message")).focus();
}

function pairsDirty() {
  const name = $("pairs-name");
  const text = $("pairs-text");
  return name.value !== name.defaultValue || text.value !== text.defaultValue;
}

function pairsChanged() {
  // Edited: "Not saved", Discard, and the Open list waits. A name another file has: "Save replaces it."
  steerWaits();
  if (!$("pairs-text")) return; // the view of a make or one click that runs
  const dirty = pairsDirty();
  const name = $("pairs-name").value;
  if ($("pairs-reads-saved")) $("pairs-reads-saved").hidden = !dirty;
  $("pairs-dirty").hidden = $("pairs-discard").hidden = !dirty;
  const opens = $("pairs-open-waits");
  for (const button of $("pairs").querySelectorAll("[data-action=pairs-open]")) {
    waits(button, opens, dirty ? "Waits until you save or discard your changes." : "");
  }
  const taken = $("pairs-taken");
  const files = taken.dataset.files.split(" ");
  taken.hidden = !name || name === $("pairs-name").defaultValue || !files.includes(name);
  taken.textContent = taken.hidden ? "" : taken.dataset.taken.replace("{name}", () => name);
  saveWaits();
  makeWaits();
}

function saveWaits() {
  // Save waits for a name and a text, then for whatever changes the chat.
  const save = $("pairs-save");
  if (!save || !$("pairs-text") || $("pairs-make")?.dataset.making !== undefined) return;
  const running = clarity.state?.running;
  const why =
    (!$("pairs-name").value || !$("pairs-text").value.trim() ? "Waits until the pairs have a name and a text." : "") ||
    (changing(running) ? waitsFor(running) : "");
  waits(save, $("pairs-save-waits"), why);
}

async function savePairs() {
  const save = $("pairs-save");
  const name = $("pairs-name").value;
  const text = $("pairs-text").value;
  if (!/^[A-Za-z0-9_-]+$/.test(name)) {
    $("pairs-said").textContent = save.dataset.rule; // nothing sent: the name rule
    return;
  }
  const answer = await command("pairs", `save ${name}\n${text}`).catch(unanswered);
  if (answer.handled) return;
  if (answer.error) {
    $("pairs-said").textContent = answer.error;
    return;
  }
  const { saved, replaced } = answer.result;
  if (!(await drawPairs(name))) return;
  $("pairs-said").textContent = save.dataset[replaced ? "replaced" : "saved"].replace("{path}", () => saved);
  $("pairs-save").focus();
}

// Make: the part pairs_make.html draws.
const making = (running) => Boolean(running) && running.command === "vector";

function makeWaits() {
  // Make waits, and says why when pressed. The part's own reason (no profile, a
  // problem, the vector exists) comes first, then unsaved text, then whatever changes the chat.
  const button = $("pairs-make-button");
  if (!button) return;
  const running = clarity.state?.running;
  const why =
    button.dataset.waits ||
    ($("pairs-text") && pairsDirty() ? "Waits until you save or discard your changes." : "") ||
    (clarity.state?.model === "starting" ? "Waits until the model has started." : "") ||
    (changing(running) ? waitsFor(running) : "");
  waits(button, $("pairs-make-waits"), why);
}

function makingHere() {
  // The read's line and Stop in Make's place; every other control in the view
  // waits, and the box and the name can't change, until the make ends.
  const part = $("pairs-make");
  part.dataset.making = "";
  part.querySelector(".pairs-foot").hidden = true;
  $("pairs-making").hidden = false;
  $("pairs-make-said")?.remove();
  $("pairs-made")?.remove();
  for (const control of $("pairs").querySelectorAll("[data-action]")) {
    if (["pairs-back", "pairs-stop"].includes(control.dataset.action)) continue;
    control.setAttribute("aria-disabled", "true");
    control.setAttribute("aria-describedby", "pairs-making-waits");
  }
  for (const box of [$("pairs-text"), $("pairs-name")]) if (box) box.readOnly = true;
}

async function makeVector(button) {
  makingHere();
  $("pairs-stop").focus();
  clarity.sending = true; // this page hears the end from the answer, not by asking /state
  const answer = await command("vector", button.dataset.args).catch(unanswered);
  clarity.sending = false;
  if (answer.handled) return;
  await refresh(); // the chat it ended, if any; and the view, with the make's result
  await madeHere();
  if (answer.dropped) notice("!", answer.error); // no answer came for the view to show
}

async function madeHere() {
  // The view drawn again, with the readout, or why no vector was written.
  const part = $("pairs-make");
  if (!part || part.dataset.making === undefined) return;
  delete part.dataset.making;
  const [, name, profile] = part.dataset.args.split(" ");
  pairsProfile = profile;
  if (!(await drawPairs(name))) return;
  ($("pairs-make-said") || $("pairs-made") || $("pairs-back")).focus();
}

function stopMake() {
  // Stop stays pressable while the model loads, and says it acts once the
  // model has started (the count's first step).
  if (!$("pairs-making-count").textContent) $("pairs-stop-note").classList.remove("vh");
  command("cancel")
    .catch(unanswered)
    .then((answer) => answer.dropped && notice("!", answer.error));
}

clarity.listeners.push((event) => {
  // The count, from each step; the ended chat's line, once its model has started.
  if (event.event !== "making" || !$("pairs-making") || $("pairs-making").hidden) return;
  $("pairs-making-count").textContent = `${event.done} of ${event.total}`;
  $("pairs-stop-note").classList.add("vh");
  const ended = $("pairs-ended");
  if (ended && ended.hidden) {
    ended.textContent = ended.dataset.ended;
    ended.hidden = false;
    refresh(); // the chat has ended: the thread under the view shows the first screen
  }
});

// One click: pairs_steer.html, Steer a model's top part. A
// press sends /steer NAME DRAFTER TARGET with the description; its events move the steps.
const steers = (running) => Boolean(running) && running.command === "steer";
let steerNamed = false; // the name was typed: the description no longer fills it
let steerStarted = false; // the step's model has started, so Stop acts at once
let steerEdited = false; // the description or Name changed since the last click: a redraw keeps them
let steerStopped = false; // Stop was pressed during this click

function steerSlug(text) {
  // Name, from the description's first words: lower case, joined by "-", up to 32 characters.
  let name = "";
  for (const word of text.toLowerCase().match(/[a-z0-9]+/g) || []) {
    const next = name ? `${name}-${word}` : word;
    if (next.length > 32) break;
    name = next;
  }
  const taken = new Set($("steer-ready").dataset.taken.split(" "));
  const base = name;
  for (let n = 2; name && taken.has(name); n++) name = `${base.slice(0, 31 - String(n).length)}-${n}`;
  return name; // Name skips a name one click would refuse as taken
}

function steerTaken(name) {
  // A name the click would refuse as taken, with the click's own sentence, said before it.
  const ready = $("steer-ready");
  const paths = JSON.parse(ready.dataset.paths || "{}");
  const path = Object.hasOwn(paths, name.toLowerCase()) ? paths[name.toLowerCase()] : "";
  return path ? ready.dataset.said.replace("{path}", () => path) : "";
}

const steerPick = (action) => $("steer").querySelector(`[data-action=${action}][aria-pressed=true]`)?.dataset.pick || "";

function steerWaits() {
  // What Steer writes, with Name filled in; or, when pressed, why it waits.
  const go = $("steer-go");
  if (!go || $("steer").dataset.running !== undefined) return;
  const text = $("steer-text").value.trim();
  // Name follows the description until you type one, and holds while a click's end shows:
  // its buttons use that name, and the page can't tell whether a reload's Name was typed.
  // Emptied while it has focus, it stays empty for the name you're about to type.
  const typing = document.activeElement === $("steer-name");
  if (!steerNamed && !typing && !$("steer-end").childElementCount) $("steer-name").value = steerSlug(text);
  const name = $("steer-name").value;
  const as = $("steer-as").dataset.as.replace(name ? "" : " as {name}", "");
  $("steer-as").textContent = as.replace("{target}", () => steerPick("steer-target")).replace("{name}", () => name);
  const line = $("steer-line");
  if (line) line.textContent = line.dataset.line.replaceAll("{name}", () => name);
  if (line) line.hidden = !name;
  const running = clarity.state?.running;
  const why =
    $("steer-ready").dataset.waits ||
    (text ? "" : "Describe the behaviour first.") ||
    (/^[A-Za-z0-9_-]+$/.test(name) ? "" : $("steer-name").dataset.rule) ||
    steerTaken(name) ||
    ($("pairs-text") && pairsDirty() ? "Waits until you save or discard your changes." : "") ||
    (clarity.state?.model === "starting" ? "Waits until the model has started." : "") ||
    (changing(running) ? waitsFor(running) : "");
  waits(go, $("steer-waits"), why);
}

async function steerChoose(element) {
  // A drafter or a target: the part that depends on them drawn again (the description stays).
  $("steer-end").replaceChildren(); // the last click's end: its buttons are for its choices
  for (const button of element.parentElement.querySelectorAll("[data-pick]")) {
    button.setAttribute("aria-pressed", String(button === element));
  }
  const drawn = document.createElement("div");
  try {
    swap(drawn, await view("pairs", { drafter: steerPick("steer-drafter"), target: steerPick("steer-target") }));
  } catch (error) {
    notice("!", error.message);
    return;
  }
  $("steer-ready").replaceWith(drawn.querySelector("#steer-ready"));
  steerWaits();
}

function steerHere(drafter, regen) {
  // The steps in Steer's place, the first one running. The box can't change, the
  // choices wait, and the rest of the view is hidden until the chain ends.
  const part = $("steer");
  part.dataset.running = "";
  part.querySelector(".pairs-foot").hidden = true;
  $("steer-run").hidden = false;
  $("steer-end").replaceChildren();
  $("steer-text").readOnly = $("steer-name").readOnly = true;
  for (const control of part.querySelectorAll("[data-pick]")) control.setAttribute("aria-disabled", "true");
  for (let next = part.nextElementSibling; next; next = next.nextElementSibling) next.hidden = true;
  const ended = $("steer-ended");
  ended.dataset.ended = ended.dataset.ended.replace("{drafter}", () => drafter || "");
  steerStep(drafter || regen ? "draft" : "check"); // Draft again writes the draft again
  steerStarted = Boolean(regen); // Draft again's model is the open chat's
  steerStopped = false;
  steerEdited = false;
  $("steer-draft").hidden = true;
  startWriting(null); // the draft's text, as it streams
}

function steerStep(at, count = "") {
  // Steps before `at` are done (a two-word chain doesn't draft), `at` runs, the rest wait.
  let seen = false;
  for (const step of $("steer-steps").children) {
    const now = step.dataset.step === at ? "running" : seen ? "waiting" : "done";
    seen ||= now === "running";
    step.dataset.state = now;
    step.querySelector(".steer-state").textContent = now === "running" && count ? count : now;
  }
}

async function runSteer(args, drafter = null, regen = false) {
  steerHere(drafter, regen);
  $("steer-stop").focus();
  clarity.sending = true; // this page hears the end from the answer, not by asking /state
  let failed = null;
  try {
    // Draft again: the draft's reply written again, then the chain goes on from it.
    // A stopped regen ends the click as a Stop in the first draft does.
    const first = regen ? await command("regen").catch(unanswered) : null;
    if (first && first.handled) return;
    const cancelled = first?.result?.replies.at(-1).call.stop_type === "cancelled";
    if (first && (steerStopped || cancelled)) failed = $("steer-stop").dataset.stopped;
    else if (first && first.error) failed = first.error;
    else if ((await command("steer", args).catch(unanswered)).handled) return;
  } finally {
    clarity.sending = false;
  }
  await steered(failed);
}

async function steered(failed = null) {
  // The end: the thread on the steered chat with one notice; or the view drawn again with
  // why it ended (`failed`, when /steer didn't say it) and the way on (Draft again, or Make
  // the vector and open the chat), focused, or said in a notice when the view was closed.
  const part = $("steer");
  if (!part || part.dataset.running === undefined) return;
  delete part.dataset.running;
  clarity.steering = true; // the chat changed under the view: it stays open until it's drawn
  try {
    await refresh();
  } finally {
    clarity.steering = false;
  }
  if (!(await drawPairs(null))) return;
  const said = $("steer-said");
  if (said && failed) said.textContent = `! ${failed}`;
  const done = $("steer-done");
  if (!done && said && $("pairs").hidden) {
    // Where the draft is, without the controls the closed view would name.
    const where = $("steer-where") ? ` ${$("steer-where").textContent.split(":")[0]}.` : "";
    return void notice("!", `${said.textContent.replace(/^! /, "")}${where}`);
  }
  if (!done) return void (said || $("steer-text")).focus();
  closePairs(false);
  const [first, ...rest] = done.querySelectorAll("p");
  const box = notice(null, first.textContent, "steer-read", "Read the pairs");
  box.dataset.name = done.dataset.name;
  box.querySelector("p").after(...rest);
  box.querySelector("button").focus();
  $("steer-text").value = ""; // fresh, when opened again
  steerNamed = false;
}

async function readPairs(element) {
  // Read the pairs: the editor on the file one click saved.
  pairsProfile = null;
  await openPairs(element, element.closest("[data-name]").dataset.name);
}

function stopSteer() {
  // Stop stays pressable while a model loads, and says when it acts.
  const at = $("steer-steps").querySelector("[data-state=running]")?.dataset.step;
  const note = $("steer-stop-note");
  if (at === "open") note.textContent = note.dataset.opening;
  if (at === "open" || (["draft", "make"].includes(at) && !steerStarted)) note.classList.remove("vh");
  steerStopped = true;
  command("cancel")
    .catch(unanswered)
    .then((answer) => answer.dropped && notice("!", answer.error));
}

clarity.listeners.push((event) => {
  // Each step as it begins, the make's count, and the ended chat's line once the drafter has
  // started.
  if (!$("steer-run") || $("steer-run").hidden) return;
  if (event.event === "making") {
    steerStep("make", `${event.done} of ${event.total}`);
    steerStarted = true; // the maker has started
    $("steer-stop-note").classList.add("vh");
  }
  const draft = $("steer-draft");
  if (event.event === "text" && $("steer-steps").querySelector("[data-state=running]")?.dataset.step === "draft") {
    const w = clarity.writing; // the draft, read-only, as it streams: its answer, not its reasoning
    draft.textContent = controls(w.parts ? w.parts.answer : w.text);
    draft.hidden = false;
    draft.scrollTop = draft.scrollHeight;
  }
  if (event.event !== "steer") return;
  steerStep(event.step);
  $("steer-stop-note").classList.add("vh");
  steerStarted = event.step !== "make"; // the draft step begins once its model has started
  if (event.step !== "draft") return;
  const ended = $("steer-ended");
  ended.textContent = ended.dataset.ended;
  ended.hidden = !ended.dataset.ended;
});

// The side panel (Settings and Details): a view drawn beside the thread. It's drawn
// again after every redraw, so its controls wait, or stop waiting, with the page.
let panelOf = null; // { name, params, opener }

let panelAsked = 0;
let redrawing = false; // while showPanel swaps the panel's contents
let panelOpening = 0; // the call asked by a control (an opener) still on its way, if any

function pressOne(choice) {
  for (const button of choice.parentElement.children) {
    button.setAttribute("aria-pressed", String(button === choice));
  }
}

function showPane(pane) {
  // The prompt, or the reply, as Text, Whitespace or Token IDs: one pane shown at a time.
  pressOne(pane);
  const section = pane.closest("details");
  const caption = section.querySelector("[data-caption]");
  if (caption) caption.hidden = pane.dataset.pane === "ids"; // nothing is marked in the IDs
  for (const pre of section.querySelectorAll("pre[data-pane]")) {
    pre.hidden = pre.dataset.pane !== pane.dataset.pane;
  }
  toPrefill(section);
}

function toPrefill(root) {
  // A long prompt's box opens scrolled to the prefill at its end, with a line above it.
  for (const pre of root.querySelectorAll("pre[data-pane]:not([hidden])")) {
    const mark = pre.querySelector("mark.prefill");
    if (!mark) continue;
    const top = mark.getBoundingClientRect().top - pre.getBoundingClientRect().top + pre.scrollTop;
    pre.scrollTop = Math.max(0, top - 24);
  }
}

// Settings' sections open or closed as you left them, kept while other panels show or the
// panel is closed; a redraw of Settings itself keeps them anyway.
const settingsOpen = new Map();

function showPlain(plain) {
  // The reply labelled, or as one plain block: the same characters, drawn bare.
  pressOne(plain);
  plain.closest("details").classList.toggle("bare", plain.dataset.plain === "true");
}

// A setting's box: a number box, or a text box (prefill) where line breaks are kept.
const ROW_BOX = "#panel .srow :is(input.num, textarea[data-text])";

async function showPanel(name, params, opener) {
  // The newest call wins; a redraw (no opener) for a panel closed or changed meanwhile
  // draws nothing, so a late view can't reopen it or take the focus. A redraw never
  // outranks a panel you asked for that's still on its way:
  // it isn't asked at all, and the panel you asked for redraws itself when it lands.
  if (!opener && panelOpening) return;
  const asked = ++panelAsked;
  if (opener) panelOpening = asked;
  let html;
  try {
    // A redraw while a command runs is answered at once or not at all (null): a read queued
    // then waits until the command ends. The panel stays as drawn until a redraw whose reads
    // run at once: in a sweep, the one when a start ends; at the latest, the command's end.
    html = await view(name, opener ? params : { ...params, redraw: "1" });
  } catch (error) {
    if (asked !== panelAsked) return;
    if (!opener) {
      // Any panel's redraw waits behind any command, so one sent just before a new chat
      // starts is answered for that chat (Details' call isn't in it). The new chat's redraw
      // closes or redraws the panel, so a refusal is said only while /state names this chat.
      const shown = clarity.state?.conversation_id;
      const now = await command("state").catch(() => null); // unread: say the refusal
      if (asked !== panelAsked || (now?.result ? now.result.conversation_id : shown) !== shown) return;
    }
    notice("!", error.message);
    return;
  } finally {
    if (panelOpening === asked) panelOpening = 0;
  }
  if (html === null || asked !== panelAsked || (!opener && (!panelOf || panelOf.name !== name))) return;
  // Read what's focused and open when the new panel lands, not when it was asked for.
  const focused = document.activeElement && $("panel").contains(document.activeElement)
    ? document.activeElement.id
    : null;
  const sections = new Map([...$("panel").querySelectorAll("details[data-key]")].map((d) => [d.dataset.key, d.open]));
  // The switches you pressed in each section (Text, Whitespace or Token IDs; Labelled or One
  // plain block), as the open states, so a redraw shows each section as you left it.
  const switches = "details[data-key] .seg :is([data-pane], [data-plain])[aria-pressed=true]";
  const pressed = [...$("panel").querySelectorAll(switches)].map(
    (button) => [button.closest("details").dataset.key, button.dataset.pane, button.dataset.plain],
  );
  // A setting's box you're typing in, on a redraw of the same view, such as the one at a
  // reply's end. Its new copy would hold the value in use, with the caret at its start.
  const live = document.activeElement;
  const sameView = !opener && panelOf && panelOf.name === name && panelOf.params.call === params.call;
  const typing = sameView && live && live.matches(ROW_BOX) ? live : null;
  // Kept, if the value in use hasn't changed: a box with an edit not yet sent, or one holding
  // the value in use (selected to type over, say). Once sent, the redraw shows the value in
  // use, so a refused value doesn't stay in the box to be sent again on leaving it.
  const unsent = typing && "unsent" in typing.dataset;
  const keep = typing && (unsent || typing.value === typing.defaultValue) ? typing : null;
  redrawing = true; // Chrome fires change on a focused box as it's removed: that isn't you
  try {
    // With the new copy's attributes (waiting or not), and still unsent, so the next redraw
    // keeps it too.
    const kept = swap($("panel"), html, null, keep);
    if (kept && unsent) keep.dataset.unsent = "";
    if (kept && keep.focusedWaiting && !keep.readOnly) {
      // Chrome takes no typing in a box that got the focus while it waited until the focus
      // leaves and comes back, which drops the selection. While it waited you could select
      // or place the caret, not edit, so the whole value is selected: typing replaces it.
      keep.blur();
      keep.focus();
      keep.select();
    }
  } finally {
    redrawing = false;
  }
  const left = name === "settings" && panelOf?.name !== "settings" ? settingsOpen : new Map();
  for (const section of $("panel").querySelectorAll("details[data-key]")) {
    const key = section.dataset.key;
    if (sections.has(key) && !left.size) section.open = sections.get(key); // as left
    else if (left.has(key)) section.open = left.get(key);
  }
  for (const [key, pane, plain] of pressed) {
    const section = $("panel").querySelector(`details[data-key="${key}"]`);
    const button = section?.querySelector(pane ? `.seg [data-pane="${pane}"]` : `.seg [data-plain="${plain}"]`);
    if (button) (pane ? showPane : showPlain)(button);
  }
  const opening = !panelOf || panelOf.name !== name || opener;
  const same = panelOf && panelOf.name === name && panelOf.params.call === params.call;
  panelOf = {
    name,
    params,
    opener: opener || (panelOf && panelOf.opener),
    refusal: same && !opener ? panelOf.refusal : null, // a replay's refusal, kept on redraws
  };
  const method = clarity.noEmbedder && $("panel").querySelector("[data-setting=search_method] [data-no-embedder]");
  if (method) {
    const note = method.closest(".srow").querySelector(".note");
    note.textContent = method.dataset.noEmbedder;
    note.hidden = false;
  }
  const row = clarity.rowRefused && $("panel").querySelector(`.srow[data-setting="${clarity.rowRefused.name}"]`);
  if (name === "settings" && row) showRefusal(row, clarity.rowRefused.sentence); // kept on redraws
  const refused = $("panel").querySelector(".refused");
  if (panelOf.refusal && refused) {
    refused.textContent = panelOf.refusal;
    refused.hidden = false;
  }
  $("panel").hidden = false;
  if (!same) $("panel").scrollTop = 0; // another view starts at its top
  if (!same) toPrefill($("panel"));
  $("branches-button").setAttribute("aria-expanded", String(name === "branches"));
  docsLinks($("panel"));
  shade();
  if (name === "branches") markedOnly(Boolean(clarity.markedOnly));
  const again = focused && $(focused);
  if (again) again.focus();
  else if (opening) $("panel-title").focus();
}

function settingsWait() {
  // The panel as drawn before the start, its controls waiting and saying why, as the
  // server draws them during a reply.
  const body = $("panel").querySelector(".body");
  if (!body) return;
  let waits = $("settings-waits");
  if (!waits) {
    waits = document.createElement("p");
    waits.className = "waits";
    waits.id = "settings-waits";
    body.prepend(waits);
  }
  waits.textContent = "Waits until the model has started.";
  if ($("try-line")) $("try-line").textContent = ""; // a plan for the strength being left
  for (const control of body.querySelectorAll("[data-set], [data-action=reset-all], [data-action=try-strengths], input")) {
    control.setAttribute("aria-disabled", "true");
    control.setAttribute("aria-describedby", "settings-waits");
    if (control.type === "number" || control.type === "text") control.readOnly = true;
  }
}

function docsLinks(root) {
  for (const link of root.querySelectorAll("a[data-docs]")) {
    link.href = `${clarity.docs || ""}${link.dataset.docs}`; // the guide at this version
  }
}

function closePanel() {
  // Focus goes back to the control that opened the panel, or the one drawn in its place.
  // A view still on its way is now older than this close, so it can't reopen the panel.
  panelAsked += 1;
  panelOpening = 0;
  const opener = panelOf && panelOf.opener;
  panelOf = null;
  clarity.rowRefused = null;
  clarity.noEmbedder = false;
  $("panel").hidden = true;
  $("branches-button").setAttribute("aria-expanded", "false");
  shade(); // clears the shading
  let back = opener;
  if (opener && !opener.isConnected) {
    const call = opener.closest("[data-call]")?.dataset.call;
    const scope = call ? document.querySelector(`[data-call="${CSS.escape(call)}"]`) : document;
    back = scope && scope.querySelector(`[data-action="${opener.dataset.action}"]`);
  }
  (back || $("message")).focus();
}

function showRefusal(row, sentence) {
  // A refusal's sentence under its row, and the value still in use.
  const refused = row.querySelector(".refused");
  refused.textContent = sentence;
  refused.hidden = false;
  const note = row.querySelector(".note");
  note.textContent = `Not applied: the next reply still uses ${note.dataset.inUse}.`;
  note.hidden = false;
}

function clearRefusal(row) {
  // Its sentence names the value refused: once the box holds another, it goes.
  clarity.rowRefused = null;
  row.querySelector(".refused").hidden = true;
  row.querySelector(".note").hidden = true;
  for (const box of row.querySelectorAll("[aria-invalid]")) box.removeAttribute("aria-invalid");
}

function refuseRow(row, box, sentence) {
  // A refusal shows its sentence under its row, kept until the next change or until you type
  // in its box, and a box keeps what you typed.
  clarity.rowRefused = { name: row.dataset.setting, sentence };
  showRefusal(row, sentence);
  if (box && (box.tagName === "INPUT" || box.tagName === "TEXTAREA")) box.setAttribute("aria-invalid", "true");
  const slider = row.querySelector('input[type="range"]');
  if (slider) slider.value = slider.getAttribute("value");
}

async function setting(args, row = null, box = null) {
  // /set NAME VALUE, or /set NAME (back to the profile's value). A row's refusal shows
  // under it: a box's, or a button's (a preset's).
  clarity.rowRefused = null;
  // Save's confirm in Compare would write the strength this leaves: it closes, as on Use.
  if (args.startsWith("steering_scale") && $("keep-confirm")) $("keep-confirm").hidden = true;
  const chat = clarity.state && clarity.state.conversation_id;
  // The row's tag says where its value comes from: while it's set, neither the old place nor
  // the new one, until the panel is drawn again.
  const tag = row && row.querySelector(".tag");
  const was = tag && tag.textContent;
  if (tag) tag.textContent = "setting…";
  const answer = await command("set", args).catch(unanswered);
  if (tag && (answer.handled || answer.error)) tag.textContent = was;
  if (answer.handled) return;
  const sentence = answer.error && answer.error.replace(/^\/set: /, ""); // no command line here
  if (await chatLost(answer, chat)) return; // a new size failed and so did the old one
  if (answer.error && row && panelOf && panelOf.name === "settings" && !panelOpening) {
    // The model's restart redrew the panel meanwhile: the refusal goes under the row now.
    // (With Settings closed, as Escape on a box closes it, or another view open or on its
    // way, as Details clicked from the box, no row shows it: a notice does.)
    const live = $("panel").querySelector(`.srow[data-setting="${row.dataset.setting}"]`) || row;
    refuseRow(live, live === row ? box : null, sentence);
    return;
  }
  if (answer.error) notice("!", sentence);
  else if (answer.result?.notices?.length) notice(null, answer.result.notices.join(" ")); // a prefill's
  // The bge-m3 notice: meaning chosen and bge-m3 isn't fetched. Its words go under the method
  // row each time the panel is drawn, until the next change.
  clarity.noEmbedder = (answer.result?.warnings || []).some((w) => w.state === "no_embedder");
  await refresh();
  if (!$("compare").hidden) await redrawCompare(compareFor); // its heads name the chat's strength
}

// Branches: the top bar's count of branch ends, shown from the second one, and the
// panel of branch ends and marked replies ("Marked only" filters it in the page).
async function countBranches(chat) {
  // /branches waits its turn (behind a reply, say), so one count at a time, and one more
  // after it if a redraw asked meanwhile; the button keeps its count until then.
  if (clarity.counting) {
    clarity.recount = true;
    return;
  }
  clarity.counting = true;
  try {
    const answer = chat ? await command("branches", "all").catch(unanswered) : null;
    const ends = answer && answer.result ? answer.result.ends.length : 0;
    $("branches-count").textContent = String(ends);
    $("branches-button").setAttribute("aria-label", `Branches, ${ends}`); // its name when narrow
    $("branches-button").hidden = ends < 2;
  } finally {
    clarity.counting = false;
  }
  if (clarity.recount) {
    clarity.recount = false;
    countBranches(Boolean(clarity.state.conversation_id));
  }
}

function markedOnly(on) {
  clarity.markedOnly = on;
  const button = $("marked-only");
  if (!button) return;
  button.setAttribute("aria-pressed", String(on));
  for (const part of $("panel").querySelectorAll("[data-list]")) {
    part.hidden = (part.dataset.list === "marked") !== on;
  }
}

function reveal(turn) {
  // A marked reply picked in Branches: its branch is drawn; scroll to it and outline it.
  const item = $("thread").querySelector(`li[data-turn="${CSS.escape(turn)}"]`);
  if (!item) return;
  item.scrollIntoView({ block: "center" });
  item.classList.add("revealed");
}

// Probabilities: while its section is open, the reply is drawn shaded, token by
// token, from the panel's copy; picking a token shows its chance and alternatives. Tokens
// that can't be placed in the reply are listed in the panel instead.
const TOKENS = "#thread .msg.shaded .tok, #panel .toklist .tok";

function shade() {
  // Unhides only the reply it hid (Edit hides one too).
  for (const old of $("thread").querySelectorAll(".msg.shaded")) old.remove();
  for (const msg of $("thread").querySelectorAll(".msg[data-shaded]")) {
    msg.hidden = false;
    delete msg.dataset.shaded;
  }
  const section = $("panel").hidden ? null : $("panel").querySelector('details[data-key="probs"]');
  const shaded = section && section.open && section.querySelector(".msg.shaded");
  if (!shaded) return;
  const item = $("thread").querySelector(`li[data-call="${CSS.escape(section.dataset.call)}"]`);
  if (!item || item.querySelector("[data-continue]:not([hidden])")) return;
  const copy = shaded.cloneNode(true);
  copy.hidden = false;
  copy.setAttribute("role", "group");
  copy.setAttribute("aria-label", "The reply, token by token; arrow keys move between them");
  const msg = item.querySelector(".msg");
  msg.hidden = true;
  msg.dataset.shaded = "";
  msg.after(copy);
}

function pickToken(token) {
  // One token selected, its details shown in the panel; one Tab stop for the tokens.
  const tokens = [...token.parentElement.querySelectorAll(".tok")];
  for (const t of tokens) {
    t.setAttribute("aria-pressed", String(t === token));
    t.tabIndex = t === token ? 0 : -1;
  }
  for (const info of $("panel").querySelectorAll(".tokinfo")) {
    info.hidden = info.dataset.i !== token.dataset.i;
  }
  token.focus();
}

document.addEventListener("toggle", (event) => {
  if (event.target.matches && event.target.matches('#panel details[data-key="probs"]')) shade();
  if (panelOf?.name === "settings" && event.target.matches?.("#panel details[data-key]")) {
    settingsOpen.set(event.target.dataset.key, event.target.open);
  }
}, true);

async function replay(call, button) {
  // Replay re-sends the call; Stop sends /cancel. The section says "Replaying…" until the
  // command ends, then the panel is drawn again with the replay's result.
  const section = button.closest("details");
  const status = document.createElement("p");
  status.className = "st";
  status.setAttribute("role", "status");
  status.textContent = "Replaying…";
  const stop = document.createElement("button");
  stop.type = "button";
  stop.className = "btn";
  stop.dataset.action = "replay-stop";
  stop.textContent = "Stop";
  button.replaceWith(status, stop);
  stop.focus();
  clarity.sending = true;
  if (panelOf) panelOf.refusal = null;
  const answer = await command("replay", call)
    .catch((error) => {
      const lost = unanswered(error);
      if (!lost.handled) notice("!", lost.error);
      return lost;
    })
    .finally(() => (clarity.sending = false));
  if (answer.handled) return;
  if (panelOf && answer.error) panelOf.refusal = answer.error;
  await showPanel("details", { call });
  await refresh();
  const again = $("panel").querySelector('[data-action="replay"]');
  if (again) again.focus();
  else if (section) section.focus();
}

document.addEventListener("input", (event) => {
  if (event.target.closest("#pairs")) pairsChanged();
  if (event.target.matches?.(ROW_BOX)) event.target.dataset.unsent = ""; // till sendRow
  const edited = event.target.closest?.("#panel .srow");
  if (edited && clarity.rowRefused?.name === edited.dataset.setting) clearRefusal(edited);
  const slider = event.target.closest('#panel input[type="range"]');
  if (slider) $(slider.dataset.mirror).value = slider.value; // the box follows the slider
});

document.addEventListener("focusin", (event) => {
  const box = event.target.matches?.(ROW_BOX) && event.target;
  if (box) box.focusedWaiting = box.readOnly; // showPanel focuses it again once it's editable
});

document.addEventListener("change", (event) => {
  // A row sends /set when a slider is released, or on Enter in a box or leaving it.
  const input = event.target.closest("#panel input, #panel textarea[data-text]");
  if (input && !redrawing) sendRow(input);
});

function sendRow(input) {
  const box = input.type === "range" ? $(input.dataset.mirror) : input;
  delete box.dataset.unsent; // sent (or refused here): a redraw shows the value in use
  if (input.getAttribute("aria-disabled") === "true") {
    box.value = box.defaultValue; // it waits: back to the value in use, which a redraw keeps
    if (panelOf) showPanel(panelOf.name, panelOf.params); // not once Escape has closed it
    return;
  }
  // Text goes as a TOML string, so its edge spaces and line breaks arrive as typed; empty
  // text is a value too ("", off). JSON's escapes are TOML's, but for DEL, which TOML wants
  // escaped.
  if ("text" in box.dataset) {
    const text = JSON.stringify(box.value).replace(/\x7f/g, "\\u007f");
    setting(`${box.dataset.name} ${text}`, box.closest(".srow"), box);
    return;
  }
  // An empty box (or one a number box can't read) would send /set NAME, which puts the
  // setting back: refused here instead, and nothing is sent.
  if (!box.value.trim()) refuseRow(box.closest(".srow"), box, "Type a value; an empty box changes nothing.");
  else setting(`${box.dataset.name} ${box.value}`, box.closest(".srow"), box);
}

// --- Attach: the paperclip, the sheet and the chips
//
// The file goes to /upload as it is; the sheet is the `attach` view, drawn from `/attach ID
// [range] check`, so every number and sentence is the server's. A changed range asks for
// the sheet again (the extraction is cached: no second reading). Add sends the checked
// choice's command, and only once its count is the boxes' range.

// phase: uploading, reading, sheet or stopped; attempt numbers each file, asked each read.
const attaching = { upload: null, name: "", phase: null, attempt: 0, asked: 0, abort: null, timer: null, adding: false };

function readingLine(state) {
  // A file read that this page didn't start (a reload or another tab's, mid-read) still
  // shows, with its Cancel.
  const running = state.running;
  const on = Boolean(state.reading) && Boolean(running) && running.command === "attach" && !attaching.phase;
  $("reading-line").hidden = !on;
  if (!on) {
    $("reading-line").replaceChildren();
    return;
  }
  const cancel = sheetButton("Cancel", "reading-cancel", "linkbtn");
  cancel.dataset.upload = (running.args || "").split(" ")[0];
  $("reading-line").replaceChildren(`Reading ${state.reading.name}…`, " ", cancel);
}

function newWithoutAChat() {
  // New chat with no chat open (the first screen, or a model starting): the picker, where
  // you choose the profile; it waits during a start and says why.
  closeDrawer(false);
  if ($("picker-button").getAttribute("aria-disabled") === "true") {
    const why = $("picker-waits");
    if (why) why.classList.remove("vh");
  } else {
    openPicker();
  }
}

// --- Try strengths and Add a seed: /sweep steering_scale, from Settings' Strength row and
// from Compare. The thread stays on the reply the sweep started from (/state draws it
// there); its line says the strength being tried. This page hears the end from the answer.

function strengthWords(value) {
  // A strength as Python's repr writes it, so the page's words match the log and /set: 2.0,
  // 0.375, 1e-05, 1e+16. Both write the shortest digits that read back the same; Python
  // switches to an exponent below 1e-4 or from 1e16 on, with at least two digits after e.
  const [digits, exponent] = value.toExponential().split("e");
  const e = Number(exponent);
  if (e < -4 || e >= 16) return `${digits}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
  if (Object.is(value, -0)) return "-0.0";
  return Number.isInteger(value) ? value.toFixed(1) : String(value);
}

function sweepMoved(event) {
  // The sweep's place, for Stop's label and Add a seed's line; its "of n" for the ending.
  // Add a seed counts its first reply, made before the sweep, as 1.
  clarity.sweepPlace = event;
  clarity.sweepN = event.n;
  $("stop-label").textContent = event.k < event.n ? "Stop the rest" : "Stop";
  const line = $("cmp-seeds")?.querySelector(".sl");
  if (clarity.addingSeed && line) {
    line.textContent = `Adding a seed: strength ${strengthWords(event.value)} (${event.k + 1} of ${event.n + 1})…`;
  }
}

function sweepEnding(result, name, before = 0) {
  // How a sweep ended short, as [strong, sentence] pairs: stopped by you, failed, or the
  // model not started again at the chat's strength. None when it ended as planned. `name`
  // is the button that ran it: Try strengths or Add a seed; `before`, the replies its count
  // starts after (Add a seed's first).
  const lines = [];
  const last = result.values[result.values.length - 1];
  const n = (clarity.sweepN ?? result.values.length) + before;
  const where = last && `strength ${strengthWords(last.value)} (${result.values.length + before} of ${n})`;
  if (result.cancelled) {
    const cut = last?.replies.at(-1)?.call.stop_type === "cancelled";
    const kept = cut ? ` The reply at strength ${strengthWords(last.value)} is cut short and stays in its row.` : "";
    lines.push([null, `You stopped ${name} at ${where}.${kept}`]);
  }
  else if (result.stopped) lines.push(["!", `Failed: at ${where}, ${result.stopped}`]);
  const back = result.not_back;
  if (back) {
    const now = strengthWords(result.setting.value);
    const to = strengthWords(back.value);
    const way = back.origin === "profile" ? `press Back to ${to} (profile) in Settings' Strength row` : `set steering_scale to ${to} in Settings`;
    lines.push([
      "!",
      `The model didn't start again at strength ${to} (${back.reason.replace(/\.$/, "")}). This chat is at strength ${now} now. To go back, ${way}.`,
    ]);
  }
  return lines;
}

async function sweep(args) {
  // /sweep, with Stop shown and the thread put; the answer, once the page has drawn its end.
  clarity.sending = true;
  clarity.sweepPlace = clarity.sweepN = null;
  showWriting({ command: "sweep" });
  const answer = await command("sweep", args)
    .catch(unanswered)
    .finally(() => (clarity.sending = false));
  await refresh();
  return answer;
}

async function tryStrengths() {
  // Settings' Try strengths: the chat's own strengths, then Compare. A sweep that made
  // nothing (stopped before its first reply) says so in the thread: Compare would show one
  // reply.
  closePanel();
  notice(null, null);
  const running = sweep("steering_scale"); // Stop is shown before its first wait
  $("stop").focus();
  const answer = await running;
  if (answer.handled || (await chatLost(answer, true))) return;
  if (answer.error) {
    notice("!", answer.error.replace(/^\/\w+: /, "")); // no command line here
    return;
  }
  const result = answer.result;
  const ending = sweepEnding(result, "Try strengths");
  const made = result.values.length === 0 || result.values.some((value) => value.replies.length);
  const call = $("thread").querySelector("li.reply.last")?.dataset.call;
  if (!made || !call) {
    // One notice, whole: a stop and a start back that failed are both said.
    if (ending.length) {
      const strong = ending.some(([s]) => s) ? "!" : null;
      notice(strong, ending.map(([, sentence]) => sentence).join(" "));
    }
    $("message").focus();
    return;
  }
  await openCompare(call);
  for (const [strong, sentence] of ending.reverse()) compareSay(strong, sentence);
}

async function chatLost(answer, chat, earlier = []) {
  // A command that failed and left no chat (a start failed, and so did the start back):
  // the profiles open, as at the start, with the failure above them. True when it did.
  // `chat`: whether a chat ran before the command. `earlier`: refusals said before it.
  if (!answer.error || !chat) return false;
  const now = (await command("state").catch(unanswered)).result;
  if (!now || now.conversation_id || now.model === "starting") return false;
  await refresh();
  closePanel();
  if (!$("compare").hidden) closeCompare();
  notice("! Failed:", [...earlier, answer.error.replace(/^\/\w+: /, "")].join(" ")); // no command line here
  openPicker("first");
  return true;
}

function compareSay(strong, sentence) {
  // A line at Compare's top, as notice() has it above the message box: an alert when
  // something failed (strong), else a status, such as where a sweep stopped. Compare goes back
  // to its top left, where the line is.
  $("compare").prepend(sayBox(strong, sentence));
  $("compare").scrollTo(0, 0);
}

async function redrawCompare(call) {
  // Compare drawn again for `call` (the reply now shown), where it is. A card's Reasoning
  // stays as you left it (the cards are drawn again, closed).
  const html = await view("compare", { call }).catch((error) => {
    // Said in Compare, where you are (the notice line is under the hidden thread).
    const lost = unanswered(error);
    if (!lost.handled) compareSay("!", lost.error);
    return null;
  });
  if (html === null) return false;
  const open = [...$("compare").querySelectorAll("details.reasoning[open]")].map((d) => d.closest("[data-call]").dataset.call);
  swap($("compare"), html, (body) => {
    for (const d of body.querySelectorAll("details.reasoning")) d.open = open.includes(d.closest("[data-call]").dataset.call);
  });
  compareFor = call;
  return true;
}

function compareWaits(sentence) {
  // While Use or Add a seed runs, the other buttons wait; the seed line says what runs. An
  // open Save confirm closes: its Save would write the strength the command leaves.
  if ($("keep-confirm")) $("keep-confirm").hidden = true;
  for (const button of $("compare").querySelectorAll("[data-action=use-strength], [data-action=add-seed], [data-action=save-strength]")) {
    button.setAttribute("aria-disabled", "true");
  }
  $("cmp-seeds").querySelector(".sl").textContent = sentence;
}

async function useStrength(element) {
  // "Use V in this chat": /set steering_scale V, or back to the profile's strength. On
  // llama.cpp the model starts again first, which the seed line says while it does.
  if (element.dataset.starting) compareWaits(element.dataset.starting);
  const answer = await command("set", element.dataset.args).catch(unanswered);
  if (answer.handled || (await chatLost(answer, true))) return;
  await refresh();
  await redrawCompare(compareFor);
  if (answer.error) compareSay("!", answer.error.replace(/^\/\w+: /, "")); // no command line here
  $("compare-back").focus();
}

// --- Save V to the profile: /keep steering_scale, from Compare's column for the chat's own
// strength. Its check fills the confirm with the file's line before and after; a refusal,
// and the saved line, show at Compare's top.

function compareNotice(strong, sentence) {
  for (const old of $("compare").querySelectorAll(":scope > .problem, :scope > .status")) old.remove();
  compareSay(strong, sentence);
}

async function saveStrength() {
  const answer = await command("keep", "steering_scale check").catch(unanswered);
  if (answer.handled) return;
  if (answer.error) return compareNotice("!", answer.error);
  const kept = answer.result;
  if (kept.already) return compareNotice(null, kept.already);
  $("keep-where").textContent = `${kept.path}, line ${kept.line} changes from`;
  $("keep-before").textContent = kept.before;
  $("keep-after").textContent = kept.after;
  $("keep-confirm").hidden = false;
  $("compare").scrollTo(0, 0); // the confirm is at Compare's top left; Cancel's focus can cut it
  $("keep-cancel").focus();
}

function keepCancel() {
  // Back to the Save that opened it: the column head's, or under 700 px the card's.
  $("keep-confirm").hidden = true;
  const saves = [...$("compare").querySelectorAll("[data-action=save-strength]")];
  saves.find((button) => button.offsetParent)?.focus();
}

async function keepSave() {
  const answer = await command("keep", "steering_scale").catch(unanswered);
  if (answer.handled) return;
  if (answer.error) {
    keepCancel();
    return compareNotice("!", answer.error);
  }
  await refresh();
  await redrawCompare(compareFor);
  const { path, after, already } = answer.result;
  compareNotice(null, already || `Saved to ${path}: steering_scale = ${after.match(/=\s*([^\s#]+)/)[1]}.`);
  $("compare-back").focus();
}

function pressStop() {
  // Stop, the thread's or Add a seed's line's. Add a seed notes the press, so its click ends
  // there even when the cancel lands as the reply ends whole and stops nothing.
  clarity.seedStopped = true;
  command("cancel").catch(unanswered);
}

async function addSeed(values) {
  // A new reply at a new seed, then the same strengths again at that seed: Compare's own
  // values, not the chat's (after Use they differ). Compare stays open; its seed line says
  // where it is, and it's drawn again at the end, or opened if you went back to the chat.
  // Stop sits in the seed line too, as the thread's is hidden behind Compare; stopped during
  // the first reply, the click ends there, as a stopped Draft again does. However it ends,
  // the thread is back on the reply it showed before.
  const shown = $("thread").querySelector("li.reply.last")?.dataset.turn;
  compareWaits($("compare").querySelector("[data-action=add-seed]")?.dataset.adding || "Adding a seed…");
  const stop = document.createElement("button");
  stop.type = "button";
  stop.className = "btn sm";
  stop.dataset.action = "stop-seed";
  stop.textContent = "Stop";
  $("cmp-seeds").append(stop);
  stop.focus();
  clarity.seedStopped = false;
  clarity.sending = true;
  const made = await command("regen", "")
    .catch(unanswered)
    .finally(() => (clarity.sending = false));
  if (made.handled) return;
  const cancelled = made.result?.replies.at(-1)?.call.stop_type === "cancelled";
  let answer = made;
  if (!made.error && !cancelled && !clarity.seedStopped) {
    clarity.addingSeed = true;
    answer = await sweep(`steering_scale ${values}`);
    clarity.addingSeed = false;
    if (answer.handled || (await chatLost(answer, true))) return;
  }
  const ending = answer.result?.values ? sweepEnding(answer.result, "Add a seed", 1) : []; // kept if the switch fails
  await refresh();
  const now = $("thread").querySelector("li.reply.last")?.dataset.turn;
  if (shown && now && now !== shown) {
    const back = await command("switch", shown).catch(unanswered);
    if (back.handled) return;
    await refresh();
    if (back.error && !answer.error) answer = back;
  }
  stop.remove();
  const call = $("thread").querySelector("li.reply.last")?.dataset.call || compareFor;
  if ($("compare").hidden) await openCompare(call);
  else await redrawCompare(call);
  if (answer === made && (cancelled || clarity.seedStopped)) {
    const kept = cancelled ? ", which is cut short and stays in its row" : "";
    compareSay(null, `You stopped Add a seed at its first reply${kept}.`);
  }
  else if (answer.error) compareSay("!", answer.error);
  for (const [strong, sentence] of ending.reverse()) compareSay(strong, sentence);
  $("compare").querySelector("[data-action=add-seed]")?.focus();
}

function clipWhy(running) {
  // The paperclip waits while a model starts or anything that changes the chat runs (a
  // reply, a Replay), and says why when pressed.
  if (clarity.state && clarity.state.model === "starting") return "Waits until the model has started.";
  if (changing(running) || clarity.sending) return waitsFor(running);
  return "";
}

function waitsFor(running) {
  if (running && running.command === "sweep") return "Waits until the strengths are tried.";
  return running && WRITES.has(running.command) ? "Waits until the reply is done." : "Waits until the command is done.";
}

function pickFile() {
  // In a chat-mode chat the picker opens in the press itself, so the browser keeps the
  // press's permission to open it. In text mode
  // nothing opens: the session's refusal says why, as a refusal.
  const why = clipWhy(clarity.state.running); // a Replay this page sent, not yet drawn
  if (why) {
    $("clip-waits").textContent = why;
    return;
  }
  $("clip-waits").textContent = "";
  if (clarity.state.mode === "chat") {
    // A fresh input for each press, with the same id, which the QA driver uploads to: Firefox
    // sometimes never opened a second picker on one input.
    const fresh = $("attach-file").cloneNode();
    $("attach-file").replaceWith(fresh);
    fresh.click();
    return;
  }
  command("attach")
    .catch(unanswered)
    .then((answer) => answer.error && notice("!", answer.error));
}

function sheetHead(title, close) {
  // The sheet's head, as the template draws it: a document icon, the title and, once
  // nothing is being read, ×.
  const head = document.createElement("div");
  head.className = "shhd";
  const h2 = document.createElement("h2");
  h2.id = "attach-title";
  h2.tabIndex = -1;
  h2.append(icon("doc"), title);
  head.append(h2);
  if (close) {
    const x = sheetButton("", "attach-close", "iconbtn");
    x.setAttribute("aria-label", "Close");
    x.append(icon("close"));
    head.append(x);
  }
  return head;
}

function icon(name) {
  const svg = $("clip").querySelector("svg").cloneNode(true); // the page's own icon markup
  svg.querySelector("use").setAttribute("href", `#i-${name}`);
  return svg;
}

function sheetButton(label, action, cls) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = cls;
  button.dataset.action = action;
  button.textContent = label;
  return button;
}

function sheetReading(name) {
  // "Reading NAME…" with Cancel, while the file goes up and its text is read.
  const status = document.createElement("p");
  status.className = "reading";
  status.setAttribute("role", "status");
  const spin = document.createElement("span");
  spin.className = "spin";
  spin.setAttribute("aria-hidden", "true");
  status.append(spin, `Reading ${name}…`);
  const actions = document.createElement("div");
  actions.className = "actions";
  const cancel = sheetButton("Cancel", "attach-cancel", "btn ghost");
  actions.append(cancel);
  $("attach-body").replaceChildren(sheetHead(name, false), status, actions);
  if (!$("attach-sheet").open) $("attach-sheet").showModal();
  cancel.focus();
  // A slow file: after a few seconds, how long it may take (the sentence is SENTENCES').
  const attempt = attaching.attempt;
  setTimeout(() => {
    if (attempt !== attaching.attempt || !["uploading", "reading"].includes(attaching.phase)) return;
    const slow = document.createElement("p");
    slow.className = "d2";
    slow.textContent = $("attach-sheet").dataset.slow;
    status.after(slow);
  }, 3000);
}

function sheetEnded(sentence, refused = true) {
  // Not attached: a refusal (an alert), or a read you stopped (a status), with Close. The
  // title is the read refusals' one, which the template draws.
  const line = document.createElement("p");
  line.setAttribute("role", refused ? "alert" : "status");
  if (refused) {
    const bold = document.createElement("strong");
    bold.textContent = "!";
    line.append(bold, " ");
  }
  line.append(sentence);
  const box = document.createElement("div");
  box.className = refused ? "problem" : "status";
  box.append(line);
  const actions = document.createElement("div");
  actions.className = "actions";
  const spacer = document.createElement("span");
  spacer.className = "sp";
  actions.append(spacer, sheetButton("Choose another file", "attach-pick", "btn ghost"), sheetButton("Close", "attach-close", "btn"));
  $("attach-body").replaceChildren(sheetHead("Not attached", true), box, actions);
  if (!$("attach-sheet").open) $("attach-sheet").showModal();
  actions.querySelector("[data-action=attach-close]").focus();
}

async function attachFile(file) {
  attaching.attempt += 1;
  const attempt = attaching.attempt;
  Object.assign(attaching, { upload: null, name: file.name, phase: "uploading", abort: new AbortController() });
  sheetReading(file.name);
  try {
    const query = new URLSearchParams({ tab: TAB, name: file.name });
    // The type is set here: a File body would send its own (application/pdf), refused 415.
    const response = await request(`/upload?${query}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
      signal: attaching.abort.signal,
    });
    if (attempt !== attaching.attempt || attaching.phase !== "uploading") return; // stopped
    if (!response.ok) {
      const text = await response.text();
      if (text === "Clarity is open in another tab.") notLive();
      else sheetEnded(text);
      return;
    }
    attaching.upload = (await response.json()).upload;
    attaching.phase = "reading";
    await loadSheet({}, true);
  } catch (error) {
    if (attempt !== attaching.attempt || attaching.phase !== "uploading") return; // Cancel aborted it
    const lost = unanswered(error);
    if (!lost.handled) sheetEnded(lost.error);
  }
}

async function cancelRead(draw = true) {
  // Cancel stops only this file's read. An upload still sending is
  // aborted: nothing reads it. Otherwise /cancel names the upload: its read stops if it
  // runs, and is refused if it hasn't started. The
  // sheet then says what the read's own answer says, once it has stopped.
  const { phase, upload, name } = attaching;
  if (phase !== "uploading" && phase !== "reading") return;
  if (phase === "uploading") {
    attaching.phase = "stopped";
    attaching.abort.abort();
    if (draw) sheetEnded($("attach-sheet").dataset.stopped.replace("{name}", () => name), false); // SENTENCES
    return;
  }
  attaching.phase = "cancelling";
  const cancel = $("attach-body").querySelector("[data-action=attach-cancel]");
  if (cancel) cancel.setAttribute("aria-disabled", "true"); // pressed once: the answer comes
  const answer = await command("cancel", upload).catch(unanswered);
  if (answer.handled || attaching.phase !== "cancelling") return;
  if (answer.error && draw) {
    attaching.phase = "stopped";
    sheetEnded(answer.error); // the cancel didn't reach Clarity: said, not swallowed
  }
}

function boxesHold(range) {
  // Whether the range boxes still say `range` (a read with no range: always).
  if (range.first === undefined) return true;
  const from = $("attach-from");
  const to = $("attach-to");
  return Boolean(from && to) && from.value === range.first && to.value === range.last;
}

async function loadSheet(range, first = false) {
  attaching.asked += 1;
  const asked = attaching.asked;
  const attempt = attaching.attempt;
  const current = () => asked === attaching.asked && attempt === attaching.attempt && attaching.phase !== "stopped";
  // A cancelled read's answer is its refusal (SENTENCES' "stopped"): drawn as it comes.
  let html;
  try {
    html = await view("attach", { upload: attaching.upload, ...range });
  } catch (error) {
    if (!current()) return;
    const lost = unanswered(error); // handled: the page already shows the no-key page
    if (!lost.handled) sheetEnded(lost.error);
    return;
  } finally {
    // A redraw while the read ran drew "attach" running. It has ended: draw what runs now,
    // before the sheet, so the picker opens when pressed (Firefox).
    if (changing(clarity.state.running)) await refresh();
  }
  // Only the newest answer, for the range the boxes still hold, is drawn: an older one, or
  // one for keys typed over since, would show a count for another range.
  if (!current() || !$("attach-sheet").open || !boxesHold(range)) return;
  if (attaching.phase === "cancelling") {
    // Cancel was pressed while this answer was on its way: the read stops here, as asked,
    // whatever the answer.
    attaching.phase = "stopped";
    sheetEnded($("attach-sheet").dataset.stopped.replace("{name}", () => attaching.name), false); // SENTENCES
    return;
  }
  attaching.phase = "sheet";
  // The preview stays as you left it; a new sheet opens as the server drew it.
  const opened = $("attach-preview") ? !$("attach-preview").hidden : null;
  const focus = document.activeElement;
  const typing = focus && ["attach-from", "attach-to"].includes(focus.id) ? focus : null;
  swap($("attach-body"), html);
  if (typing) {
    // The box being typed in stays, caret and all: it holds what was counted.
    const fresh = $(typing.id);
    typing.max = fresh.max;
    fresh.replaceWith(typing);
  }
  docsLinks($("attach-body"));
  rove($("attach-body"));
  const preview = $("attach-preview"); // a refusal's sheet has none
  if (preview) showPreview(opened === null ? !preview.hidden : opened);
  updateAdd();
  const back = focus && focus.id && $(focus.id);
  if (first || !back) $("attach-title").focus();
  else back.focus();
}

function checkedChoice() {
  return $("attach-body").querySelector("[role=radio][aria-checked=true]");
}

function updateAdd() {
  // Add sends only a choice that fits and was counted for what the sheet shows; otherwise
  // it waits, and the line beside it, or the choice's own note, says why.
  const add = $("attach-body").querySelector("[data-action=attach-add]");
  if (!add) return;
  const choice = checkedChoice();
  const ok = Boolean(choice) && choice.dataset.ok === "true";
  if (ok) add.removeAttribute("aria-disabled");
  else add.setAttribute("aria-disabled", "true");
  const labels = { new: "Start new chat", search: "Search it" };
  add.textContent = (choice && labels[choice.dataset.choice]) || "Add to message";
  const why = $("attach-why");
  why.dataset.choose = why.dataset.choose || why.textContent; // the server's sentence
  let text = "";
  if (!choice) text = why.dataset.choose;
  else if (choice.dataset.counted === "false") text = rangeTyped() ? "Counting…" : "Waits for a number in both boxes.";
  why.textContent = text;
  why.hidden = !text;
  add.setAttribute("aria-describedby", text ? "attach-why" : choice.dataset.note);
}

function showPreview(on) {
  const preview = $("attach-preview");
  if (!preview) return;
  preview.hidden = !on;
  const button = $("attach-body").querySelector("[data-action=attach-preview]");
  button.setAttribute("aria-expanded", String(on));
  button.textContent = on ? "Hide extracted text" : "Show extracted text";
}

function rangeTyped() {
  return /^[0-9]{1,9}$/.test($("attach-from").value) && /^[0-9]{1,9}$/.test($("attach-to").value);
}

function rangeChanged() {
  clearTimeout(attaching.timer);
  if (!rangeTyped()) return; // Add waits, saying why (updateAdd)
  const unit = $("attach-body").querySelector(".range").dataset.unit;
  loadSheet({ unit, first: $("attach-from").value, last: $("attach-to").value });
}

function counting() {
  // A range typed chooses the part, and its count is now another range's: Add waits.
  const part = $("attach-body").querySelector("[data-choice=part]");
  for (const radio of $("attach-body").querySelectorAll("[role=radio]")) {
    radio.setAttribute("aria-checked", String(radio === part));
  }
  part.dataset.ok = "false";
  part.dataset.counted = "false";
  updateAdd();
}

document.addEventListener("input", (event) => {
  if (!["attach-from", "attach-to"].includes(event.target.id)) return;
  counting();
  clearTimeout(attaching.timer);
  attaching.timer = setTimeout(rangeChanged, 400); // typing: one read once it settles
});

document.addEventListener("change", (event) => {
  if (["attach-from", "attach-to"].includes(event.target.id)) rangeChanged();
});

async function searchIt(choice) {
  // "Search it": the file into your documents, then /search with the chat's
  // list and it; the notice says so, and says when it replaced a document.
  // /documents add for the upload and the name in its box (one of that name is replaced).
  const args = ["add", choice.dataset.args, $("attach-search-name").value.trim()].join(" ").trim();
  const added = await command("documents", args).catch(unanswered);
  if (added.error || added.handled) return added;
  const name = added.result.added.name;
  const answer = await command("search", [...new Set([...searchedNames(), name])].join(" ")).catch(unanswered);
  if (answer.error || answer.handled) return answer;
  const box = $("attach-search-note");
  const lines = [box.dataset.searched.replace("{name}", () => name)];
  if (added.result.replaced) lines.unshift(box.dataset.replaced.replace("{name}", () => name)); // said after
  // The bge-m3 notice: the chat searches by meaning and bge-m3 isn't fetched.
  if ((answer.result.warnings || []).some((w) => w.state === "no_embedder")) lines.push(box.dataset.noEmbedder);
  clarity.searchNotice = lines;
  return answer;
}

async function addAttachment() {
  const choice = checkedChoice();
  if (!choice || choice.dataset.ok !== "true" || attaching.adding) return;
  // One press: a second can't send a second /new or attach.
  attaching.adding = true;
  $("attach-body").querySelector("[data-action=attach-add]").setAttribute("aria-disabled", "true");
  try {
    await adding(choice);
  } finally {
    attaching.adding = false;
  }
}

async function adding(choice) {
  let answer;
  let started = null; // Start new chat's /new: what it dropped is said once it's done
  if (choice.dataset.choice === "new") {
    answer = started = await command("new").catch(unanswered);
    if (!answer.error && !answer.handled) answer = await command("attach", choice.dataset.args).catch(unanswered);
  } else if (choice.dataset.choice === "search") {
    answer = await searchIt(choice);
  } else {
    answer = await command("attach", choice.dataset.args).catch(unanswered);
  }
  if (answer.handled) return;
  if (started && !started.error) notKept(started.result); // the old chat's chips: not kept
  if (answer.error) {
    const line = $("attach-body").querySelector(".sheet-error");
    line.textContent = `! ${answer.error}`;
    line.hidden = false;
    updateAdd();
    return;
  }
  $("attach-sheet").close();
  await refresh();
  if (clarity.searchNotice) {
    notice(null, clarity.searchNotice.join(" ")); // statuses, not warnings
    clarity.searchNotice = null;
  }
  $("message").focus();
}

// --- Chats and export

async function showDrawer(opener = null) {
  // The Chats drawer, from /view/chats. Redrawn with the page, it keeps a refusal under the
  // row it was for, and the row being opened.
  let html;
  try {
    html = await view("chats");
  } catch (error) {
    notice("!", error.message);
    return;
  }
  if (!opener && $("drawer").hidden) return; // a redraw for a drawer closed meanwhile
  const active = document.activeElement;
  const held = active && $("drawer").contains(active) ? active.dataset.resume || active.className : null;
  swap($("drawer"), html);
  if (held) {
    // A redraw keeps the focus on the same row or button.
    const again = [...$("drawer").querySelectorAll("button")].find(
      (b) => (b.dataset.resume || b.className) === held,
    );
    if (again) again.focus();
  }
  const refusal = clarity.drawerRefusal;
  for (const row of $("drawer").querySelectorAll("[data-resume]")) {
    row.classList.toggle("busy", row.dataset.resume === clarity.opening);
    if (refusal && row.dataset.resume === refusal.id) {
      const problem = row.nextElementSibling;
      problem.querySelector(".why").textContent = refusal.text;
      problem.hidden = false;
    }
  }
  $("drawer").hidden = false;
  $("scrim").hidden = false;
  $("chats-handle").setAttribute("aria-expanded", "true");
  if (opener) {
    clarity.drawerOpener = opener;
    const current = $("drawer").querySelector('.crow[aria-current="true"]');
    (current || $("drawer").querySelector(".crow") || $("drawer").querySelector(".iconbtn")).focus();
  }
}

function closeDrawer(returnFocus) {
  if ($("drawer").hidden) return;
  $("drawer").hidden = true;
  $("scrim").hidden = true;
  $("chats-handle").setAttribute("aria-expanded", "false");
  clarity.drawerRefusal = null;
  const opener = clarity.drawerOpener;
  if (returnFocus) (opener && opener.isConnected ? opener : $("message")).focus();
}

async function openChat(row) {
  // Picking a row sends /resume. A refusal before anything starts stays under the row and
  // the chat you were in stays as it was; once open, the drawer closes.
  if (row.getAttribute("aria-disabled") === "true" || clarity.opening) return;
  if (row.getAttribute("aria-current") === "true") {
    closeDrawer(true); // the chat that's open: nothing to reopen
    return;
  }
  clarity.opening = row.dataset.resume;
  clarity.drawerRefusal = null;
  for (const problem of $("drawer").querySelectorAll(".problem")) problem.hidden = true;
  row.classList.add("busy");
  notice(null, null);
  clarity.sending = true;
  const answer = await command("resume", row.dataset.resume)
    .catch(unanswered)
    .finally(() => {
      clarity.sending = false;
      clarity.opening = null;
    });
  if (answer.handled) return;
  // A refusal (a model that isn't fetched among them) stays under its row, drawer open.
  if (answer.error && ["ConfigError", "NotFetched"].includes(answer.type)) {
    clarity.drawerRefusal = { id: row.dataset.resume, text: answer.error };
    await refresh();
    const shown = $("drawer").querySelector(`[data-resume="${CSS.escape(row.dataset.resume)}"]`);
    if (shown) shown.focus();
    return;
  }
  closeDrawer(false);
  await refresh(); // first: a redraw that fails says so, and the sentence below stays
  if (answer.error && !answer.stopped) notice("! Didn’t open.", answer.error);
  else if (!answer.error) {
    $("threadarea").scrollTop = $("threadarea").scrollHeight; // its end, where you left it
    notKept(answer.result);
    $("message").focus();
  }
}

function showDiffer(on) {
  // "Show what changed" after a resume: closed at first, kept as left on redraws.
  clarity.differOpen = on;
  const button = $("thread").querySelector('[data-action="differ"]');
  if (!button) return;
  button.setAttribute("aria-expanded", String(on));
  $("differ").hidden = !on;
}

async function restartModel() {
  // "Start the model again": /resume for this chat. A refusal says so, with the server's
  // output after its first line in a box that scrolls.
  notice(null, null);
  clarity.sending = true;
  const answer = await command("resume", clarity.state.log_id)
    .catch(unanswered)
    .finally(() => (clarity.sending = false));
  if (answer.handled) return;
  await refresh(); // first: a redraw that fails says so, and the sentence below stays
  if (!answer.error) notKept(answer.result);
  // A model that isn't fetched any more: nothing failed, and the sentence says how to fetch it.
  if (answer.error && !answer.stopped && answer.type === "NotFetched") notice(null, answer.error);
  else if (answer.error && !answer.stopped) {
    const [first, ...rest] = answer.error.split("\n");
    const box = notice("! The model didn’t start again.", first);
    if (rest.length) {
      const output = document.createElement("pre");
      output.className = "outbox";
      output.tabIndex = 0;
      output.setAttribute("aria-label", "llama-server’s output");
      output.textContent = rest.join("\n");
      box.append(output);
    }
  }
}

function renaming(on, returnFocus = false) {
  // Rename… turns the title into a box, its text selected; Save sends /title and waits
  // while the box is empty; Cancel, Escape or leaving the box keeps the old title.
  clarity.renaming = on;
  $("rename").hidden = !on;
  $("title").hidden = on || !clarity.state.conversation_id;
  if (on) {
    $("rename-text").value = clarity.state.title || "";
    renameWaits();
    $("rename-text").focus();
    $("rename-text").select();
  } else if (returnFocus) {
    $("title").focus();
  }
}

function renameWaits() {
  if ($("rename-text").value.trim()) $("rename-save").removeAttribute("aria-disabled");
  else $("rename-save").setAttribute("aria-disabled", "true");
}

async function rename() {
  const text = $("rename-text").value.trim();
  if (!text) return;
  const answer = await command("title", text).catch(unanswered);
  if (answer.handled) return;
  renaming(false, true);
  await refresh(); // first: a redraw that fails says so, and the sentence below stays
  if (answer.error) notice("!", answer.error);
}

async function openChooser() {
  // The chooser reads the library when it opens, as the picker reads its profiles.
  let failed = null;
  const row = await view("picker", { library: "1" }).catch((error) => {
    failed = error;
    return null;
  });
  if (failed?.handled) return; // the page already says why
  if (row !== null) swap($("composer-row"), row);
  if (!$("search-button")) return;
  if (failed) $("search-menu").querySelector(".pk-reading").textContent = readLast("documents", failed);
  showMenu($("search-button"));
}

function readLast(what, error) {
  // A picker or chooser whose read failed opens on the list drawn last, and says so.
  return `The ${what} couldn't be read again, so this is the list read last: ${error.message}`;
}

function showFound(key, on) {
  const line = $("thread").querySelector(`[data-found="${CSS.escape(key)}"]`);
  if (on) clarity.foundOpen.add(key);
  else clarity.foundOpen.delete(key);
  if (!line) return;
  line.querySelector("[data-action=found]").setAttribute("aria-expanded", String(on));
  line.querySelector(".parts").hidden = !on;
}

async function fixCommand(name, args) {
  // A command from a button in the thread: a refusal is a notice; the thread is drawn again.
  // False when the page handled the answer (a lost key), so nothing more is drawn.
  const answer = await command(name, args).catch(unanswered);
  if (answer.handled) return false;
  if (answer.error) notice("!", answer.error);
  await refresh();
  return true;
}

async function chooserCommand(name, args) {
  // A command from the chooser: as a thread button's, then the chooser opens again.
  if (await fixCommand(name, args)) await openChooser();
}

function searchedNames() {
  return (clarity.state.searching || []).map((d) => d.name);
}

async function exportChat() {
  // Export writes the file at once; the sheet is the result, or the refusal with Try again.
  closeDrawer(false);
  try {
    await command("export"); // caught below
  } catch (error) {
    const lost = unanswered(error);
    if (!lost.handled) notice("!", lost.error); // the sheet would show the last export's
    return;
  }
  let html;
  try {
    html = await view("export");
  } catch (error) {
    notice("!", error.message);
    return;
  }
  swap($("export-body"), html);
  docsLinks($("export-body"));
  if (!$("export-sheet").open) $("export-sheet").showModal();
  $("export-title").focus();
}

document.addEventListener("input", (event) => {
  // On the way down, before the pairs view's own listener calls steerWaits: run first, it
  // would put the description's name over the one you typed, as steerNamed wasn't yet set.
  if (event.target.id === "steer-name") steerNamed = event.target.value !== "";
  if (["steer-text", "steer-name"].includes(event.target.id)) {
    $("steer-end").replaceChildren(); // the last click's end: its buttons are for its text
    steerEdited = true;
    steerWaits();
  }
}, true);

document.addEventListener("focusout", (event) => {
  // Name left empty follows the description again (focus has already gone, so it isn't typing).
  if (event.target.id === "steer-name" && !event.target.value) steerWaits();
});

document.addEventListener("input", (event) => {
  if (event.target.id === "rename-text") renameWaits();
  if (event.target.id === "more-n") $("more-make").textContent = `Make ${event.target.value}`; // "Make 3", as Again's
});

document.addEventListener("mousedown", (event) => {
  // Save and Cancel keep the focus in the rename box, so leaving it means leaving the form
  // (Safari doesn't focus a clicked button).
  if (event.target.closest("#rename button")) event.preventDefault();
});

document.addEventListener("focusout", (event) => {
  // Tab past the popover closes it, so it can't hide what has focus (WCAG 2.2 2.4.11). A click on nothing focusable has no relatedTarget, and leaves it open.
  const to = event.relatedTarget;
  if (openPop && to && openPop.contains(event.target) && !openPop.contains(to)) {
    if (to !== openPop.closest("[data-call]").querySelector(".bm")) hidePop(false);
  }
});

document.addEventListener("focusout", (event) => {
  // Leaving the rename box (not for its own buttons) keeps the old title.
  const form = $("rename");
  if (form.hidden || !form.contains(event.target)) return;
  setTimeout(() => {
    if (clarity.renaming && !form.contains(document.activeElement)) renaming(false);
  }, 0);
});

// --- Appearance and access

// Appearance lives in the browser's own storage, so Clarity writes no file for it.
const THEMES = {
  notebook: { cls: "", desc: "Notebook: serif text on warm paper. The default." },
  neutral: { cls: "t-neutral", desc: "Neutral: plain type on white or near-black." },
  sky: { cls: "t-sky", desc: "Sky: sea and sky around the page.", scenic: true },
  space: { cls: "t-space", desc: "Space: stars and galaxies around the page.", scenic: true },
  hc: { cls: "t-hc", desc: "High contrast: black and white, with heavier borders and focus rings." },
};
const REDUCE = window.matchMedia("(prefers-reduced-motion: reduce)");

function stored(name, fallback, allowed) {
  try {
    const value = localStorage.getItem(`clarity.${name}`);
    return allowed.includes(value) ? value : fallback;
  } catch {
    return fallback; // storage blocked: the defaults
  }
}

function store(name, value) {
  try {
    localStorage.setItem(`clarity.${name}`, value);
  } catch {
    // storage blocked: the choice lasts until the page closes
  }
}

const appearance = {
  theme: stored("theme", "notebook", Object.keys(THEMES)),
  look: stored("look", "system", ["light", "dark", "system"]),
  motion: stored("motion", "default", ["default", "on", "off"]),
};

function applyAppearance() {
  // A theme is a class of tokens on the page; Light or dark sets the scheme, and Match
  // system leaves it to the browser. Motion: the switch's choice, else the system's.
  const root = document.documentElement;
  const theme = THEMES[appearance.theme];
  root.className = ["clarity", theme.cls, theme.scenic ? "scenic" : "", appearance.motion === "default" ? "" : `motion-${appearance.motion}`].filter(Boolean).join(" ");
  if (appearance.look === "system") delete root.dataset.scheme;
  else root.dataset.scheme = appearance.look;
  const on = appearance.motion === "default" ? !REDUCE.matches : appearance.motion === "on";
  $("motion-row").hidden = !theme.scenic; // nothing moves in the other themes
  $("motion").setAttribute("aria-checked", String(on));
  $("motion-word").textContent = on ? "On" : "Off";
  $("motion-why").hidden = !(appearance.motion === "default" && REDUCE.matches);
  $("theme-desc").textContent = theme.desc;
  for (const input of $("appearance").querySelectorAll("input")) {
    input.checked = input.value === appearance[input.name];
  }
}

document.addEventListener("change", (event) => {
  const input = event.target.closest("#appearance input");
  if (!input) return;
  appearance[input.name] = input.value; // changes apply at once; there is no Save
  store(input.name, input.value);
  applyAppearance();
});

REDUCE.addEventListener("change", () => applyAppearance());
applyAppearance(); // before the page shows, so it never flashes the default

function toggleMotion() {
  appearance.motion = $("motion").getAttribute("aria-checked") === "true" ? "off" : "on";
  store("motion", appearance.motion);
  applyAppearance();
}

// Toolbars and the replies' rows are one Tab stop each; the arrow keys move inside, and Tab
// comes back to the control last used there.
const RADIOS = '.opts[role="radiogroup"]'; // the attach sheet's choices: arrows choose too
const ROVING = `.tb[role="toolbar"], .listpop .rows, ${RADIOS}`;

function rove(root) {
  for (const group of root.querySelectorAll(ROVING)) {
    const items = itemsIn(group);
    const kept = items.find((item) => item.dataset.action === group.dataset.last || item.dataset.switch === group.dataset.last);
    const checked = group.matches(RADIOS) && items.find((item) => item.getAttribute("aria-checked") === "true");
    items.forEach((item) => (item.tabIndex = -1));
    if (items.length) (checked || kept || items[0]).tabIndex = 0;
  }
}

function itemsIn(group) {
  return [...group.querySelectorAll("button:not([disabled])")];
}

document.addEventListener("focusin", (event) => {
  const group = event.target.closest && event.target.closest(ROVING);
  if (!group || event.target.tagName !== "BUTTON") return;
  for (const item of itemsIn(group)) item.tabIndex = item === event.target ? 0 : -1;
  group.dataset.last = event.target.dataset.action || event.target.dataset.switch || "";
});

for (const name of ["wheel", "touchmove", "keydown"]) {
  $("threadarea").addEventListener(name, () => (clarity.following = false), { passive: true });
}

$("message").addEventListener("keydown", (event) => {
  // Enter sends and Shift+Enter starts a new line, the browser chat convention; Enter
  // while an input method is composing belongs to it.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  send();
});

document.addEventListener("keydown", (event) => {
  const group = event.target.closest && event.target.closest(ROVING);
  if (!group) return;
  const radios = group.matches(RADIOS);
  const key = (radios && { ArrowLeft: "ArrowUp", ArrowRight: "ArrowDown" }[event.key]) || event.key;
  const keys = group.matches(".tb") ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
  if (![...keys, "Home", "End"].includes(key)) return;
  const items = itemsIn(group);
  const at = items.indexOf(event.target);
  if (at < 0) return;
  event.preventDefault();
  const to = { [keys[0]]: Math.max(at - 1, 0), [keys[1]]: Math.min(at + 1, items.length - 1), Home: 0, End: items.length - 1 }[key];
  items[to].focus();
  if (radios) act(items[to]); // the radio pattern: the arrows choose as they move
});

const THREAD = {
  // Details: one call's record, from the toolbar, the facts line or a failed line.
  details: (element, call) => showPanel("details", { call }, element),
  // Your message's attachment line: Details for its reply, at Attachments; "Show in
  // Details" under "From documents", at Documents.
  attached: async (element) => {
    await showPanel("details", { call: element.dataset.reply }, element);
    const key = element.dataset.section || "attachments";
    const section = $("panel").querySelector(`details[data-key=${key}]`);
    if (!section) return;
    section.open = true;
    section.querySelector("summary").focus();
    section.scrollIntoView({ block: "nearest" });
  },
  settings: (element) => showPanel("settings", {}, element),
  replies: (element) => openReplies(element),
  appearance() {
    applyAppearance();
    $("appearance").showModal();
    $("appearance").querySelector('input[name="theme"]:checked').focus();
  },
  chats(element) {
    if (!$("drawer").hidden && element.id === "chats-handle") closeDrawer(true);
    else showDrawer(element);
  },
  "panel-close": () => closePanel(),
  branches: (element) => showPanel("branches", {}, element),
  "marked-only": () => markedOnly(!clarity.markedOnly),
  replay: (element, call) => replay(call, element),
  "replay-stop": () =>
    command("cancel")
      .catch(unanswered)
      .then((answer) => answer.dropped && notice("!", answer.error)),
  "reset-all": async (element) => {
    clarity.noEmbedder = false;
    const chat = clarity.state && clarity.state.conversation_id;
    const refused = []; // shown together after: a notice replaces the one before it
    for (const name of element.dataset.names.split(" ")) {
      const answer = await command("set", name).catch(unanswered);
      if (answer.handled || (await chatLost(answer, chat, refused))) return; // a restart lost the chat
      if (answer.error) refused.push(answer.error.replace(/^\/set: /, ""));
      if (answer.dropped) break; // the rest would go unanswered too
      if ((answer.result?.warnings || []).some((w) => w.state === "no_embedder")) clarity.noEmbedder = true;
    }
    if (refused.length) notice("!", refused.join(" "));
    if ($("keep-confirm")) $("keep-confirm").hidden = true; // its Save would write the profile's own strength
    await refresh();
    if (!$("compare").hidden) await redrawCompare(compareFor);
  },
  "replies-close": () => closeReplies(true),
  again() {
    closeReplies(false);
    write("regen", "same", null, "replies");
  },
  compare: (element, call) => openCompare(call),
  "try-strengths": () => tryStrengths(),
  "use-strength": (element) => useStrength(element),
  "add-seed": (element) => addSeed(element.dataset.values),
  "stop-seed": () => pressStop(),
  "save-strength": () => saveStrength(),
  "keep-save": () => keepSave(),
  "keep-cancel": () => keepCancel(),
  "compare-back": () => closeCompare(),
  steer: () => openPairs($("clarity-button")),
  "pairs-back": () => closePairs(),
  "pairs-open": async (element) => {
    if (await drawPairs(element.dataset.name)) $("pairs").querySelector("[aria-pressed=true]").focus();
  },
  "pairs-discard": async () => {
    if (await drawPairs($("pairs-name").defaultValue || null)) $("pairs-text").focus();
  },
  "pairs-save": () => savePairs(),
  // Not data-profile, which act() starts. The chosen chip pressed again chooses none.
  "pairs-profile": (element) =>
    drawReads(element.getAttribute("aria-pressed") === "true" ? null : element.dataset.reads, element.dataset.reads),
  "pairs-make": (element) => makeVector(element),
  "pairs-stop": () => stopMake(),
  "steer-go": () => runSteer(`${$("steer-name").value} ${steerPick("steer-drafter")} ${steerPick("steer-target")}\n${$("steer-text").value.trim()}`, steerPick("steer-drafter")),
  "steer-drafter": (element) => steerChoose(element),
  "steer-target": (element) => steerChoose(element),
  "steer-again": (element) => runSteer(element.dataset.args, null, true),
  "steer-remake": (element) => runSteer(element.dataset.args),
  "steer-read": (element) => readPairs(element),
  "steer-stop": () => stopSteer(),
  copy(element) {
    const status = element.closest(".tb").querySelector(".copied");
    // The answer as the model wrote it: .msg shows its controls as ⟨U+202E⟩. JSON, as the
    // HTML parser makes an attribute's CR a line feed and its NUL U+FFFD.
    const text = JSON.parse(element.dataset.text);
    navigator.clipboard.writeText(text).then(
      () => (status.textContent = "Copied"),
      () => (status.textContent = "Couldn’t copy"),
    );
    setTimeout(() => (status.textContent = ""), 1600);
  },
  regen: () => write("regen", "", null, "regen"),
  restart: () => restartModel(),
  "appearance-close": () => $("appearance").close(),
  motion: () => toggleMotion(),
  "chats-close": () => closeDrawer(true),
  differ: () => showDiffer(!clarity.differOpen),
  rename: () => renaming(true),
  "rename-cancel": () => renaming(false, true),
  export: () => exportChat(),
  "export-close": () => $("export-sheet").close(),
  "search-menu": (element) => {
    if (openMenu && openMenu.button === element) hideMenu(true);
    else openChooser();
  },
  "search-toggle": (element) => {
    // The chooser: a row ticked or unticked sends /search with the new list.
    const name = element.dataset.name;
    const names = searchedNames();
    const next = element.getAttribute("aria-checked") === "true" ? names.filter((n) => n !== name) : [...names, name];
    chooserCommand("search", next.length ? next.join(" ") : "none");
  },
  found: (element) => {
    const key = element.closest("[data-found]").dataset.found;
    showFound(key, element.getAttribute("aria-expanded") !== "true");
  },
  // A refused Send's buttons: each fixes its own line; the box goes with the last.
  "refused-stop": (element) => {
    const rest = searchedNames().filter((n) => n !== element.dataset.name);
    fixCommand("search", rest.length ? rest.join(" ") : "none");
  },
  "new-with-documents": async (element) => {
    // A full context: a new chat on this profile, then /search with this chat's documents.
    const answer = await start("new", "", true);
    if (answer && !answer.error && !answer.handled) await fixCommand("search", element.dataset.names);
  },
  "attach-pick": () => pickFile(),
  "attach-choose": (element) => {
    // A choice made while a range is counted stays: that count's answer is dropped.
    clearTimeout(attaching.timer);
    attaching.asked += 1;
    for (const radio of $("attach-body").querySelectorAll("[role=radio]")) {
      radio.setAttribute("aria-checked", String(radio === element));
    }
    updateAdd();
    if (element.dataset.counted === "false") rangeChanged(); // the part: count its boxes
  },
  "attach-preview": () => showPreview($("attach-preview").hidden),
  "attach-add": () => addAttachment(),
  "attach-cancel": () => cancelRead(),
  "reading-cancel": async (element) => {
    element.setAttribute("aria-disabled", "true");
    const answer = await command("cancel", element.dataset.upload).catch(unanswered);
    if (answer.error) notice("!", answer.error);
    await refresh();
  }, // only this read stops, and the sheet says so
  "attach-close": () => $("attach-sheet").close(),
  detach: async (element) => {
    // By the number it was drawn with: every × waits until this one's redraw lands, so a
    // second press is on chips drawn afresh.
    for (const x of $("chips").querySelectorAll("[data-action=detach]")) x.setAttribute("aria-disabled", "true");
    const answer = await command("detach", element.dataset.n).catch(unanswered);
    if (answer.handled) return;
    if (answer.error) notice("!", answer.error);
    await refresh();
    $("message").focus();
  },
  download: async () => {
    // A refusal shows in the sheet.
    const why = await download();
    const refused = $("export-body").querySelector(".refused");
    refused.textContent = why || "";
    refused.hidden = !why;
  },
  edit: (element) => editing(element.closest("li"), true),
  "edit-cancel": (element) => editing(element.closest("li"), false),
  "reply-edit": (element) => continuing(element.closest("li"), true),
  "reply-edit-cancel": (element) => continuing(element.closest("li"), false),
  "prefill-clear": async (element) => {
    // Back to the profile's prefill, or to none when the profile has one: the line goes.
    const prefill = clarity.state.prefill;
    element.setAttribute("aria-disabled", "true");
    await setting(prefill.origin === "chat" && prefill.profile.value === "" ? "prefill" : 'prefill ""');
    $("message").focus();
  },
  "edit-drop": (element) => {
    // The ×: the chip leaves this edit only; Send names it with --drop.
    const keeps = element.closest(".keeps");
    element.closest(".chip").hidden = true;
    const left = keeps.querySelectorAll(".chip:not([hidden])").length;
    keeps.querySelector(".lead").textContent = left ? keeps.dataset.lead : keeps.dataset.none;
    keeps.querySelector(".att:not(.lead)").hidden = !left;
    (keeps.querySelector(".chip:not([hidden]) .x") || keeps.closest("form").querySelector("textarea")).focus();
  },
  marks: (element) => (openPop && openPop.id === element.getAttribute("aria-controls") ? hidePop(true) : showPop(element)),
  "pop-close": () => hidePop(true),
  mark: (element, call) => annotate("mark", call),
  label: (element, call) => {
    // A set's toggle marks, or unmarks every mark with its label.
    const kind = element.getAttribute("aria-pressed") === "true" ? "unmark" : "mark";
    annotate(kind, call, element.dataset.label, `.ltog[data-label="${CSS.escape(element.dataset.label)}"]`);
  },
  "note-edit": (element) => popBox(element.closest(".pop"), "note"),
  "note-cancel": (element) => popBox(element.closest(".pop"), null),
  "other-open": (element) => popBox(element.closest(".pop"), "other"),
  "other-cancel": (element) => popBox(element.closest(".pop"), null),
};

document.addEventListener("submit", (event) => {
  const form = event.target;
  event.preventDefault();
  if (form.id === "composer") {
    send();
  } else if (form.id === "rename") {
    rename();
  } else if (form.matches("[data-edit]")) {
    const text = form.querySelector("textarea").value;
    const dropped = [...form.querySelectorAll(".keeps .chip[hidden] .x")].flatMap((x) => ["--drop", x.dataset.n]);
    // Empty, the server refuses it, but in continuation mode, where it leaves your part out.
    const sends = Boolean(text) || clarity.state.mode === "continuation";
    if (sends) write("edit", [...dropped, "--", text].join(" "), text);
    if (sends) waiting(form, true); // until the thread is drawn again
  } else if (form.matches("[data-continue]")) {
    const text = form.querySelector("textarea").value;
    if (text) write("continue", text, text, "reply-edit"); // sent exactly: its spaces count
    if (text) waiting(form, true);
  } else if (form.matches("[data-more]")) {
    const n = form.querySelector("input").value;
    closeReplies(false);
    write("regen", n, null, "replies");
  } else if (form.matches("[data-note]")) {
    const text = form.querySelector("textarea").value.trim();
    if (text) annotate("note", form.closest("[data-call]").dataset.call, text);
  } else if (form.matches("[data-other]")) {
    const label = form.querySelector("input").value.trim(); // an empty box sends nothing
    if (label) annotate("mark", form.closest("[data-call]").dataset.call, label, "[data-action=other-open]");
  }
});

clarity.listeners.push((event) => {
  if (event.event === "record" && event.record.type === "call" && event.record.error) {
    clarity.failedCall = event.record.call_id;
  }
  if (event.event === "sweep_value") sweepMoved(event);
  // A document's vectors built for a meaning search: said once, as the terminal says it.
  if (event.event === "building" && event.done === 0) notice(null, preparing(event.name, event.total));
  // A sweep's replies aren't written in the thread: it stays on the reply it started from.
  const sweeping = clarity.sweepPlace !== null || clarity.state?.running?.command === "sweep";
  if (event.event === "reply_start" && !sweeping) showWriting({ command: "regen", k: event.k, n: event.n });
  // A model starting or ready, a reply starting, your message written, a sweep at its next
  // value: redraw from reads.
  const yours = event.event === "record" && event.record.type === "turn" && event.record.role === "user";
  if (event.event === "status" || event.event === "reply_start" || event.event === "sweep_value" || yours) refresh();
});

clarity.command = command;
clarity.view = view;
clarity.swap = swap;
clarity.refresh = refresh;

document.addEventListener("DOMContentLoaded", () => {
  clarity.key = readKey();
  if (!clarity.key) {
    noKey();
    return;
  }
  $("use-here").addEventListener("click", () => useHere());
  $("about-close").addEventListener("click", () => $("about").close());
  $("about").addEventListener("close", () => $("clarity-button").focus());
  $("appearance").addEventListener("close", () => $("clarity-button").focus());
  $("stop").addEventListener("click", () => pressStop());
  // A reply's Reasoning, opened or closed, stays so through redraws (toggle doesn't bubble).
  $("thread").addEventListener("toggle", (event) => {
    if (!event.target.matches("details.reasoning")) return;
    const turn = event.target.closest("li").dataset.turn;
    if (event.target.open) clarity.reasoningOpen.add(turn);
    else clarity.reasoningOpen.delete(turn);
  }, true);
  document.addEventListener("change", (event) => {
    // #attach-file is replaced on each press (pickFile), so its change is heard here.
    if (event.target.id !== "attach-file") return;
    const file = event.target.files[0];
    event.target.value = ""; // the same file can be chosen again
    if (file) attachFile(file);
  });
  $("attach-sheet").addEventListener("cancel", (event) => {
    // Escape while reading stops the read, and the sheet says so; then it closes.
    if (attaching.phase !== "uploading" && attaching.phase !== "reading") return;
    event.preventDefault();
    cancelRead();
  });
  $("attach-sheet").addEventListener("close", () => {
    cancelRead(false); // closed while reading, however: the read stops too
    Object.assign(attaching, { phase: null, upload: null });
    $("clip").focus();
  });
  load().catch(loadFailed);
});
