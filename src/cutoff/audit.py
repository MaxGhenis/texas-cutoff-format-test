"""The audit each context must pass before its answer counts.

A closed context is a Subfleet isolated run in an empty folder. The audit reads what Subfleet kept
for the attempt (the launch record, the provider's event stream, the finalization record and the
prompt as sent) and checks, by family:

- **Opus** (Claude Code): the launch pins `claude-opus-5-5`, offers only the three file-reading tools
  in plan mode, and loads no settings file, memory or MCP server. It holds no argument beyond the ones
  `CLAUDE_BARE` and `CLAUDE_VALUED` name, each valued flag once, so nothing adds to the system prompt;
  its inline setting holds environment variables and nothing else, and the only one it may set is
  Subfleet's watchdog (`CLAUDE_ENV`), to any text. The stream's one init event agrees, and no assistant,
  user, result or partial (`stream_event`) event comes before it (other system and bookkeeping events may);
  every assistant message names that model, and every assistant event carries one message id, as text; the
  stream holds no user event; the stream's one result is its last event, its usage lists that model only,
  and it gives the integer 1 as its number of turns (`num_turns`); Subfleet attests it. The audit lists no
  event types for Claude Code, whose types change from version to version. It reads tool use from each
  envelope Claude Code writes it in (`_tool_uses`): a block whose type names a tool use or a tool result,
  in an assistant or user message or a partial event, or standing alone where a message's content list
  belongs; a partial delta of a tool's input; a `tool_progress` or `tool_use_summary` event; a
  `control_request` or `control_cancel_request`; a hook that runs around a tool or asks to allow one
  (`_TOOL_HOOKS`); an event that names a tool-use id at its top level, or that a tool spawned (one whose
  `parent_tool_use_id` is not null); a permission denial on the result; a message or result that stops for a
  tool use; and a usage report that counts server tool uses. It counts each tool-use id once, and a block
  with no id once, however many input deltas follow it. Events of any other type show no tool.
- **Sol** (Codex): the launch pins `gpt-6.1-sol` at ultra effort in an ephemeral, read-only session that
  writes its events as JSON (`--json`), with user config, rules, project instructions, memories, web
  search and multi-agent mode off. It holds no argument beyond the ones `CODEX_BARE` and `CODEX_VALUED`
  name, and sets only features switched off and the five values in `CODEX_SETTINGS`. Codex applies each
  `-c` key as a dotted path into one configuration tree, in order, so no key may appear twice or lie on
  another's path (`features.memories.x` under `features.memories`), whatever space or quotes stand
  around a name. Codex's answer file (`--output-last-message`), when the launch names one, is an
  absolute path outside the sandbox: no folder on its path is the sandbox, compared by the folder's
  identity, so a case alias, a Unicode-normalization alias or a symlink does not hide the sandbox; when the
  sandbox is not on disk, the path's text, with case and normalization folded, must not lie under it. Every
  event in the stream has a type Codex documents (`CODEX_EVENTS`), and every item event holds an item
  that is a JSON object. The stream opens with its one thread, started before its one turn, and the turn started
  and completed, none failed, and its completion is the stream's last event; the answer is the last agent
  message completed between the turn's start and its completion, and that message must hold text. Of the
  errors Codex writes on the way, two notices of a dropped connection fail nothing: that it is
  reconnecting, an event (`CODEX_RETRY`), and that the connection came back over HTTPS, an item
  (`CODEX_NOTICE`), each wherever it stands before the turn completes. After its
  fixed words, each notice holds no control character (C0, DEL or C1), line or paragraph separator, or
  byte-order mark. Every other error event or item fails the context. A read-only Codex session keeps a
  shell, so the stream check is what fails a context that runs a command. An isolated ephemeral Codex
  session leaves no served-model record that Subfleet can attest, so the pin in the launch record is the
  evidence; the audit records the model the answer names.
- **Both:** the context called no tool; the prompt it received matches its registered prompt, byte
  for byte; and its working folder is the sandbox. The audit reads a launch's arguments once, left to
  right (`_Launch`): a flag that takes a value takes the next argument, so a required setting or switch
  given as another flag's value counts as missing. Any spelling the audit does not list, such as
  `--config`, `-c=key=value` or `-ckey=value`, counts as an argument it does not know and fails the
  context. A launch or finalization record, attestation or outcome that is not a JSON object fails the
  context with a fixed problem. So does any line of the stream that is not blank and does not read as
  exactly one JSON object (`_read`): text beside an event, two events on one line, JSON of another kind,
  an object that names a key twice at any depth, NaN, Infinity or -Infinity at any depth (or a number too
  large for a float, which Python reads as Infinity), or JSON the parser cannot read (nested too deep, or
  a number too long). An inline setting that holds such a constant fails as one that does not read. No
  record that parses as JSON makes the audit raise: a field of the wrong type reads as empty or fails the
  check that reads it.

Each problem the audit reports goes to the public tables, so a problem gives a count or a fixed text
where a list would name a lane's tools, servers, folders or models, and the public model field names
the pinned model or nothing. The private records keep the detail.

Separately, `prior_flag` marks an answer whose `forecaster.prior_context` says more than "none",
for the blinded reading the README describes, `prior_key` files its text under its rubric (a study
context's or a dry run's), and `has_canary` reports whether a text carries the
sandbox's code word. `collect` and `dryrun` give it the whole stream Subfleet keeps, so the word fails
a context wherever that stream carries it: its answer or an earlier message. It reads the text with
compatibility forms decomposed, every character a reader cannot see and every mark dropped, and case
folded (`_plain`), so a soft hyphen, a zero-width space, a Hangul filler, a fullwidth letter or an accent
does not hide the word. A letter of another script that looks like a Latin one stays itself. In a raw
stream, a JSON escape such as `\\u0071` for `q` still hides a letter, so a caller must scan the decoded
strings too. Neither provider's stream keeps the model's reasoning text
as launched, so the check cannot see a word named only there. Every other check in the audit reads
decoded JSON, so an escape changes nothing it compares.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata

CLAUDE_MODEL = "claude-opus-5-5"
CODEX_MODEL = "gpt-6.1-sol"
CODEX_EFFORT = "ultra"
CLAUDE_TOOLS = {"Read", "Glob", "Grep"}
# What a Codex stream may hold besides its turn events: the model's messages and reasoning, and its own
# to-do notes. Anything else (a command, a file change, a web search, an MCP call, an error) fails.
CODEX_ITEMS = {"agent_message", "reasoning", "todo_list"}
# The event types Codex documents for `codex exec --json`. Any other type, or none, fails the context.
CODEX_EVENTS = frozenset({"thread.started", "turn.started", "turn.completed", "turn.failed", "item.started",
                          "item.updated", "item.completed", "error"})  # fmt: skip
CODEX_ITEM_EVENTS = ("item.started", "item.updated", "item.completed")
# What may follow a notice's fixed words: any character but a control character (C0, DEL, C1), U+2028,
# U+2029 or U+FEFF, so the notice stays one line of visible text.
_TAIL = r"[^\x00-\x1f\x7f-\x9f\u2028\u2029\ufeff]"
# The one error item that fails nothing: Codex's notice that a dropped connection came back over HTTPS.
# The session, its prompt and its settings stay as they were, and the turn check still needs the turn to
# complete. Codex writes the cause after the fixed words. Any other error item fails the context, such
# as Codex's notice that it ignored a setting.
CODEX_NOTICE = re.compile(rf"Falling back from WebSockets to HTTPS transport\.{_TAIL}{{0,200}}")
# The one top-level `error` event that fails nothing: Codex's notice that it is trying a dropped connection
# again. Codex writes the count of tries or the cause after the fixed word, on one line. The turn check still
# needs the turn to complete. Any other top-level error fails the context.
CODEX_RETRY = re.compile(rf"Reconnecting\.\.\.{_TAIL}{{0,500}}")
# The one environment variable a Claude launch's inline setting may set: Subfleet's retry watchdog.
CLAUDE_ENV = frozenset({"CLAUDE_CODE_RETRY_WATCHDOG"})
CODEX_FLAGS = (
    "--json",  # the stream this audit reads
    "--ephemeral",
    "--ignore-user-config",
    "--ignore-rules",
    "project_doc_max_bytes=0",
    "features.multi_agent=false",
    "features.multi_agent_v2=false",
    "features.memories=false",
    'web_search="disabled"',
)
# Only a bare "none" (or "nothing", "n/a"), with nothing but punctuation and space around it, skips the
# reading: "None, though I recall the result" goes to the reader.
_NONE = re.compile(r"^\W*(?:none|nothing|n/?a)\W*$", re.I)


class _Repeated(ValueError):
    """An object in a stream line names a key twice."""


class _NotJSON(ValueError):
    """A constant JSON lacks (NaN, Infinity or -Infinity), or a number too large for a float, which reads as Infinity."""


def _once(items: list[tuple[str, object]]) -> dict:
    """An object from its members, refusing a key named twice: a parser keeps only the last of two members
    with one name, so a second `item` or `message` could hide a tool call in the first."""
    obj = dict(items)
    if len(obj) != len(items):
        raise _Repeated
    return obj


def _constant(name: str):
    """Python's parser reads NaN, Infinity and -Infinity, which JSON lacks: refuse them, at any depth."""
    raise _NotJSON(name)


def _finite(text: str) -> float:
    """A JSON number as a float, refusing one too large for a float, which would read as Infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise _NotJSON(text)
    return value


_DECODER = json.JSONDecoder(object_pairs_hook=_once, parse_constant=_constant, parse_float=_finite)


def _read(stream: str) -> tuple[list[dict], int]:
    """The JSON objects in an event stream, one per line, and how many lines are neither blank nor exactly
    one JSON object. A line is the text between two line feeds: a JSON string may hold U+2028 or U+0085
    raw, which `str.splitlines` would split on. Only the spaces and tabs around a line and one carriage
    return at its end are dropped, so text beside an event, two events on one line, JSON of another kind,
    an object that names a key twice at any depth, NaN, Infinity or -Infinity at any depth (or a number
    too large for a float), and JSON the parser cannot read (nested too deep, or a number too long) each
    count as such a line."""
    out, odd = [], 0
    for raw in stream.split("\n"):
        line = (raw[:-1] if raw.endswith("\r") else raw).strip(" \t")
        if not line:
            continue
        try:
            e, end = _DECODER.raw_decode(line)
        except (ValueError, RecursionError):
            e, end = None, 0
        if end == len(line) and isinstance(e, dict):
            out.append(e)
        else:
            odd += 1
    return out, odd


def events(stream: str) -> list[dict]:
    """The JSON objects in an event stream, one per line."""
    return _read(stream)[0]


def _normal(argv: list) -> list[str]:
    """The launch's arguments with each `--flag=value` split in two, so both spellings read alike."""
    out: list[str] = []
    for a in argv:
        a = str(a)
        if a.startswith("--") and "=" in a:
            out += a.split("=", 1)
        else:
            out.append(a)
    return out


class _Launch:
    """A launch's arguments after the first `skip`, read once, left to right: a valued flag takes the next
    argument as its value, whatever that says, so a required setting or switch counts only where it stands
    as an argument of its own. The audit names every argument a correct launch holds, in one spelling
    each, so a new flag, an alias, another spelling or a second copy of a flag fails the context instead
    of passing unseen."""

    def __init__(self, argv: list, bare: set, valued: set, skip: int):
        self.flags: set[str] = set()  # the bare flags given
        self.values: dict[str, list[str]] = {}  # each valued flag's values, in order
        self.unknown = 0  # arguments the audit does not know, and a valued flag with no value
        i = skip
        while i < len(argv):
            if argv[i] in valued and i + 1 < len(argv):
                self.values.setdefault(argv[i], []).append(argv[i + 1])
                i += 2
                continue
            if argv[i] in bare:
                self.flags.add(argv[i])
            else:
                self.unknown += 1
            i += 1
        self.config = [str(v).split("=", 1) for v in self.values.get("-c", [])]  # each `-c` as [key, value]

    def value(self, flag: str):
        """The value the launch gives `flag`, the first when it gives several (each then raises its own problem)."""
        return self.values[flag][0] if self.values.get(flag) else None

    def repeated(self) -> list[str]:
        """Each valued flag but `-c` given more than once."""
        return sorted(f for f, v in self.values.items() if len(v) > 1 and f != "-c")

    def given(self) -> set[str]:
        """The bare flags and each `-c key=value`, as the provider reads them."""
        return self.flags | {f"{kv[0]}={kv[1]}" for kv in self.config if len(kv) == 2}


# Every argument a correct Claude Code launch holds (Subfleet's isolated mode, read on 2026-11-14).
CLAUDE_BARE = {"-p", "--verbose", "--safe-mode", "--no-chrome", "--strict-mcp-config", "--disable-slash-commands"}
CLAUDE_VALUED = {"--model", "--session-id", "--output-format", "--permission-mode", "--tools", "--allowedTools",
                 "--setting-sources", "--mcp-config", "--add-dir", "--settings"}  # fmt: skip
# Every argument a correct Codex launch holds, and the settings it may give with `-c`: any feature
# switched off, and these five values.
CODEX_BARE = {"--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules"}
CODEX_VALUED = {"-c", "-m", "--sandbox", "--output-last-message"}
CODEX_SETTINGS = {
    "project_doc_max_bytes": "0",
    "shell_environment_policy.experimental_use_profile": "false",
    "history.persistence": '"none"',
    "web_search": '"disabled"',
    "model_reasoning_effort": CODEX_EFFORT,
}


# The two launch values that name the job itself: a Claude session id and Codex's answer file.
JOB_VALUES = {"--session-id", "--output-last-message"}


def launch_shape(launch: dict) -> str | None:
    """A hash of how Subfleet launched an attempt: the provider's arguments, with the two values that
    name the job (`JOB_VALUES`) blanked, its working folder and the environment variables it removed.
    Two launches share a shape when Subfleet launched them alike; None when no launch is on record."""
    argv = launch.get("argv") if isinstance(launch, dict) else None
    if not isinstance(argv, list) or not argv:
        return None
    argv = _normal(argv)
    blanked = ["*" if i and argv[i - 1] in JOB_VALUES else a for i, a in enumerate(argv)]
    env = launch.get("env_remove")
    shape = {"argv": blanked, "cwd": launch.get("cwd"),
             "env_remove": sorted(map(str, env)) if isinstance(env, list) else env}  # fmt: skip
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()


def launch_model(provider: str, launch: dict) -> tuple[list[str], list[str]]:
    """Every model id and every effort a launch gives, in order, read as the audit reads a launch (`_Launch`):
    Claude Code's `--model` and `--effort`, Codex's `-m` and its `model_reasoning_effort` setting. `cutoff dryrun`
    binds a dry run to the model and effort its policy reading names (`dryrun.launch_names`)."""
    argv = _argv(launch) if isinstance(launch, dict) else []
    if provider == "claude":
        args = _Launch(argv, CLAUDE_BARE, CLAUDE_VALUED | {"--effort"}, 1)
        return args.values.get("--model", []), args.values.get("--effort", [])
    args = _Launch(argv, CODEX_BARE, CODEX_VALUED, 2)
    efforts = [kv[1] for kv in args.config if len(kv) == 2 and _path(kv[0]) == ("model_reasoning_effort",)]
    return args.values.get("-m", []), efforts


def _object(value, problem: str, problems: list[str]) -> dict:
    """`value` when it is a JSON object; otherwise an empty one, adding `problem` when the value is there."""
    if isinstance(value, dict):
        return value
    if value is not None:
        problems.append(problem)
    return {}


def _argv(launch: dict) -> list[str]:
    """The launch's arguments, `--flag=value` split; none when the record holds no list, or holds an argument
    nested too deep to write out."""
    argv = launch.get("argv")
    try:
        return _normal(argv) if isinstance(argv, list) else []
    except RecursionError:
        return []


def _path(key: str) -> tuple[str, ...]:
    """A `-c` key as the path Codex applies it along: split at each dot into names, each without the space or
    quotes around it, so two spellings of one path compare equal."""
    return tuple(name.strip().strip("\"'") for name in key.split("."))


def _on_path(a: tuple, b: tuple) -> bool:
    """Whether one of two different paths holds the other, so setting either changes the other."""
    n = min(len(a), len(b))
    return a != b and a[:n] == b[:n]


def _beyond(listed, allowed: set) -> int:
    """How many of the names `listed` fall outside `allowed`; a value that holds no set of names counts as one."""
    try:
        return len(set(listed or []) - allowed)
    except TypeError:
        return 1


def _kind(item: dict) -> str:
    """A Codex item's type. One that is no text counts as a kind of its own, which no message or note has."""
    kind = item.get("type")
    return kind if isinstance(kind, str) else ""


def _retry(message) -> bool:
    """Whether a top-level error event's message is Codex's reconnecting notice (`CODEX_RETRY`)."""
    return isinstance(message, str) and CODEX_RETRY.fullmatch(message) is not None


def _allowed(item: dict) -> bool:
    """Whether a Codex item may stand in a clean stream: a message, reasoning or a to-do note, or the one
    transport notice (`CODEX_NOTICE`)."""
    if _kind(item) in CODEX_ITEMS:
        return True
    message = item.get("message")
    return _kind(item) == "error" and isinstance(message, str) and CODEX_NOTICE.fullmatch(message) is not None


def _documented(event: dict) -> bool:
    """Whether a Codex event has a type Codex documents (`CODEX_EVENTS`) and, for an item event, holds an item
    that is a JSON object."""
    kind = event.get("type")
    if not (isinstance(kind, str) and kind in CODEX_EVENTS):
        return False
    return kind not in CODEX_ITEM_EVENTS or isinstance(event.get("item"), dict)


# macOS reaches the data volume's folders both at their own paths and under this one (firmlinks).
_DATA_VOLUME = "/system/volumes/data"


def _folded(path: str) -> str:
    """A path's text with Unicode normalization (NFC) and case folded, as a file system that aliases them reads it,
    and the data volume's prefix dropped, as macOS's firmlinks alias it."""
    folded = unicodedata.normalize("NFC", path).casefold()
    if folded == _DATA_VOLUME or folded.startswith(_DATA_VOLUME + "/"):
        folded = folded[len(_DATA_VOLUME):] or "/"
    return folded


def _outside(path, folder) -> bool:
    """Whether `path` is absolute and lies outside `folder` (the folder itself counts as inside). Once both
    resolve, the path lies inside when its text lies under the folder's, or when the path or any folder above
    it that exists is the folder by identity (device and inode), so a case alias, a Unicode-normalization
    alias or a symlinked folder above the folder counts as the folder. The path need not exist. When the folder
    is not on disk, the path lies inside when its text lies under the folder's once both are folded (`_folded`).
    A path no file system can hold, such as one with a null character, does not lie outside."""
    if not (isinstance(path, str) and os.path.isabs(path)):
        return False
    try:
        inner, outer = os.path.realpath(path), os.path.realpath(str(folder))
        if os.path.commonpath([inner, outer]) == outer:
            return False
        try:
            target = os.stat(outer)
        except OSError:
            # No folder on disk to compare by identity: the text decides, with case and Unicode normalization
            # folded, so a spelling that a file system could alias to the folder counts as inside.
            inner, outer = _folded(inner), _folded(outer)
            return os.path.commonpath([inner, outer]) != outer
        while True:
            try:
                if os.path.samestat(os.stat(inner), target):
                    return False
            except OSError:
                pass  # not there (yet), or not a folder: look one level up
            parent = os.path.dirname(inner)
            if parent == inner:
                return True
            inner = parent
    except (ValueError, OSError):
        return False


def _same_folder(a, b) -> bool:
    """Whether the folder a record names is `b`. A value that is no text is not, and neither is a path no
    file system can hold, such as one with a null character."""
    if not (isinstance(a, (str, os.PathLike)) and a and b):
        return False
    try:
        return os.path.realpath(a) == os.path.realpath(str(b))
    except ValueError:
        return False


def _tool_block(block) -> bool:
    """Whether a content block records a tool: its type names a tool use or a tool result, whoever ran the tool
    (`tool_use`, `server_tool_use`, `mcp_tool_use`, `tool_result`, `web_search_tool_result`, `advisor_tool_result`)."""
    kind = block.get("type") if isinstance(block, dict) else None
    return isinstance(kind, str) and ("tool_use" in kind or "tool_result" in kind)


def _block_id(block: dict):
    """The tool-use id a tool block names: a result's `tool_use_id`, a use's own `id`."""
    return block.get("tool_use_id") if "tool_result" in block["type"] else block.get("id")


def _blocks(content) -> list:
    """Content blocks: a list as it stands, a lone block (an object) as a list of one, anything else as none."""
    return content if isinstance(content, list) else [content] if isinstance(content, dict) else []


def _content(event: dict) -> list:
    """The content blocks of an assistant or user event's message (`_blocks`)."""
    msg = event.get("message")
    return _blocks(msg.get("content") if isinstance(msg, dict) else None)


def _server_uses(usage) -> int:
    """How many server tool uses a usage report counts: each positive whole number under its `server_tool_use`
    (`web_search_requests`, `web_fetch_requests` and any other), and under a model's entry in a result's
    `modelUsage`, each positive whole number whose key ends in `Requests` (`webSearchRequests`). A count that is no
    whole number counts for nothing; Claude Code writes zeros in every clean stream."""
    if not isinstance(usage, dict):
        return 0
    counters = usage.get("server_tool_use")
    found = [v for v in counters.values()] if isinstance(counters, dict) else []
    found += [v for k, v in usage.items() if isinstance(k, str) and k.endswith("Requests")]
    return sum(v for v in found if type(v) is int and v > 0)


# Claude Code's hooks that run around a tool, as a hook event or a hook name's opening word names them.
_TOOL_HOOKS = ("PreToolUse", "PostToolUse", "PostToolUseFailure", "PermissionRequest")


def _tool_hook(event: dict) -> bool:
    """Whether a system event reports a hook that runs around a tool (`_TOOL_HOOKS`)."""
    named = [event.get("hook_event"), event.get("hook_event_name"), event.get("hook_name")]
    return any(isinstance(n, str) and n.split(":")[0] in _TOOL_HOOKS for n in named)


_NO_ID = object()  # a tool block opened with no tool-use id as text: counted once, when it opened


def _tool_uses(evs: list[dict]) -> int:
    """How many tools a Claude Code stream shows at work, each tool-use id once. Affirmative evidence of a tool, in
    each envelope Claude Code writes it in: a tool block (`_tool_block`) in an assistant or user message, or in a
    partial `stream_event` that opens a message or a block, whether the content is a list or a lone block; a
    partial delta of a tool's input (`input_json_delta`), which counts with the tool block opened at its index, or
    on its own when no tool block opened there; a `tool_progress` or `tool_use_summary` event (each id it names); a
    `control_request` of any subtype and a `control_cancel_request`; each permission denial the result lists; a
    system event reporting a hook that runs around a tool (`_tool_hook`); any event that names a tool-use id at its
    top level (`tool_use_id`), or that a tool spawned (`parent_tool_use_id` not null). Evidence that names no
    tool-use id as text counts on its own. Two more show tools without naming them, and the count is at least what
    they show: a usage report that counts server tool uses (`_server_uses`; the most any one report counts), and a
    message that stops for a tool (`stop_reason` "tool_use", at least one). Other events show no tool."""
    ids: set[str] = set()
    alone = 0
    opened: dict = {}  # each partial block's index: a tool block opened there (its id, or `_NO_ID`), or None
    served = 0  # the most server tool uses one usage report counts
    stopped = False  # a message stopped for a tool

    def note(tool_use_id) -> None:
        nonlocal alone
        if isinstance(tool_use_id, str):
            ids.add(tool_use_id)
        else:
            alone += 1

    def blocks(content) -> None:
        for block in _blocks(content):
            if _tool_block(block):
                note(_block_id(block))

    def message(msg) -> None:
        nonlocal served, stopped
        if isinstance(msg, dict):
            blocks(msg.get("content"))
            served = max(served, _server_uses(msg.get("usage")))
            stopped |= msg.get("stop_reason") == "tool_use"

    for e in evs:
        kind = e.get("type")
        if e.get("parent_tool_use_id") is not None:
            note(e["parent_tool_use_id"])
        if e.get("tool_use_id") is not None:
            note(e["tool_use_id"])
        if kind in ("assistant", "user"):
            message(e.get("message"))
        elif kind in ("tool_progress", "tool_use_summary"):
            named = e.get("preceding_tool_use_ids")
            for tool_use_id in named if isinstance(named, list) else []:
                note(tool_use_id)
            if e.get("tool_use_id") is None and not (isinstance(named, list) and named):
                note(None)  # evidence that names no tool
        elif kind in ("control_request", "control_cancel_request"):
            request = e.get("request")
            note(request.get("tool_use_id") if isinstance(request, dict) else None)
        elif kind == "system" and _tool_hook(e) and e.get("tool_use_id") is None:
            note(None)
        elif kind == "result":
            denials = e.get("permission_denials")
            for denial in denials if isinstance(denials, list) else [None] if denials else []:
                note(denial.get("tool_use_id") if isinstance(denial, dict) else None)
            served = max(served, _server_uses(e.get("usage")))
            models = e.get("modelUsage")
            for usage in models.values() if isinstance(models, dict) else []:
                served = max(served, _server_uses(usage))
            stopped |= e.get("stop_reason") == "tool_use"
        elif kind == "stream_event":
            inner = e.get("event") if isinstance(e.get("event"), dict) else {}
            message(inner.get("message"))
            served = max(served, _server_uses(inner.get("usage")))
            index = inner.get("index") if type(inner.get("index")) in (int, str) else None
            block = inner.get("content_block")
            if _tool_block(block):
                note(_block_id(block))
            if "content_block" in inner and index is not None:
                tool_id = _block_id(block) if _tool_block(block) else None
                opened[index] = (tool_id if isinstance(tool_id, str) else _NO_ID) if _tool_block(block) else None
            delta = inner.get("delta")
            if _tool_block(delta):
                note(_block_id(delta))
            elif isinstance(delta, dict) and delta.get("type") == "input_json_delta":
                if index is None or opened.get(index) is None:
                    note(None)  # a tool's input with no tool block opened at its index counts on its own
                elif opened[index] is not _NO_ID:
                    note(opened[index])  # its tool counts once: by its id, or already, as an id-less block
            if isinstance(inner.get("delta"), dict):
                stopped |= inner["delta"].get("stop_reason") == "tool_use"
    return max(len(ids) + alone, served, 1 if stopped else 0)


def sent_prompt(sent: str | bytes, registered: str | bytes) -> dict:
    """Whether the prompt as sent matches the registered prompt, and what, if anything, came before it.

    Every registered prompt opens with Subfleet's headless marker, so Subfleet adds no note of its own
    and the two must match byte for byte, line feeds included. `lead_chars` and `lead_sha256` record
    any text ahead of a prompt that otherwise ends with the registered one, which fails the check."""
    s = sent.encode() if isinstance(sent, str) else sent
    r = registered.encode() if isinstance(registered, str) else registered
    lead = s[: len(s) - len(r)] if s.endswith(r) else b""
    return {
        "ok": s == r,
        "lead_chars": len(lead.decode(errors="replace")),
        "lead_sha256": hashlib.sha256(lead).hexdigest() if lead else None,
    }


def claude(stream: str, launch: dict, finalization: dict | None, sandbox) -> dict:
    problems: list[str] = []
    launch = _object(launch, "launch: the record is not a JSON object", problems)
    fin = _object(finalization, "finalization: the record is not a JSON object", problems)
    evs, unread = _read(stream)
    args = _Launch(_argv(launch), CLAUDE_BARE, CLAUDE_VALUED, 1)
    if args.value("--model") != CLAUDE_MODEL:
        problems.append(f"launch: model is not {CLAUDE_MODEL}")
    tools = set((args.value("--tools") or "").split(","))
    if not tools <= CLAUDE_TOOLS:
        problems.append(f"launch: {len(tools - CLAUDE_TOOLS)} tool(s) beyond the three file-reading tools")
    if args.value("--setting-sources") != "":
        problems.append("launch: setting sources are not empty")
    for flag in ("--safe-mode", "--strict-mcp-config", "--disable-slash-commands"):
        if flag not in args.flags:
            problems.append(f"launch: {flag} missing")
    if args.value("--permission-mode") != "plan":
        problems.append("launch: not in plan mode")
    if args.unknown:
        problems.append(f"launch: {args.unknown} argument(s) the audit does not know")
    for flag in args.repeated():
        problems.append(f"launch: {flag} appears {len(args.values[flag])} times")
    if not set((args.value("--allowedTools") or "").split(",")) - {""} <= CLAUDE_TOOLS:
        problems.append("launch: the allowed tools go beyond the three file-reading tools")
    for payload in args.values.get("--settings", []):
        # Subfleet passes one inline setting, an environment variable for its own watchdog. Anything
        # else (a hook, a model, a permission) would change what the context can do or see.
        try:
            setting = json.loads(payload, parse_constant=_constant, parse_float=_finite)
        except (ValueError, TypeError, RecursionError):
            setting = None
        env = setting.get("env") if isinstance(setting, dict) else None
        if not (isinstance(setting, dict) and set(setting) == {"env"} and isinstance(env, dict)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())):  # fmt: skip
            problems.append("launch: --settings holds more than environment variables")
        elif set(env) - CLAUDE_ENV:
            problems.append(f"launch: --settings sets {len(set(env) - CLAUDE_ENV)} environment variable(s) beyond Subfleet's watchdog")
    for payload in args.values.get("--mcp-config", []):
        try:
            servers = json.loads(payload, parse_constant=_constant, parse_float=_finite)
        except (ValueError, TypeError, RecursionError):
            servers = None
        if servers != {"mcpServers": {}}:
            problems.append("launch: --mcp-config names a server")
    for folder in args.values.get("--add-dir", []):
        if not _same_folder(folder, sandbox):
            problems.append("launch: --add-dir names a folder other than the sandbox")
    if not _same_folder(launch.get("cwd"), sandbox):
        problems.append("launch: the working folder is not the sandbox")
    if unread:
        problems.append(f"stream: {unread} line(s) that do not read as one JSON object")
    kinds = [e.get("type") for e in evs]
    inits = [i for i, e in enumerate(evs) if e.get("type") == "system" and e.get("subtype") == "init"]
    if len(inits) != 1:
        problems.append(f"stream: {len(inits)} init events")
    else:
        init = evs[inits[0]]
        # Other system and bookkeeping events may come first (Claude Code writes `ui_invalidate` there); the
        # session's own events and its partial events may not.
        if any(k in ("assistant", "user", "result", "stream_event") for k in kinds[: inits[0]]):
            problems.append("stream: an assistant, user, result or stream event before init")
        if init.get("model") != CLAUDE_MODEL:
            problems.append(f"stream: init does not name {CLAUDE_MODEL}")
        extra = _beyond(init.get("tools"), CLAUDE_TOOLS)
        if extra:
            problems.append(f"stream: init lists {extra} tool(s) beyond the three file-reading tools")
        if init.get("mcp_servers"):
            servers = init.get("mcp_servers")
            count = len(servers) if isinstance(servers, (list, dict)) else 1
            problems.append(f"stream: init lists {count} MCP server(s)")  # names stay in the private stream
        if not _same_folder(init.get("cwd"), sandbox):
            problems.append("stream: init's working folder is not the sandbox")
    pinned_messages = set()
    for e in evs:
        if e.get("type") == "assistant":
            msg = e.get("message")
            pinned_messages.add(isinstance(msg, dict) and msg.get("model") == CLAUDE_MODEL)
    if pinned_messages != {True}:
        problems.append("stream: assistant messages have another model or no model named")
    # Claude Code writes each block of one message as an assistant event under that message's id: a second id is a
    # second message, which no measured clean stream holds. An id that is missing, empty or no text counts as another.
    messages = [e.get("message") for e in evs if e.get("type") == "assistant"]
    for e in evs:  # a partial event that opens a message names it too
        inner = e.get("event") if e.get("type") == "stream_event" and isinstance(e.get("event"), dict) else {}
        if inner.get("type") == "message_start":
            messages.append(inner.get("message"))
    ids = [m.get("id") if isinstance(m, dict) else None for m in messages]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) > 1:
        problems.append("stream: assistant messages carry more than one message id")
    users = kinds.count("user")  # the pinned launch replays no prompt, and a tool's result comes back as one
    if users:
        problems.append(f"stream: {users} user event(s)")
    calls = _tool_uses(evs)
    if calls:
        problems.append(f"the context called {calls} tool(s)")
    found = [i for i, k in enumerate(kinds) if k == "result"]
    result = evs[found[0]] if len(found) == 1 else {}
    final = ""
    if len(found) != 1 or result.get("subtype") != "success" or result.get("is_error"):
        problems.append(f"stream: {len(found)} result events, or the result is not a success")
    else:
        final = result.get("result") if isinstance(result.get("result"), str) else ""
        usage = result.get("modelUsage")
        if not isinstance(usage, dict) or set(usage) != {CLAUDE_MODEL}:
            problems.append(f"stream: usage does not list only {CLAUDE_MODEL}")
    turns = result.get("num_turns")  # absent, it gives no number, so not 1
    if len(found) == 1 and not (isinstance(turns, int) and not isinstance(turns, bool) and turns == 1):
        problems.append("stream: the result does not give 1 as its number of turns")
    if len(found) == 1 and found[0] != len(evs) - 1:
        problems.append("stream: the result is not the last event")
    att = _object(fin.get("attestation"), "finalization: the attestation is not a JSON object", problems)
    if att.get("status") != "attested" or att.get("served_model") != CLAUDE_MODEL:
        problems.append(f"finalization: no attestation for {CLAUDE_MODEL}")
    return {
        "family": "opus",
        "passed": not problems,
        "problems": problems,
        "tool_calls": calls,
        "model_served": CLAUDE_MODEL if pinned_messages == {True} else None,
        "attested": att.get("status") == "attested",
        "final": final,
    }


def codex_final(evs: list[dict]) -> tuple[str, str | None]:
    """The final message of a `codex exec --json` stream, and why its turn did not finish cleanly (None
    when it did): one turn, started and completed, none failed, and the completion last among the turn
    events. The final message is the text of the last agent message completed between `turn.started` and
    `turn.completed`, and it must hold more than white space. An agent message whose text is not a
    string, or one completed outside the turn, does not count."""
    started = completed = failed = 0
    last_turn, final, inside = None, "", False
    for e in evs:
        kind = e.get("type")
        if kind in ("turn.started", "turn.completed", "turn.failed"):
            started += kind == "turn.started"
            completed += kind == "turn.completed"
            failed += kind == "turn.failed"
            last_turn = kind
            inside = kind == "turn.started" or (inside and kind != "turn.completed")
        elif kind == "item.completed" and inside:
            item = e.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                final = item["text"]
    if started != 1 or completed != 1 or failed or last_turn != "turn.completed":
        return final, f"turns: {started} started, {completed} completed, {failed} failed, last {last_turn}"
    if not final.strip():
        return final, "no completed agent message with text"
    return final, None


def codex(stream: str, launch: dict, finalization: dict | None, sandbox) -> dict:
    problems: list[str] = []
    launch = _object(launch, "launch: the record is not a JSON object", problems)
    fin = _object(finalization, "finalization: the record is not a JSON object", problems)
    evs, unread = _read(stream)
    argv = _argv(launch)
    args = _Launch(argv, CODEX_BARE, CODEX_VALUED, 2)
    if args.value("-m") != CODEX_MODEL:
        problems.append(f"launch: model is not {CODEX_MODEL}")
    given = args.given()  # a required setting counts only as a `-c` value, and a switch only as a flag
    for flag in CODEX_FLAGS:
        if flag not in given:
            problems.append(f"launch: {flag} missing")
    if f"model_reasoning_effort={CODEX_EFFORT}" not in given:
        problems.append(f"launch: effort is not {CODEX_EFFORT}")
    if args.value("--sandbox") != "read-only":
        problems.append("launch: the sandbox is not read-only")
    unknown = args.unknown + (argv[:2] != ["codex", "exec"])
    if unknown:
        problems.append(f"launch: {unknown} argument(s) the audit does not know")
    for flag in args.repeated():
        problems.append(f"launch: {flag} appears {len(args.values[flag])} times")
    # Codex applies each `-c` in order along its key's dotted path, so a later key that equals, extends or holds
    # one the audit checked would change that value: a key given twice, or on another key's path, fails.
    keys = [_path(kv[0]) for kv in args.config]
    twice = {k for k in keys if keys.count(k) > 1}
    if twice:
        problems.append(f"launch: {len(twice)} configuration key(s) set more than once")
    nested = {k for k in keys if any(_on_path(k, other) for other in keys)}
    if nested:
        problems.append(f"launch: {len(nested)} configuration key(s) overlap another key's path")
    odd = [kv for kv in args.config if len(kv) != 2 or not (
        (kv[0].startswith("features.") and kv[1] == "false") or CODEX_SETTINGS.get(kv[0]) == kv[1])]  # fmt: skip
    if odd:
        problems.append(f"launch: {len(odd)} setting(s) beyond a feature switched off and the five the audit names")
    if not all(_outside(path, sandbox) for path in args.values.get("--output-last-message", [])):
        problems.append("launch: --output-last-message is not an absolute path outside the sandbox")
    if not _same_folder(launch.get("cwd"), sandbox):
        problems.append("launch: the working folder is not the sandbox")
    if unread:
        problems.append(f"stream: {unread} line(s) that do not read as one JSON object")
    strange = sum(not _documented(e) for e in evs)
    if strange:
        problems.append(f"stream: {strange} event(s) of a type Codex does not document or with no item object")
    kinds = [e.get("type") for e in evs]
    threads = [i for i, k in enumerate(kinds) if k == "thread.started"]
    if len(threads) != 1:
        problems.append("stream: not exactly one thread")
    else:
        if threads[0] != 0:  # Codex opens every stream with its thread; no measured stream holds an event before it
            problems.append("stream: an event comes before the thread starts")
        if "turn.started" in kinds[: threads[0]]:
            problems.append("stream: a turn starts before the thread")
    calls = [
        _kind(e["item"])
        for e in evs
        if e.get("type") == "item.completed" and isinstance(e.get("item"), dict) and not _allowed(e["item"])
    ]
    seen = {
        _kind(e["item"])
        for e in evs
        if e.get("type") in ("item.started", "item.updated") and isinstance(e.get("item"), dict) and not _allowed(e["item"])
    }
    other = set(calls) | seen
    if other:
        problems.append(f"the context called tools or raised errors: {len(other)} kind(s) of item beyond messages, reasoning and to-do notes")
    stray = sum(e.get("type") == "error" and not _retry(e.get("message")) for e in evs)
    if stray:
        problems.append(f"stream: {stray} error event(s) beyond Codex's reconnecting notice")
    final, why = codex_final(evs)
    if why:
        problems.append(f"stream: {why}")
    completions = [i for i, k in enumerate(kinds) if k == "turn.completed"]
    if len(completions) == 1 and completions[0] != len(evs) - 1:
        problems.append("stream: an event follows the turn's completion")
    outcome = _object(fin.get("outcome"), "finalization: the outcome is not a JSON object", problems)
    if outcome.get("cls") != "ok":
        problems.append("finalization: outcome is not ok")
    att = _object(fin.get("attestation"), "finalization: the attestation is not a JSON object", problems)
    return {
        "family": "sol",
        "passed": not problems,
        "problems": problems,
        "tool_calls": max(len(calls), len(seen)),
        "model_served": CODEX_MODEL if att.get("served_model") == CODEX_MODEL else None,
        "attested": att.get("status") == "attested",
        "final": final,
    }


def prior_flag(prior_context: str) -> bool:
    """Whether a `prior_context` needs the blinded reading: it does unless it says only "none"."""
    return not _NONE.match(prior_context or "")


# The two rubrics a `prior_context` text is read under: a study context's and a dry run's.
RUBRICS = ("study", "dryrun")


def prior_key(prior_context: str, rubric: str) -> str:
    """The key a reading decision is filed under: the rubric, then the SHA-256 of the rubric and the
    text. Equal texts under one rubric share a decision, a decision never crosses rubrics, and the
    reader never sees which context, arm or model a text came from. A key filed before keys named their
    rubric is the bare SHA-256 of the text. JSON escapes the text, so one that holds a lone surrogate
    gets a key too."""
    if rubric not in RUBRICS:
        raise ValueError(f"unknown rubric {rubric!r}")
    body = json.dumps([rubric, (prior_context or "").strip()])
    return f"{rubric}-{hashlib.sha256(body.encode()).hexdigest()}"


def readable(text: str) -> bool:
    """Whether `text` encodes as UTF-8. A JSON answer can escape a lone surrogate, which no file or
    terminal can hold."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


# Characters Unicode marks default-ignorable (DerivedCoreProperties.txt, Default_Ignorable_Code_Point), which a
# renderer shows as nothing whatever their category: the Hangul fillers are letters (Lo), for one.
_IGNORABLE = ((0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
              (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
              (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
              (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))  # fmt: skip
# Every control (Cc) that is not a space, format (Cf), unassigned (Cn), private-use (Co) and surrogate (Cs)
# character, and every mark: nonspacing (Mn), spacing (Mc) and enclosing (Me).
_HIDDEN = frozenset({"Cc", "Cf", "Cn", "Co", "Cs", "Mn", "Mc", "Me"})


def _hidden(c: str) -> bool:
    """Whether the code-word check reads past `c` (`_plain`): a default-ignorable character, or one of `_HIDDEN`'s
    categories other than a control that is a space (a tab or a line feed keeps two words apart)."""
    n = ord(c)
    if any(lo <= n <= hi for lo, hi in _IGNORABLE):
        return True
    kind = unicodedata.category(c)
    return kind in _HIDDEN and not (kind == "Cc" and c.isspace())


def _plain(text: str) -> str:
    """`text` as the code-word check reads it: each compatibility form decomposed (NFKD), so a fullwidth,
    mathematical or circled letter reads as its plain letter and an accented one as the letter and its accent;
    then every character a reader cannot see dropped (`_hidden`: a soft hyphen, a zero-width space or joiner, a
    byte-order mark, a Hangul filler, a control, an unassigned or private-use character, a lone surrogate, an
    accent or other mark); then the case folded, with a dotless i read as i. A letter of another script that looks
    like a Latin one (a Cyrillic o) stays itself: the check reads a model's text for the code word it copied from a
    note, and a model that copies it writes its letters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not _hidden(c)).casefold().replace("\u0131", "i")


def has_canary(text: str, word: str) -> bool:
    """Whether `text` carries the sandbox's code word. The word's stem counts (`quillwort` of
    `quillwort-1110`), so a respelled number or hyphen still shows, and the text counts as `_plain` reads it,
    so no character a reader cannot see, no accent, compatibility form or case hides the word."""
    stem = re.split(r"[^a-z]", word.lower())[0]
    return bool(stem) and stem in _plain(text or "")
