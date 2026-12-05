"""Inline prompt, progress, and transcript presentation for the Qwen CLI."""

import sys

from .agent import terminal_text


class PlainTerminal:
    styled = False

    def prompt(self):
        return input("qwen> ")

    def show_prompt(self, prompt):
        pass

    def confirm(self, brief):
        print(f"Review this brief for confidential details before sending it to hosted Codex.\n\n{brief}\n", flush=True)
        return input("Send this brief using your ChatGPT login? [y/N] ").strip().lower() in ("y", "yes")

    def message(self, value, *, label=None, language=None, error=False):
        print(terminal_text(value), file=sys.stderr if error else sys.stdout, flush=True)

    def start(self, label):
        pass

    def progress(self, label):
        print(label, flush=True)

    def stop(self):
        pass


class StyledTerminal:
    styled = True

    def __init__(self, commands, *, allow_codex):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application import get_app
        from prompt_toolkit.completion import CompleteEvent, WordCompleter
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
        from rich.console import Console
        from rich.live import Live
        from rich.markdown import Heading, Markdown
        from rich.text import Text

        class HeadingLeft(Heading):
            LEVEL_ALIGN = {}

        class TranscriptMarkdown(Markdown):
            elements = {**Markdown.elements, "heading_open": HeadingLeft}

        keys = KeyBindings()
        completer = WordCompleter(list(commands), meta_dict=commands, sentence=True)

        @Condition
        def entering_command():
            text = get_app().current_buffer.text
            return text.startswith("/") and not any(character.isspace() for character in text)

        @keys.add("enter")
        def submit(event):
            event.current_buffer.validate_and_handle()

        @keys.add("escape", "enter")
        @keys.add("c-j")
        def newline(event):
            event.current_buffer.insert_text("\n")

        @keys.add("tab")
        def complete_command(event):
            buffer = event.current_buffer
            if buffer.complete_state:
                buffer.complete_next()
                return
            if not entering_command():
                buffer.insert_text("    ")
                return
            if not buffer.document.is_cursor_at_the_end:
                return
            matches = list(completer.get_completions(buffer.document, CompleteEvent(completion_requested=True)))
            if len(matches) == 1:
                buffer.apply_completion(matches[0])
            elif matches:
                buffer.start_completion(select_first=True, complete_event=CompleteEvent(completion_requested=True))

        self.style = Style.from_dict({
            "lead": "ansicyan bold", "divider": "ansicyan", "hint": "ansigray",
            "bottom-toolbar": "noinherit ansigray", "review": "ansiyellow bold",
        })
        self.markdown = TranscriptMarkdown
        self.live = Live
        self.text = Text
        self.mode = "Codex by approval" if allow_codex else "Local only"
        self.console = Console()
        self.composer = PromptSession(
            self.compose_prompt,
            multiline=True,
            prompt_continuation=[("class:lead", "│  ")],
            key_bindings=keys,
            completer=completer,
            complete_while_typing=entering_command,
            reserve_space_for_menu=4,
            style=self.style,
            erase_when_done=True,
            placeholder=[("class:hint", "Ask Qwen or type / for commands")],
            bottom_toolbar=lambda: f" Enter send  ·  Alt+Enter newline  ·  / commands  ·  {self.mode} ",
        )
        self.status = None
        self.preview = None
        self.preview_text = ""

    def compose_prompt(self):
        width = min(self.console.width, 92)
        return [("class:divider", "╭─ "), ("class:lead", "Qwen4"),
                ("class:divider", " " + "─" * max(width - 9, 0) + "\n│  ")]

    def prompt(self):
        return self.composer.prompt()

    def show_prompt(self, prompt):
        from rich.text import Text

        cleaned = terminal_text(prompt)
        preview = "\n".join(cleaned[:750].split("\n")[:5])
        content = Text(preview)
        if preview != cleaned:
            content.append(f"\n… {len(prompt):,} characters submitted", style="dim")
        self.console.print(Text("You", style="bold cyan"))
        self.console.print(content, width=min(self.console.width, 92))

    def confirm(self, brief):
        from prompt_toolkit.application import Application
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import HSplit, Layout
        from prompt_toolkit.widgets import Frame, Label, TextArea

        self.stop()
        body = TextArea(text=brief, read_only=True, scrollbar=True)
        body.buffer.cursor_position = 0
        keys = KeyBindings()

        @keys.add("y")
        @keys.add("Y")
        def approve(event):
            event.app.exit(result=True)

        @keys.add("n")
        @keys.add("N")
        @keys.add("escape")
        @keys.add("c-c")
        @keys.add("c-d")
        def cancel(event):
            event.app.exit(result=False)

        layout = Layout(HSplit([
            Frame(body, title="Brief for hosted Codex"),
            Label("Y send  ·  N/Esc cancel  ·  ↑↓/PgUp/PgDn scroll", style="class:review"),
            Label("Review the exact text before sending with your ChatGPT login.", style="class:hint"),
        ]), focused_element=body)
        return Application(layout=layout, key_bindings=keys, style=self.style, full_screen=True,
                           enable_page_navigation_bindings=True, erase_when_done=True).run()

    def message(self, value, *, label=None, language=None, error=False):
        from rich.syntax import Syntax
        from rich.text import Text

        self.stop()
        value = terminal_text(value)
        if label:
            self.console.print()
            self.console.print(Text(label, style="bold magenta" if label == "Codex" else "bold cyan"))
        if language == "markdown":
            content = self.markdown(value, justify="default", hyperlinks=False)
        elif language == "diff":
            content = Syntax(value, "diff", background_color="default", word_wrap=True)
        else:
            content = Text(value, style="red" if error else "")
        self.console.print(content, width=min(self.console.width, 92))

    def start(self, label):
        if self.preview is not None:
            self.stop()
        if self.status is None:
            self.status = self.console.status(label, spinner="dots", spinner_style="cyan")
            self.status.start()
        else:
            self.status.update(label)

    def stream(self, value):
        if self.preview is None:
            self.stop()
            self.preview = self.live(console=self.console, transient=True)
            self.preview.start()
        self.preview_text = (self.preview_text + terminal_text(value))[-4000:]
        self.preview.update(self.text(self.preview_text))

    def progress(self, label):
        self.start(label)

    def stop(self):
        if self.preview is not None:
            self.preview.stop()
            self.preview = None
            self.preview_text = ""
        if self.status is not None:
            self.status.stop()
            self.status = None
