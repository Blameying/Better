<p align="center">
  <img src="./assets/readme/en/hero.svg" width="100%" alt="Better — Terminal-Native Multi-Agent Coding Workbench">
</p>

<p align="center">
  <a href="./README.md">中文</a> | <strong>English</strong>
</p>

<p align="center">
  <a href="#tui-showcase">TUI Showcase</a> •
  <a href="#core-capabilities">Core Capabilities</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#common-commands--modes">Commands</a> •
  <a href="#keybindings">Keybindings</a> •
  <a href="#configuration--testing">Configuration &amp; Testing</a>
</p>

**Better** is a terminal-native multi-agent coding workbench and declarative harness written in Rust. Organized as a 10-crate workspace compiled into a single static binary, it centralizes multi-turn orchestration, subagent scheduling, append-only trajectory logging, and policy enforcement in the core runtime, exposing three interchangeable frontends: a full-screen split-pane TUI, a lightweight Inline REPL, and a structured Headless JSONL interface.

---

<p align="center" id="tui-showcase">
  <img src="./assets/readme/en/section-tui.svg" width="100%" alt="01 TUI Showcase: Lunar Surface Workbench">
</p>

### Multi-Session Split Panes & Attention Alerts

The left sidebar tracks multiple independent sessions and their subagent trees; the main stage supports side-by-side or stacked splits between a Lead agent and any Subagent. When a background session completes all work while unfocused, it surfaces an `❕` badge in the sidebar alongside a floating toast and statusline alert that clears automatically once you view the latest output.

<p align="center">
  <img src="./assets/readme/tui-workspace.png" width="100%" alt="Better TUI workspace showing multi-session sidebar, Lead and code-reviewer split panes, floating completion toast, and statusline">
</p>

### LunarVim-Style `<leader>` Which-Key Overlay

In Normal mode, press `<leader>` (`Space`) or `<C-w>` to open a hierarchical `which-key` shortcut guide at the bottom of the screen for quick navigation and discovery.

<p align="center">
  <img src="./assets/readme/tui-whichkey.png" width="100%" alt="Better TUI LunarVim-style leader which-key shortcut overlay">
</p>

### Floating Interactive PTY (`Ctrl+\`)

Press `Ctrl+\` anywhere in the workbench to toggle a persistent floating shell with tabs, scrollback, and full passthrough for interactive tools (`vim`, `htop`). Hiding the overlay keeps background processes running without interrupting the active agent conversation.

<p align="center">
  <img src="./assets/readme/tui-pty.png" width="100%" alt="Better TUI floating interactive PTY running cargo test and git status">
</p>

---

## Core Capabilities

| Area | Details |
| :--- | :--- |
| **Three Frontends** | Full-screen split-pane TUI (`better tui`), inline terminal REPL (`better`), and one-shot / structured JSONL headless modes (`better -p` / `--stdio-protocol`). |
| **Multi-Agent Orchestration** | Background Subagent dispatch with optional Git worktree isolation, persistent DAG task board (`better task`), file-backed team mailbox (`better msg`), local peer IPC (`better peer`), and Goal/Loop background schedules. |
| **Append-Only Trajectory & Forking** | Every session records a strongly typed event stream in `log/journal.jsonl` with large payloads offloaded to `log/blobs/`. Run `/fork` or `better fork` from the current node or any historical `--seq` to create a fully independent session without touching workspace files. |
| **`@` Path Completion** | Non-blocking `@` file reference completion in both TUI and REPL covering workspace files as well as external relative (`@../`), absolute (`@/`), home (`@~/`), and quoted paths containing spaces (`@"..."`). |
| **Declarative Harness & Evolution** | Declare prompts, skills, policies, hooks, and `/undo` protection via `.better/harness` or `~/.better/harness`. Extract reusable skill drafts from failure-to-recovery episodes (`better harness extract`) and run isolated blind-selected self-iteration (`better evolve`). |
| **Multi-Provider & CLI-Only MCP** | Native adapters for OpenAI Chat/Responses, Anthropic Claude, Gemini, and compatible endpoints (DeepSeek, OpenRouter, Kimi, Zhipu, Qwen). MCP servers are queried on demand via `better mcp` so unused tool schemas never bloat model context. |

---

<p align="center" id="architecture">
  <img src="./assets/readme/en/section-arch.svg" width="100%" alt="02 Architecture: 10-Crate Layered Design">
</p>

<p align="center">
  <img src="./assets/readme/en/architecture.svg" width="100%" alt="Better 10-crate three-layer architecture diagram">
</p>

### Architectural Decisions

- **Frontend-Runtime Decoupling**: Multi-turn loops, subagent lifecycles, Goal/Loop schedules, and session attention alerts live in the core runtime. TUI, Inline REPL, and `--stdio-protocol` only send commands and consume event streams, keeping capabilities consistent across frontends.
- **Append-Only Trajectory & Safe Forking**: Session history is persisted as an append-only `log/journal.jsonl` stream (with large payloads offloaded to `log/blobs/`), enabling deterministic state reconstruction by `--seq`. Forking copies session state only and never touches workspace files.
- **Zero-`unsafe` Safety Baseline**: The workspace enforces `unsafe_code = "deny"` and `clippy::all = "warn"` across all 10 crates.

<details>
<summary>Inspect all 10 workspace crates</summary>

| Crate | Responsibility |
| :--- | :--- |
| `better-protocol` | Strongly typed `AgentEvent`, `ClientCommand`, append-only `TrajectoryRecord` schema, and protocol versioning. |
| `better-providers` | Unified streaming LLM clients (OpenAI Chat/Responses, Anthropic, Gemini), retry handling, and cost metering. |
| `better-harness` | Declarative harness loader, `SurfaceSpec` static validator, hook execution, policy sandbox, and `/undo` snapshots. |
| `better-core` | `AgentEngine` execution loop, automatic context compaction, `TrajectoryWriter`, and state reconstruction. |
| `better-session` | Session persistence, independent `fork_session`, redacted export, `@` path completion engine, `AuthStore`, and MCP client. |
| `better-team` | Multi-session runtime, Subagent dispatch and worktree isolation, Goal/Loop scheduler, attention coordinator, and local IPC. |
| `better-evolve` | Trajectory recovery-episode detection, skill draft extraction, and multi-round blind-selected harness evolution. |
| `better-ui` | Shared Markdown renderer, syntax highlighting, generic `KeymapTrie`, and layout primitives for TUI and REPL. |
| `better-tui` | Ratatui full-screen workbench, Lunar Surface theme, `<leader>` which-key overlay, and `vt100` floating PTY. |
| `better-cli` | Main `better` binary integrating TUI launch, Inline REPL, Headless JSONL, and all management subcommands. |

</details>

---

<p align="center" id="quickstart">
  <img src="./assets/readme/en/section-start.svg" width="100%" alt="03 Quickstart: Install, Commands & Keybindings">
</p>

### Prerequisites

- **Rust toolchain**: `rustc >= 1.89`
- **Operating System**: macOS or Linux (native PTY and Unix socket IPC)

### Build & Install

```bash
git clone https://github.com/Blameying/Better.git
cd Better
cargo install --path crates/better-cli
```

Or build locally without installing:

```bash
cargo build --release -p better-cli
./target/release/better --version
```

### Configure a Provider

Run the interactive setup wizard or save a preset key directly (credentials are saved in `~/.better/auth.json`):

```bash
# Open interactive provider setup
better provider

# Save a key for a preset and set it as default (deepseek, openai, anthropic, openrouter, gemini, kimi, zhipu, qwen)
better login deepseek --use

# Query available models from the active endpoint
better models
```

> [!TIP]
> You can also supply keys through standard environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`) or override endpoints per run with `--provider`, `--model`, `--api-base`, and `--api-key-env`.

---

## Common Commands & Modes

### 1. Interactive Workbench & REPL

```bash
# Launch the full-screen split-pane TUI
better tui

# Launch the lightweight Inline REPL
better

# Resume the latest session in the current directory
better tui -c
better -c

# Resume a specific session by ID or prefix
better tui --session 20261210-114200
```

### 2. Headless Execution & Protocol Server

```bash
# One-shot headless run: activity logs on stderr, final reply on stdout
better -p "Audit refresh-token rotation in src/auth/token.rs and add unit tests"

# Emit structured JSONL EventEnvelope stream for CI or external orchestrators
better -p "Summarize regression risks in this diff" --json

# Run as a pure stdin/stdout JSONL protocol server
better --stdio-protocol
```

### 3. Session Forking, Export & Inspection

```bash
# List stored sessions (filter by --workdir or emit --json)
better sessions --limit 20

# Fork the latest session at its current safe checkpoint (never modifies workspace files)
better fork --name "redis-token-store"

# Fork from a specific trajectory event sequence --seq with a different model
better fork 20261210-114200 --seq 18 --name "alt-plan" --model deepseek-reasoner

# Export a redacted transcript as Markdown, HTML, or a standard evidence bundle
better export -c --format md -o session.md
better export -c --format bundle -o ./evidence_bundle
```

> [!NOTE]
> Inside TUI or REPL, type `/fork [new-name]` to branch directly from the live session state.

### 4. Harness, Evolution, Collaboration & MCP

```bash
# Initialize, validate, and preview a declarative Harness tree
better harness init --examples
better harness validate
better harness show --rendered

# Extract a reusable skill draft from recovery episodes in a past session
better harness extract -c --target project

# Run controlled outer self-iteration with isolated rollouts and blind selection
better evolve --task "Fix retry backoff jitter and add boundary tests" --mode agg --branches 2 --max-total-cost 1.5

# Inspect and invoke MCP tools on demand without injecting schemas into the system prompt
better mcp list
better mcp tools <server>

# Team collaboration: persistent DAG task board, file mailbox, and local peer IPC
better task list
better msg inbox
better peer list
```

---

## Keybindings

High-frequency bindings in `better tui` (press `?` or `<leader>` in Normal mode for the complete interactive reference):

| Key | Mode | Action |
| :--- | :--- | :--- |
| `i` / `Esc` | Normal / Insert | Enter Insert mode / return to Normal mode |
| `<leader>` (`Space`) | Normal | Open hierarchical `which-key` menu (`s` sessions, `w` windows, `v` views, `a` alerts) |
| `<leader> e` / `Ctrl+B` | Normal / Global | Toggle left session & subagent sidebar |
| `<leader> w v` / `<leader> w s` | Normal | Side-by-side split / stacked split for Lead and Subagent |
| `<leader> s n` / `<leader> s r` | Normal | Create new session / rename active session |
| `<leader> a j` / `N` | Normal | Jump to next completed background session alert |
| `Ctrl+\` | Global | Toggle floating interactive PTY (`Alt+T` new tab, `Alt+[/]` switch tabs) |
| `@` | Insert | Trigger non-blocking workspace & external directory path completion |
| `/fork` / `/undo` / `/compact` | Insert | Fork active session / undo tool edits / manually compact context |

---

## Configuration & Testing

### Default Storage Layout

Better stores global settings, credentials, session trajectories, and team state under `~/.better/` (overridable via `BETTER_HOME`):

```text
~/.better/
├── auth.json              # Provider API credentials (mode 0600)
├── settings.json          # Default model, provider, and user preferences
├── ui.toml                # Declarative UI theme and layout (created by `better ui init`)
├── harness/               # User-level default Harness (project `.better/harness` takes precedence)
├── library/<domain>/      # Evolution experience library and dependency graph
├── sessions/<session_id>/ # Session directory (`log/journal.jsonl`, `log/blobs/`, `transcript.json`)
└── teams/<team>/          # Shared DAG task board and file-backed mailboxes
```

> [!IMPORTANT]
> Run `better ui init` to generate `~/.better/ui.toml` and customize statuslines, colors, and rendering options without recompiling.

### Verification & Tests

```bash
# Lint gate (zero warnings)
cargo clippy --workspace --all-targets -- -D warnings

# Run full workspace unit and integration test suite
cargo test --workspace
```
