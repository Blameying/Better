<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="Better — 终端原生多智能体编程工作台与声明式运行框架">
</p>

<p align="center">
  <strong>中文</strong> | <a href="./README.en.md">English</a>
</p>

<p align="center">
  <a href="#界面预览">界面预览</a> •
  <a href="#核心能力">核心能力</a> •
  <a href="#架构设计">架构设计</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="#常用命令与模式">常用命令与模式</a> •
  <a href="#快捷键速查">快捷键速查</a> •
  <a href="#配置路径与测试">配置路径与测试</a>
</p>

**Better** 是使用 Rust 编写的终端原生多智能体编程工作台与声明式运行框架。项目将单个静态二进制划分为十个职责独立的 Crate，将多回合编排、子智能体调度、只追加事件轨迹与策略约束收敛在核心层，向用户提供全屏分屏 TUI、轻量 Inline REPL 与结构化 Headless JSONL 三种交互形态。

---

<p align="center" id="界面预览">
  <img src="./assets/readme/section-tui.svg" width="100%" alt="01 界面预览：Lunar Surface 终端工作台">
</p>

### 多会话分屏与完成提醒

左侧边栏统一展示多个独立会话与子智能体树；主视图支持 Lead 与 Subagent 并排或上下分屏。后台会话全部任务完成且当前未处于查看焦点时，边栏以 `❕` 标记并在右上角与状态栏弹出提醒，查看最新消息后自动消除。

<p align="center">
  <img src="./assets/readme/tui-workspace.png" width="100%" alt="Better TUI 主工作区实景：左侧多会话与子智能体树、主视图 Lead 与 code-reviewer 分屏、右上角完成提醒与底部状态栏">
</p>

### LunarVim 风格 `<leader>` 快捷键提示

Normal 模式下按下 `<leader>`（空格键）或 `<C-w>` 可唤起底部分级 `which-key` 快捷键提示，方便按组发现与执行常用操作。

<p align="center">
  <img src="./assets/readme/tui-whichkey.png" width="100%" alt="Better TUI LunarVim 风格 leader 快捷键提示弹窗">
</p>

### 浮动交互式 PTY 终端（`Ctrl+\`）

在工作台内按 `Ctrl+\` 随时呼出或隐藏持久化交互式 Shell（支持多标签、滚动回看及 `vim`/`htop` 全屏透传），隐藏后后台进程保持运行，不中断当前智能体对话。

<p align="center">
  <img src="./assets/readme/tui-pty.png" width="100%" alt="Better TUI 浮动交互式 PTY 终端运行 cargo test 与 git status">
</p>

---

## 核心能力

| 模块 | 能力说明 |
| :--- | :--- |
| **三种运行形态** | 全屏分屏 TUI（`better tui`）、终端内嵌 REPL（`better`）、单次执行与纯 JSONL 协议模式（`better -p` / `--stdio-protocol`）。 |
| **多智能体与后台编排** | 支持 Lead 派发后台 Subagent、共享持久化 DAG 任务板（`better task`）、文件邮箱（`better msg`）、跨进程本地 IPC（`better peer`）以及 Goal/Loop 周期任务。 |
| **只追加轨迹与会话分叉** | 每次会话以强类型事件流写入只追加日志 `log/journal.jsonl`（大负载自动卸载至 `log/blobs/`）。执行 `/fork` 或 `better fork` 可从当前节点或历史 `--seq` 节点派生完全独立的新会话，且不修改工作区代码。 |
| **`@` 文件引用补全** | TUI 与 REPL 均支持在输入框中通过 `@` 非阻塞补全当前工作区文件，以及工作区外的相对路径（`@../`）、绝对路径（`@/`）、家目录路径（`@~/`）和带空格的引号路径（`@"..."`）。 |
| **声明式 Harness 与自演化** | 通过 `.better/harness` 或 `~/.better/harness` 目录树声明系统提示词、技能、策略、Hooks 与 `/undo` 撤销保护；支持 `better harness extract` 从排障轨迹提炼技能草稿，以及 `better evolve` 隔离试跑与盲选演化。 |
| **多模型适配与按需 MCP** | 原生支持 OpenAI Chat / Responses、Anthropic Claude、Gemini 及兼容接口（DeepSeek、OpenRouter、Kimi、智谱、通义千问等）。MCP 工具仅通过 `better mcp` 按需调用，不常驻污染模型工具 Schema。 |

---

<p align="center" id="架构设计">
  <img src="./assets/readme/section-arch.svg" width="100%" alt="02 架构设计：十 Crate 分层与只追加轨迹">
</p>

<p align="center">
  <img src="./assets/readme/architecture.svg" width="100%" alt="Better 十个 Crate 三层架构图">
</p>

### 关键架构决策

- **前后端解耦**：多回合编排、子智能体生命周期、Goal/Loop 定时调度与完成提醒均驻留在核心层。TUI、Inline REPL 与 `--stdio-protocol` 仅负责发送指令与消费事件流，切换前端形态不丢失核心能力。
- **只追加轨迹与安全分叉**：会话历史以只追加日志 `log/journal.jsonl`（大负载自动卸载至 `log/blobs/`）持久化，支持按序列号 `--seq` 确定性重建状态。`/fork` 仅复制会话状态，不修改工作区文件。
- **零 `unsafe` 安全基线**：工作区统一启用 `unsafe_code = "deny"` 与 `clippy::all = "warn"`，通过 Rust 编译期检查约束内存与并发安全。

<details>
<summary>查看全部 10 个 Workspace Crate 职责明细</summary>

| Crate | 职责 |
| :--- | :--- |
| `better-protocol` | 强类型 `AgentEvent`、`ClientCommand`、只追加轨迹 `TrajectoryRecord` Schema 与协议版本号。 |
| `better-providers` | 统一流式 LLM 适配器（OpenAI Chat/Responses、Anthropic、Gemini）、重试与成本计量。 |
| `better-harness` | 声明式 Harness 目录解析、静态校验（`SurfaceSpec`）、Hooks 执行、权限沙箱与 `/undo` 备份。 |
| `better-core` | `AgentEngine` 单回合执行器、自动上下文压缩、`TrajectoryWriter` 与状态重建。 |
| `better-session` | 会话目录持久化、`fork_session` 独立分叉、脱敏导出、`@` 路径补全引擎、凭证与 MCP 客户端。 |
| `better-team` | 多会话运行时、Subagent 派发与 Git Worktree 隔离、Goal/Loop、完成通知状态机与本地 IPC。 |
| `better-evolve` | 基于只追加轨迹的失败恢复检测、技能草稿提炼与多轮盲选演化引擎。 |
| `better-ui` | TUI 与 REPL 共享的 Markdown 渲染、语法高亮、通用 `KeymapTrie` 与布局组件。 |
| `better-tui` | Ratatui 全屏工作台、Lunar Surface 主题、`<leader>` 快捷键提示与 `vt100` 浮动 PTY。 |
| `better-cli` | 主可执行入口 `better`，整合 TUI 启动、Inline REPL、Headless JSONL 及全部管理子命令。 |

</details>

---

<p align="center" id="快速开始">
  <img src="./assets/readme/section-start.svg" width="100%" alt="03 快速开始：构建、配置与命令速查">
</p>

### 环境要求

- **Rust 工具链**：`rustc >= 1.89`
- **操作系统**：macOS 或 Linux（PTY 终端与 Unix Socket IPC 原生支持）

### 编译与安装

```bash
git clone https://github.com/Blameying/Better.git
cd Better
cargo install --path crates/better-cli
```

若仅需本地构建运行：

```bash
cargo build --release -p better-cli
./target/release/better --version
```

### 配置模型提供商

使用交互式向导配置模型与 API Key（凭证保存在 `~/.better/auth.json`）：

```bash
# 打开交互式 Provider 配置界面
better provider

# 或为指定预设保存密钥并设为默认（支持 deepseek, openai, anthropic, openrouter, gemini, kimi, zhipu, qwen）
better login deepseek --use

# 查看当前端点支持的模型列表
better models
```

> [!TIP]
> 也可以直接通过环境变量传入密钥（如 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`），或启动时用 `--provider`、`--model`、`--api-base`、`--api-key-env` 临时覆盖。

---

## 常用命令与模式

### 1. 启动工作台与交互会话

```bash
# 启动全屏分屏 TUI 工作台（推荐日常开发）
better tui

# 启动轻量 Inline REPL
better

# 继续当前工作目录最近一次会话
better tui -c
better -c

# 恢复指定会话（支持 ID 前缀匹配）
better tui --session 20261210-114200
```

### 2. Headless 单次执行与协议服务

```bash
# 单次无头执行：日志输出到 stderr，最终回复输出到 stdout
better -p "检查 src/auth/token.rs 中的刷新令牌并发逻辑并补充单元测试"

# 输出结构化 JSONL 事件流（适合 CI 或外部编排系统集成）
better -p "总结本次变更风险" --json

# 启动纯 stdin/stdout JSONL 协议服务
better --stdio-protocol
```

### 3. 会话分叉、导出与管理

```bash
# 列出历史会话（支持按工作目录过滤与 JSON 输出）
better sessions --limit 20

# 从最近一次会话的当前安全节点派生独立新会话（不修改工作区文件）
better fork --name "redis-token-store"

# 从指定历史轨迹事件序列号 --seq 分叉，并切换新会话模型
better fork 20261210-114200 --seq 18 --name "alt-plan" --model deepseek-reasoner

# 脱敏导出会话为 Markdown、HTML 或标准证据包（bundle）
better export -c --format md -o session.md
better export -c --format bundle -o ./evidence_bundle
```

> [!NOTE]
> 在 TUI 或 REPL 对话中也可以直接输入 `/fork [新名称]`，基于当前会话的实时状态立即创建分支会话。

### 4. Harness、自演化、协作与 MCP

```bash
# 初始化并校验声明式 Harness 目录树
better harness init --examples
better harness validate
better harness show --rendered

# 从历史会话的失败恢复片段提炼可复用技能草稿
better harness extract -c --target project

# 在隔离环境中运行受控自演化与盲选评估
better evolve --task "修复重试退避抖动并补充边界测试" --mode agg --branches 2 --max-total-cost 1.5

# 按需查询与调用 MCP 工具（不注入常驻系统 Prompt）
better mcp list
better mcp tools <server>

# 团队协作：共享任务板、文件邮箱与本地 Peer IPC
better task list
better msg inbox
better peer list
```

---

## 快捷键速查

以下为 `better tui` 中的高频操作，完整键位可在 Normal 模式下按 `?` 或 `<leader>` 查看：

| 按键 | 模式 | 说明 |
| :--- | :--- | :--- |
| `i` / `Esc` | Normal / Insert | 进入输入模式 / 返回 Normal 模式 |
| `<leader>`（`Space`） | Normal | 唤起分级 `which-key` 快捷键菜单（`s` 会话、`w` 窗口、`v` 视图、`a` 提醒） |
| `<leader> e` / `Ctrl+B` | Normal / 全局 | 展开或折叠左侧会话与子智能体树 |
| `<leader> w v` / `<leader> w s` | Normal | 并排分屏 / 上下分屏查看 Lead 与 Subagent |
| `<leader> s n` / `<leader> s r` | Normal | 新建会话 / 重命名当前会话 |
| `<leader> a j` / `N` | Normal | 跳转至下一个已完成且待查看的会话提醒 |
| `Ctrl+\` | 全局 | 呼出或隐藏浮动交互式 PTY 终端（`Alt+T` 新标签，`Alt+[/]` 切标签） |
| `@` | Insert | 触发工作区与外部目录非阻塞文件路径补全 |
| `/fork` / `/undo` / `/compact` | Insert | 分叉当前会话 / 撤销工具修改 / 手动压缩上下文 |

---

## 配置路径与测试

### 默认配置与数据目录

Better 默认将全局配置、凭证、会话轨迹与团队状态存放在 `~/.better/`（可通过 `BETTER_HOME` 覆盖）：

```text
~/.better/
├── auth.json              # 模型 API 凭证（0600 权限）
├── settings.json          # 默认模型、提供商与偏好设置
├── ui.toml                # 声明式 UI 主题与布局配置（better ui init 生成）
├── harness/               # 用户级默认 Harness（项目级 .better/harness 优先）
├── library/<domain>/      # 自演化经验库与组合依赖图
├── sessions/<session_id>/ # 会话目录（含 log/journal.jsonl、log/blobs/、transcript.json）
└── teams/<team>/          # 共享 DAG 任务板与团队邮箱
```

> [!IMPORTANT]
> 执行 `better ui init` 会在 `~/.better/ui.toml` 生成完整的声明式外观模板，可用于自定义状态栏、面板配色与渲染选项，无需重新编译二进制。

### 本地校验与测试

```bash
# 静态检查（零警告门禁）
cargo clippy --workspace --all-targets -- -D warnings

# 运行全部工作区单元测试与集成测试
cargo test --workspace
```
