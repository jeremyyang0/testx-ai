//! 纯 Markdown 技能目录、内置 `testx-business-workflow` 种子与安全 ZIP 上传解析（零脚本执行）。

use chrono::Utc;
use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Read};
use std::sync::Arc;
use zip::ZipArchive;

use crate::domain::SkillRecord;
use crate::store::AiStore;

const MAX_ZIP_BYTES: usize = 5 * 1024 * 1024;
const MAX_SKILL_FILES: usize = 32;
const MAX_SINGLE_MD_BYTES: usize = 256 * 1024;

pub async fn ensure_builtin_skills(store: &Arc<dyn AiStore>) {
    let existing = store.list_global_skills().await.unwrap_or_default();

    // 1) 内置核心业务与排障导航技能：testx-business-workflow
    let prev = existing
        .iter()
        .find(|s| s.slug == "testx-business-workflow");
    if prev.is_none_or(|s| s.is_builtin) {
        let mut files = BTreeMap::new();
        files.insert(
            "references/machine-diagnostics.md".to_string(),
            BUILTIN_REF_MACHINE_DIAG.to_string(),
        );
        files.insert(
            "references/execution-and-triage.md".to_string(),
            BUILTIN_REF_EXECUTION.to_string(),
        );
        files.insert(
            "references/analytics-and-approvals.md".to_string(),
            BUILTIN_REF_ANALYTICS.to_string(),
        );
        files.insert(
            "references/knowledge-base.md".to_string(),
            BUILTIN_REF_KNOWLEDGE.to_string(),
        );

        let rec = SkillRecord {
            id: prev
                .map(|s| s.id.clone())
                .unwrap_or_else(|| "builtin-testx-business-workflow".to_string()),
            user_id: None,
            slug: "testx-business-workflow".to_string(),
            name: "TestX 业务流程与机器排障导航".to_string(),
            description: "TestX NG 自动化测试平台核心业务规范：能力发现三步法、同构批量/异构组合单卡治理、测试机只读诊断与高危写入/Shell审批、超融合算力口径、失败归因闭环与多维语义分析。".to_string(),
            content: BUILTIN_SKILL_MD.to_string(),
            files,
            is_builtin: true,
            is_enabled: prev.map(|s| s.is_enabled).unwrap_or(true),
            scope: "global".to_string(),
            created_at: prev.map(|s| s.created_at).unwrap_or_else(Utc::now),
            updated_at: Utc::now(),
        };
        let _ = store.upsert_global_skill(rec).await;
    }

    // 2) 内置用例现场恢复与断点单步排障技能：case-live-debugging
    let prev_dbg = existing.iter().find(|s| s.slug == "case-live-debugging");
    if prev_dbg.is_none_or(|s| s.is_builtin) {
        let mut dbg_files = BTreeMap::new();
        dbg_files.insert(
            "references/breakpoint-and-state-restore.md".to_string(),
            BUILTIN_CASE_DEBUG_REF_BREAKPOINT.to_string(),
        );
        dbg_files.insert(
            "references/debug-print-instrumentation.md".to_string(),
            BUILTIN_CASE_DEBUG_REF_PRINT.to_string(),
        );

        let rec_dbg = SkillRecord {
            id: prev_dbg
                .map(|s| s.id.clone())
                .unwrap_or_else(|| "builtin-case-live-debugging".to_string()),
            user_id: None,
            slug: "case-live-debugging".to_string(),
            name: "用例现场恢复与断点单步排障".to_string(),
            description: "像资深测试工程师一样排查自动化用例失败：先通过驱动框架运行到报错语句的前一句停住（恢复真实运行现场），结合交互断点（pdb/breakpoint）、临时 debug 打印与截屏观察变量/界面/接口现场，再单步执行报错语句直击根因，排查完毕清理临时调试代码并释放排障机占用。".to_string(),
            content: BUILTIN_CASE_DEBUG_SKILL_MD.to_string(),
            files: dbg_files,
            is_builtin: true,
            is_enabled: prev_dbg.map(|s| s.is_enabled).unwrap_or(true),
            scope: "global".to_string(),
            created_at: prev_dbg.map(|s| s.created_at).unwrap_or_else(Utc::now),
            updated_at: Utc::now(),
        };
        let _ = store.upsert_global_skill(rec_dbg).await;
    }
}

/// 列出某用户当前可见且启用的有效技能列表（合并全局技能 + 个人技能，并扣除用户关闭项）。
pub async fn resolve_active_skills(
    store: &Arc<dyn AiStore>,
    user_id: &str,
    allow_user_skills: bool,
) -> Vec<SkillRecord> {
    let prefs = store.get_user_prefs(user_id).await.unwrap_or_default();
    let disabled: HashSet<&str> = prefs.disabled_skill_ids.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    for s in store.list_global_skills().await.unwrap_or_default() {
        if s.is_enabled && !disabled.contains(s.id.as_str()) {
            out.push(s);
        }
    }
    if allow_user_skills {
        for s in store.list_user_skills(user_id).await.unwrap_or_default() {
            if s.is_enabled && !disabled.contains(s.id.as_str()) {
                out.push(s);
            }
        }
    }
    out
}

/// 为 System Prompt 生成 Level 1 轻量技能目录（仅注入名称与简介，正文按需经 `load_skill` 读取）。
pub fn render_skills_index(skills: &[SkillRecord]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut buf = String::from(
        "\n## 可用技能目录（按需调用 `load_skill` 加载全文或参考文档）\n\
         规则：当用户在消息中显式使用 `/<slug>` 触发指令（例如 `/testx-business-workflow`），或当前问题明显匹配某个技能时，必须先调用 `load_skill` 加载对应技能规范后再继续执行。\n",
    );
    for s in skills {
        buf.push_str(&format!(
            "- `{}` ({}): {}\n",
            s.slug,
            s.name,
            s.description.trim()
        ));
    }
    buf
}

/// 解析用户上传的纯 Markdown 技能压缩包（仅提取 `.md`/`.txt` 文档，自动拦截可执行脚本与路径穿越）。
pub fn parse_skill_zip(bytes: &[u8]) -> Result<(String, String, String, String, BTreeMap<String, String>), String> {
    if bytes.is_empty() || bytes.len() > MAX_ZIP_BYTES {
        return Err(format!("技能压缩包大小需在 1B..={MAX_ZIP_BYTES}B 之间"));
    }
    let reader = Cursor::new(bytes);
    let mut archive = ZipArchive::new(reader).map_err(|e| format!("无效的 ZIP 压缩包: {e}"))?;
    if archive.len() > MAX_SKILL_FILES * 2 {
        return Err(format!("压缩包内文件过多（最多 {MAX_SKILL_FILES} 个文档）"));
    }

    let mut raw_docs: BTreeMap<String, String> = BTreeMap::new();
    for i in 0..archive.len() {
        let mut file = archive.by_index(i).map_err(|e| format!("读取压缩项失败: {e}"))?;
        if file.is_dir() {
            continue;
        }
        let name = file.name().replace('\\', "/");
        if name.starts_with('/') || name.contains("..") || name.contains("__MACOSX/") {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if !(lower.ends_with(".md") || lower.ends_with(".txt")) {
            continue;
        }
        if raw_docs.len() >= MAX_SKILL_FILES {
            break;
        }
        let mut content = String::new();
        let mut limited = (&mut file).take((MAX_SINGLE_MD_BYTES + 1) as u64);
        limited
            .read_to_string(&mut content)
            .map_err(|_| format!("文件 `{name}` 不是合法 UTF-8 文本"))?;
        if content.len() > MAX_SINGLE_MD_BYTES {
            return Err(format!("文档 `{name}` 超过单文件 256KiB 限制"));
        }
        raw_docs.insert(name, content);
    }

    // 剥离共同的顶层根目录（例如 `my-skill/SKILL.md` -> `SKILL.md`）
    let strip_prefix = {
        let first_segments: HashSet<&str> = raw_docs
            .keys()
            .filter_map(|k| k.split_once('/').map(|(p, _)| p))
            .collect();
        if first_segments.len() == 1 && raw_docs.keys().all(|k| k.contains('/')) {
            first_segments.into_iter().next().map(|s| format!("{s}/"))
        } else {
            None
        }
    };

    let mut docs: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in raw_docs {
        let norm = match &strip_prefix {
            Some(pref) => k.strip_prefix(pref).unwrap_or(&k).to_string(),
            None => k,
        };
        docs.insert(norm, v);
    }

    let skill_key = docs
        .keys()
        .find(|k| k.eq_ignore_ascii_case("SKILL.md"))
        .cloned()
        .ok_or_else(|| "技能包根目录下缺少 `SKILL.md`".to_string())?;
    let skill_md = docs.remove(&skill_key).unwrap_or_default();
    let (fm_name, fm_desc, body) = parse_frontmatter(&skill_md);
    let slug = sanitize_slug(if !fm_name.is_empty() {
        &fm_name
    } else {
        "custom-skill"
    });
    let name = if fm_name.is_empty() {
        slug.clone()
    } else {
        fm_name
    };
    let desc = if fm_desc.is_empty() {
        body.lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("自定义 Markdown 技能")
            .trim_start_matches('#')
            .trim()
            .chars()
            .take(160)
            .collect()
    } else {
        fm_desc
    };

    Ok((slug, name, desc, body, docs))
}

fn parse_frontmatter(md: &str) -> (String, String, String) {
    let trimmed = md.trim_start_matches('\u{feff}');
    if let Some(rest) = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n")) {
        if let Some(end) = rest.find("\n---") {
            let fm = &rest[..end];
            let body = rest[end + 4..].trim_start_matches(['\r', '\n']).to_string();
            let mut name = String::new();
            let mut desc = String::new();
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().trim_matches(['"', '\'']).to_string();
                    if key == "name" {
                        name = val;
                    } else if key == "description" {
                        desc = val;
                    }
                }
            }
            return (name, desc, body);
        }
    }
    (String::new(), String::new(), trimmed.to_string())
}

pub fn sanitize_slug(raw: &str) -> String {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = s.trim_matches('-').to_string();
    if trimmed.is_empty() {
        format!("skill-{}", &uuid::Uuid::new_v4().to_string()[..8])
    } else {
        trimmed.chars().take(80).collect()
    }
}

const BUILTIN_SKILL_MD: &str = r#"# TestX NG 业务流程与排障导航

本技能为 Level 2 导航入口。处理具体排查或统计前，可按需调用 `load_skill` 加载对应 `references/*.md`：

| 场景 | 加载指令 |
|---|---|
| 失败用例现场恢复、断点单步与临时 debug 打印排障（强烈推荐） | `load_skill(slug="case-live-debugging")` |
| 测试机实时排障（目录浏览、读日志、截屏、修改配置、远程 Shell） | `load_skill(slug="testx-business-workflow", file="references/machine-diagnostics.md")` |
| 发起/重跑/取消任务、分布式调度排查、失败归因闭环 | `load_skill(slug="testx-business-workflow", file="references/execution-and-triage.md")` |
| 语义统计分析报表与单卡/批量/组合审批规范 | `load_skill(slug="testx-business-workflow", file="references/analytics-and-approvals.md")` |
| 知识库检索、证据引用与插图查证规范 | `load_skill(slug="testx-business-workflow", file="references/knowledge-base.md")` |

## 全局铁律
1. **先查后写**：执行任何业务动作前先用 `capability_search` → `capability_describe` → `capability_invoke`。
2. **读写审批分级**：
   - 只读诊断（`machine.file_list`、`machine.file_glob`、`machine.file_grep`、`machine.file_read`、`machine.screenshot`、`machine.terminal_list`、`machine.terminal_read`、`machine.diagnostic_status`、`execution.*`、`framework.*`、`analytics.*`）与 `create_downloadable_file` 始终免审批直接执行；
   - 在 `Request Review` 模式下，写入与排障机/终端/Shell 命令（`machine.diagnostic_acquire`、`machine.diagnostic_release`、`machine.terminal_open`、`machine.terminal_exec`、`machine.terminal_send`、`machine.terminal_close`、`machine.exec`、`machine.file_write`、`machine.file_edit`、`execution.create` 等）调用 `capability_invoke` 后仅生成**审批卡片**，在用户点击确认前严禁声称已完成；
   - 在 `Bypass` 模式下，写入与排障机/终端/Shell 命令调用 `capability_invoke` 会**不生成审批卡片、直接作为工具执行并返回真实结果**。
3. **高频状态与安全口径**：
   - `tasks.status = 'completed'` 仅代表执行结束，不等于全部通过，必须核对 `failed_cases` / `error_cases`；
   - 超融合托管测试机 `hci_power_state = 'stopped'` 且 `agent_status = 'offline'` 属于正常按需休眠态，并非故障；
   - **禁止擅自重跑整任务**：除非用户明确要求，分析/排查任务时严禁调用 `execution.retry(mode="full")`（或不传 `mode` 默认整任务重跑）、`template.run`、`execution.create` 重跑整个任务；
   - **复杂任务善用 `subagent`**：多机并发排障、多类失败分头分析、海量日志检索等复杂任务可直接调用 `subagent`（支持并发）分担上下文与执行步骤；
   - 收到 `<testx-page-context>` 时直接沿用上下文中的实体 ID（`task_id`/`machine_code`/`project_id`）展开排查，无需反问。
"#;

const BUILTIN_REF_MACHINE_DIAG: &str = r#"# 测试机远程排障手册（PZAgent 直连能力）

## 推荐排障顺序（只读优先 → 最小写入）
1. 先调用 `machine.get` 确认目标测试机 `agent_status == 'online'` 及 `execution_status`（若为 `busy`，写操作和命令执行会触发忙碌提醒）。
2. **定位文件**：已知大致目录用 `machine.file_list`；需在深层目录中找特定日志/报告时直接用 `machine.file_glob`（如 `pattern="**/*.log"`，按最新修改优先返回）；
3. **检索与读日志/配置**：先用 `machine.file_grep` 在文件或目录中按关键词/正则定位报错行号与上下文，再按需用 `machine.file_read`（大日志文件传 `tail_lines=200` 或按命中行号 `offset_line`/`limit_lines` 精读），避免拉取整份大日志撑爆上下文；
4. **界面现场排查**：桌面 UI 卡死或疑似弹窗阻塞时，直接调用 `machine.screenshot` 采集当前屏幕截图并结合视觉分析；
5. **修复与交互终端验证**：
   - 局部改配置优先用 `machine.file_edit`（系统会自动先跑 `dry_run` 生成差异 Diff 展现在审批卡片上）；
   - 新建/整文件覆盖用 `machine.file_write`；
   - **持久化交互终端（推荐，体验等同直接在机器上操作终端）**：
     - 先用 `machine.terminal_open(machine_code, shell?, cwd?)` 启动常驻伪终端（Windows ConPTY / Win7 兼容 Pipe / Linux POSIX PTY），拿到 `session_id`；**排查任务时 `cwd` 请直接传 `execution_pipeline.effective_cwd_relative` 进入任务对应项目目录**（若新克隆机尚无项目代码，先在根目录 `git clone` 并切分支后再 `cd` 进入项目目录）；
     - 用 `machine.terminal_exec(machine_code, session_id, command, timeout_seconds?)` 连续执行命令——完整保留 `cd`、环境变量、`venv`/`conda activate` 与真 TTY 行为，并自动剥离 ANSI 转义返回退出码和最新 `cwd`；**执行复现前，先通读 `execution_pipeline.setup` 理解任务前置做了哪些环境 setup 动作，先检查机器现场是否已具备对应环境/产物，缺什么再按 setup 补齐、已存在则复用或激活**；
     - 若命令超时未结束（仍在跑长任务或等待 `[y/N]` / REPL 交互输入），**会话不会终止**：可用 `machine.terminal_send` 发送交互文本（配合 `append_newline=true`）或 `signal="ctrl_c"` 中断，或用免审批的 `machine.terminal_read(cursor=next_cursor)` 增量拉取输出；
     - 可随时用免审批的 `machine.terminal_list` 查看当前活跃会话，排查结束后请调用 `machine.terminal_close` 回收终端与子进程树；
   - 单次无状态短命令（或旧版 PZAgent 提示暂不支持托管终端时）可回退使用 `machine.exec`。
"#;

const BUILTIN_REF_EXECUTION: &str = r#"# 测试执行与失败归因闭环

1. 排查失败任务时按以下顺序取证（**务必先理解任务的完整运行方式**）：
   - `execution.get(task_id)` 查看总体状态、失败数、报告链接，以及该任务关联的：
     - **`execution_pipeline`（最核心，默认始终完整返回）**：包含驱动框架 `driver_framework`、项目仓库与分支 `repository`/`branch`、项目相对工作目录 `effective_cwd_relative`、合并后的任务前脚本 `setup`（`shell`/`command`/`env`，含所有前置环境准备动作）及 `template_pre_clone`、驱动命令 `run.command_by_os`、框架 CLI 筛选参数列表 `run.framework_params`、`run.task_params`、`run.retry_config`、`stages` 执行顺序与 `strict_rules` 红线；
     - `project`（项目仓库、绑定机器、`workspace_subdir`）、`allocations`（实际执行机器与在线状态）、`machine_templates`（对应超融合机器模板与克隆机）、`framework_execution`（详细框架配方）；如需查其他框架可调 `framework.get(name, project_id)`。
   - 若失败用例数量较多，先用 `analytics_query(dataset="task_cases", filters=[{"member":"task_id","operator":"equals","values":[task_id]},{"member":"status","operator":"in","values":["failed","error"]}], dimensions=["error_type","machine_code"], measures=["count"])` 聚合定位高频报错类别与问题机器，再按需用 `execution.cases(task_id, status="failed", machine_code=..., case_key=...)` 分页抽样查看具体报错；
   - `execution.logs(task_id, machine_code=..., keyword=...)` 优先带 `keyword` / `is_regex` 精准检索报错行与上下文，或无 `keyword` 时查看尾部日志；
   - 若工具输出超长自动落盘为 `attachment_id`，优先用 `query_attachment_json`（JSON 过滤/分组/抽字段）或 `grep_attachment` 检索，历史附件可用 `list_attachments` 找回；
   - 必要时联动 `machine.file_glob` / `machine.file_grep` / `machine.file_read` / `machine.screenshot` 查看测试机现场。
2. **排障机占用、温热复用、释放占用规范 + 项目目录与前置环境 setup 核查 + 驱动框架复现规范（严禁回退为 `pytest`）**：
   - **获取并占用排障机**：不要直接对正在调度池中的机器下手，统一先调用 `machine.diagnostic_acquire(task_id=...)`（必要时可传 `machine_code` / `vm_template_id` / `ttl_minutes`）：
     - 优先复用原任务可用机器，或复用已释放占用、正处于回收倒计时中的同模板温热排障克隆机（复用后自动绑定本 AI 会话占用并取消其回收倒计时）；
     - 若原机器已销毁/离线、忙碌或正被另一 AI 会话占用，会自动按任务/任务模板对应的超融合模板机克隆 1 台排障机（**不受模板最大克隆数上限影响，仍严格受超融合资源墙影响**，上线自动进维护模式并归属本 AI 会话占用；占用期间不触发销毁倒计时；若还在克隆中可用 `machine.diagnostic_status(operation_id=...)` 轮询）；
   - **进入任务对应项目目录**：先核对 `execution_pipeline.effective_cwd_relative`（对应测试机 PZAgent workspace 下的 `<workspace_subdir>/<framework_workdir>`）：
     - 若原机器已存在该项目目录，直接 `machine.terminal_open(machine_code, shell=..., cwd=effective_cwd_relative)` 进入；
     - 若新克隆的排障机上尚无 `<workspace_subdir>`，先打开终端在 workspace 根目录执行 `git clone <repository> <workspace_subdir>` 并 `git checkout <branch>`，再 `cd` 进入 `effective_cwd_relative`；严禁在 workspace 根目录或临时目录直接跑用例；
   - **先理解任务前置 setup 动作，先检查现场有没有、再动手**：在项目目录的持久化交互终端中，通读 `execution_pipeline.setup`（及 `template_pre_clone`）明确前置做了哪些环境准备（不限于虚拟环境，可能包括虚拟环境/工具链、依赖安装、配置生成、环境变量、本地服务、测试数据等）；**先逐项检查排障机现场是否已具备**：缺什么就按 `setup` 补齐执行，已存在则直接复用并在当前终端会话中激活/加载，确认驱动命令（如 `markrunner`）与所需环境已就绪；
   - **严格使用任务驱动框架 + 像人一样恢复现场断点排障**：
     - 排查具体用例失败时，务必先调用 `load_skill(slug="case-live-debugging")` 按「先运行到报错前一句停住（恢复现场）→ 检查变量/截屏/临时 debug 打印 → 再执行报错语句观察真实失效瞬间 → 清理临时调试代码」的工程师排障方法定位根因，切忌仅凭堆栈盲猜；
     - 必须严格基于 `execution_pipeline.run.command_by_os[].run_command`（配合对应的 `run_shell`、`env`/`run_env` 与 `run.task_params`），并结合 `run.framework_params`（如 `-p`/`-k`/`-m` 等）或 `run.retry_config.target_param` 定向筛选单条 `case_key` 执行（单机复现可去除平台分布式专用参数如 `--testx-allure-shard`；不确定参数时可执行 `<driver> run --help` 核对）；
     - **红线**：当 `execution_pipeline.driver_framework` 不是 `pytest`（例如 `markrunner`）时，**严禁改用 `pytest` / `python -m pytest` / `unittest` 替代驱动框架执行用例**！若驱动命令报错或找不到，请排查前置 `setup` 环境准备、依赖/PATH 与工作目录，绝不要降级到 `pytest`；
   - **排查完成后仅释放本 AI 会话的占用（无需 AI 主动销毁克隆机）**：排查完毕请清理临时调试代码并调用 `machine.diagnostic_release(machine_code=...)` 释放当前 AI 会话对该机器的占用——**若是克隆机，平台不会立即销毁，而是从释放占用时刻起开始回收倒计时**（默认 60 分钟，期间可供下一个 AI 会话温热复用；到期若未被其他 AI 会话占用将由平台自动销毁）；若是常驻机，则自动退出维护模式恢复正常调度；
   - **交付可下载纯文本成果**：若生成了修复补丁（如 `git diff` 得到的 `.patch`）、失败用例汇总 `.csv`、排查报告 `.md` 或复现脚本，请调用 `create_downloadable_file(filename, content, description)` 在对话界面直接展示预览与一键下载卡片；
   - 若会话处于 `Bypass` 权限模式，排障机/终端/写命令都会直接作为工具执行并返回输出，无需审批卡片；处于 `Request Review` 模式时会弹出审批卡片等待用户确认；
   - **严禁在排查/分析任务时擅自重跑整个任务**：除非用户明确要求，禁止调用 `execution.retry(mode="full")`（或不传 `mode` 默认整任务重跑）、`template.run` 或新建全量任务 `execution.create`；单用例验证请走测试机交互终端或 `machine.exec` 定向执行。
3. **复杂失败任务的并行子 Agent 协作**：
   - 当失败用例跨多台机器、多种错误类型，或需同时核查日志、代码与知识库时，可并行调用多个 `subagent` 工具（如日志分析子 Agent + 知识库查证子 Agent + Bypass 下单用例复现子 Agent），子 Agent 在独立上下文中完成后返回精炼结论，由主 Agent 统一归因汇总。
4. 归因结论明确后，可调用 `execution.failure_handle` 提交归因；**仅当用户明确要求重跑时**才调用 `execution.retry`（优先按 `mode="selected"` 或 `mode="failed"` 缩小范围，除非用户明确指定整任务重跑）。
"#;

const BUILTIN_REF_ANALYTICS: &str = r#"# 语义分析与单卡批量/组合审批规范

## 一、多维语义分析
1. 查询统计报表、全局机器分布、大批量失败用例归类或趋势排行前，务必优先调用 `analytics_meta` + `analytics_query`（数据库侧聚合），不要用 `machine.list` / `failure.list` / 反复翻页 `execution.cases` 拉全量明细做手工统计。
2. `analytics_query` 默认 `show_to_user=false`，仅返回聚合数据用于分析、不在聊天区渲染图表；只有当用户明确要求展示图表、趋势图或可视化报表时，才传 `show_to_user=true` 在工作台渲染交互式 `DataViewCard`（折线图/柱状图/表格 + CSV 导出）。

## 二、批量与组合操作单卡治理（严禁循环刷屏）
当用户一次要求处理多个对象或组合执行多个动作时，严格遵循以下优先级（由高到低）：

| 优先级 | 场景 | 正确做法 |
|---|---|---|
| 1 | 平台已有原生批量能力 | 优先直接调用原生批量命令 |
| 2 | 同构批量（对多个对象重复执行同一个 `batchable=true` 写能力，如 `project.update`、`machine.update`、`execution.cancel`、`execution.retry`、`template.run`） | 一次调用 `capability_invoke`，传 `command_id` + `items`（最多 50 项）；所有对象共用的修改字段放 `values`（未修改字段自动保留各对象原值，不会相互覆盖），各对象独有覆写放各自 item 中，合并为 **1 张批量审批卡片** |
| 3 | 异构组合（一次组合多个不同 `batchable=true` 写能力，且步骤间无前置新建 ID 依赖） | 一次调用 `capability_invoke`，只传 `steps: [{ command_id, values }, ...]`（最多 20 步，不要传 `command_id`、`values`、`items`），合并为 **1 张组合审批卡片** |
| 4 | 例外（不可批量，仍单独调用） | 仅当目标能力在 `capability_describe` 中声明 `batchable=false`（如 `project.delete`、`machine.exec`、`machine.file_write`、`machine.file_edit`），或后一步依赖前一步新建返回的 ID 时，才单独调用 |

补充：
- 只读能力也支持 `items`（同构批量查多对象）与 `steps`（异构多步只读组合），免审批直接返回聚合结果。
- `capability_invoke` 写操作在 `Request Review` 模式下只生成草稿卡片，确认前绝不声称已执行；若批量执行出现部分失败，用户可在卡片内点击「仅对失败项重新生成草稿」继续处理。
"#;

const BUILTIN_REF_KNOWLEDGE: &str = r#"# 知识库检索、证据引用与治理规范

## 一、四步渐进式知识检索（直连工具，零嵌套代理）
1. **范围优先与选源**：
   - 若用户消息携带 `<testx-knowledge-scope>`（来自前端 `@` 选择），必须将其中的 `space_ids` / `kb_ids` / `doc_ids` 原样传入 `knowledge_search`（或针对单个指定 `doc_id` 直接调用 `knowledge_read_document`），绝不越权或越界搜索；
   - 未指定范围且存在多个知识库时，优先根据系统提示词中的知识库目录名称/简介选取匹配 `kb_ids` 检索；不清楚文档分布时先调 `knowledge_catalog`。
2. **检索词与模式策略**：
   - 默认调用 `knowledge_search(mode="hybrid")`（pgvector 语义 + Tantivy 中文 BM25 + RRF + Rerank）；
   - 排查精确术语、错误码、报错原文、编号、配置键或函数名时，改用 `mode="keyword"`；概念性/语义改写问题可用 `mode="semantic"`；
   - `hybrid` 和 `semantic` 模式下将 `query` 写成**完整自然语言问句**而非零散关键词列表；首轮结果不理想时改写问句或切 `keyword` 重试，复杂问题拆分子查询，证据充分后及时停止。
3. **渐进精读与看图**：
   - 命中片段截断，或需核对完整表格、数字、代码配置与前后章节时，调用 `knowledge_read_document(doc_id, around_chunk=<chunk_index>, context=2)` 读取相邻上下文（或 `start_chunk`/`limit` 顺序分页）；已完整返回的内容不必重复读取；
   - 涉及精确引文、数字、金额、日期或代码时必须核对原文分块，不要只依赖摘要或元数据；
   - 片段提示含内嵌图片（`asset_ids`）且文字不足以确认视觉细节时，调用 `knowledge_read_image(doc_id, asset_index)` 直接查看原图。
4. **忠实证据与强制引用**：
   - 严格依据检索到的原文回答，清晰区分原文事实与推断；若多来源冲突则对比来源/时间并说明分歧；资料不足时明确指出缺失与下一步建议，切勿把「未检索到」当成「不存在」的证明；
   - 引用知识库结论时，在句末原样保留工具返回的 `[文件名](#evidence:REF)` 链接，严禁修改、合并或凭空编造 REF。

## 二、知识库治理操作
- 创建/修改/删除知识空间与知识库、更新成员权限、重建索引、重解析/停止/移动/删除文档均可通过 `capability_search(domain="knowledge")` 发现对应的 `knowledge.*` 命令并经审批卡片安全执行。
"#;

const BUILTIN_CASE_DEBUG_SKILL_MD: &str = r#"# 用例现场恢复与断点单步排障指南（Human-Style Live Debugging）

本技能指导你像经验丰富的测试开发工程师一样排查自动化用例失败，**拒绝仅凭堆栈文本盲猜，也拒绝盲目反复全量重跑**。核心思想只有一句话：

> **先把代码运行到报错语句的前一句停住（完整恢复真实运行现场）→ 观察当前变量、界面/窗口、数据与上下文 → 再执行报错的那一句亲眼看到失败瞬间 → 必要时临时加 debug 打印验证假设 → 最后清理临时调试代码。**

按需加载参考手册获取完整实战命令与模板：
- 交互终端断点停住 & 恢复现场实战：`load_skill(slug="case-live-debugging", file="references/breakpoint-and-state-restore.md")`
- 临时 debug 打印插桩、绕过捕获与干净还原：`load_skill(slug="case-live-debugging", file="references/debug-print-instrumentation.md")`

---

## 标准六步排障法

### 第 1 步：读懂任务运行方式与报错精确定位
1. 调用 `execution.get(task_id)` 完整阅读 `execution_pipeline`（驱动框架 `driver_framework`、项目目录 `effective_cwd_relative`、前置 `setup`、运行命令 `run.command_by_os` 与 `run.framework_params`）。
2. 调用 `execution.cases` / `execution.logs` 拿到报错用例的 `case_key`、完整堆栈、**报错文件路径与精确行号 `L`**。
3. 获取排障机：`machine.diagnostic_acquire(task_id=...)`（占用本 AI 会话，若原机或温热克隆机可用则直接复用）。
4. 在对应项目目录 `effective_cwd_relative` 打开持久化交互终端（`machine.terminal_open`），先理解 `execution_pipeline.setup` 做了哪些环境动作并检查现场是否具备（缺则按 setup 补齐，有则复用/激活），再用 `git status` 记录代码基线（确保排查结束后能精确还原）。
5. 用 `machine.file_read` 精读报错文件 `L` 行上下 40~80 行以及相关封装函数/Fixture，明确：
   - **报错语句 `L`** 到底在操作什么（点击控件、查找元素、接口断言、状态轮询、文件解析等）；
   - **前一句 `L-1`** 执行完后，系统/界面/变量理论上应该处于什么状态。

### 第 2 步：运行到报错的前一句停住（恢复现场）
不要直接空看日志猜原因！让测试代码真实跑一遍前置步骤，**恰好停在 `L-1` 之后、`L` 执行之前**：
- **首选方式（交互断点停住）**：
  1. 用 `machine.file_edit` 在报错行 `L` 的**正上方**插入带 `[AI_DEBUG]` 标记的临时状态打印 + `breakpoint()`（或 `import pdb; pdb.set_trace()`）；
  2. 在持久化交互终端（`machine.terminal_exec`）用**任务绑定驱动框架**（例如 `markrunner run ... -k <case>`，严禁对非 pytest 框架降级用 `pytest`；若框架支持关闭 stdout/stdin 捕获如 `-s` / `--capture=no` 可一并带上）单跑这条用例；
  3. 命中断点后程序会停在 `(Pdb)` 提示符（此时 `machine.terminal_exec` 等待超时不会杀掉会话，进程完美保持在断点现场！）。
- **降级方式（框架捕获 stdin 无法交互停住时）**：
  - 改用 `references/debug-print-instrumentation.md` 中的**临时 debug 打印 + `sys.stderr`/专用日志文件 `_ai_debug_trace.log`（`flush=True`）+ `try/except` 包裹 `L` + UI 场景短暂停顿截屏**，同样把 `L` 执行前后的现场完整还原出来。

### 第 3 步：全面检查「报错前瞬间」的现场
程序停在 `L` 之前后，像人坐在测试机前一样检查所有关键证据：
- **变量与内存状态**：通过 `machine.terminal_send(append_newline=true)` 向 `(Pdb)` 发送 `l`、`w`、`p <var>`、`pp <obj>`、`p type(<x>), repr(<x>)`，核对入参、配置、接口返回、选择器字符串、句柄是否符合预期；
- **桌面/Web UI 界面现场**（UI/桌面客户端用例极关键）：立刻调用 `machine.screenshot` 拍一张**报错前瞬间**的真实屏幕截图，检查是否存在弹窗遮挡、页面未加载完、焦点丢失、按钮置灰、登录态失效或分辨率错位；
- **外部状态**：按需检查对应服务日志、临时文件或数据库状态。

### 第 4 步：执行报错的那一句，亲眼观察失效瞬间
现场核查清楚后，**正式执行报错语句 `L`**：
- 在 `(Pdb)` 中通过 `machine.terminal_send` 发送 `n`（单步执行 `L`）或 `s`（步入 `L` 调用的内部封装方法），或在执行 `L` 之前直接在 `(Pdb)` 里交互试探子表达式（例如单独验证某个 locator、查询某个控件列表、试跑一次请求）；
- 执行 `L` 触发异常或失败后，立刻观察实时异常堆栈、变量变化，UI 用例再补拍一张**报错后**的 `machine.screenshot` 对比前后差异；
- 若单次断点仍不足以看清深层逻辑，可在内部关键分支继续临时添加 `[AI_DEBUG]` 打印并重新复现，直到根因 100% 实锤。

### 第 5 步：验证假设与区分根因归属
- 明确结论属于哪一类：**产品代码缺陷 / 自动化用例脚本缺陷（定位器、等待时序、断言过严）/ 测试数据或环境前置问题**；
- 若属于用例脚本可修复问题，在清理调试代码后可做一次最小化验证（仍通过任务驱动框架单跑该用例），并通过 `create_downloadable_file` 交付干净的 `.patch` 修复补丁。

### 第 6 步：收尾还原与释放占用（缺一不可）
1. 退出断点（在终端发 `q` 或 `machine.terminal_send(signal="ctrl_c")`），必要时关闭终端 `machine.terminal_close`；
2. **彻底清除所有临时 `[AI_DEBUG]` 打印、断点与临时日志文件**（用 `git diff` / `git status` 确认无调试残留，除非用户明确要求保留修改）；
3. 调用 `machine.diagnostic_release(machine_code=...)` **仅释放当前 AI 会话对该机器的占用**（克隆机无需主动销毁，释放占用后由平台按回收倒计时自动管理）。
"#;

const BUILTIN_CASE_DEBUG_REF_BREAKPOINT: &str = r#"# 断点停住与现场恢复实战手册（持久化交互终端 PTY）

## 一、为什么必须停在报错前一句？
自动化测试（尤其是桌面 GUI / Web UI / 复杂业务流）失败时，报错日志往往只记录了结果（如 `TimeoutError`、`ElementNotFound`、`AssertionError: False is not True`），**真正的原因发生在报错语句 `L` 执行前的那一瞬间**（例如上一步弹窗未关、异步接口还没回来、变量已经是 `None` 或脏数据、窗口焦点切走）。

借助 PZAgent 的持久化交互终端（`machine.terminal_open` + `machine.terminal_exec` + `machine.terminal_send` + `machine.terminal_read`），你可以像真人在测试机上开 IDE/终端调试一样把进程停在 `L` 之前。

## 二、标准插断点与单步流程

### 1. 在报错行 `L` 正上方插入断点（带统一标记便于清理）
使用 `machine.file_edit` 在 `L` 之前插入（注意保持与原代码一致的缩进）：

```python
# [AI_DEBUG] 临时停在报错前一句以恢复现场
import sys, pdb
print(f"[AI_DEBUG] before line L: var1={var1!r}, var2={var2!r}", file=sys.stderr, flush=True)
pdb.set_trace()
```

> 提示：
> - 用 `pdb.set_trace()` 或 `breakpoint()` 均可；若项目设置了 `PYTHONBREAKPOINT=0`，显式写 `import pdb; pdb.set_trace()` 最稳妥。
> - 若框架对单用例有较短的 `--timeout`，单步排障复现时可临时调大或去掉 `--timeout`，避免断点停住时被用例超时强杀。
> - 若框架默认捕获 `stdin/stdout`（例如 `OSError: pytest: reading from stdin while output is captured`），检查 `execution_pipeline.run.framework_params` 或 `<driver> run --help` 是否支持 `-s` / `--capture=no` 透传给底层 runner；若仍无法从标准输入读取，无缝切换至「临时 debug 打印插桩」手册（`references/debug-print-instrumentation.md`）。

### 2. 在持久化交互终端用驱动框架启动单用例复现
- 调用 `machine.terminal_exec(machine_code, session_id, command="<任务驱动框架单用例命令>", timeout_seconds=45)`；
- 当代码跑到 `pdb.set_trace()` 时，进程会暂停并输出 `(Pdb)` 提示符；
- `machine.terminal_exec` 到达 `timeout_seconds` 返回 `completed=false` 时**不会杀掉进程或终端会话**，输出末尾可以看到 `(Pdb)` 停住的位置！

### 3. 在现场交互检查（`machine.terminal_send` + `machine.screenshot`）
此时代码已精准停在 `L-1` 之后、`L` 之前：
1. **查看上下文与变量**：
   - `machine.terminal_send(machine_code, session_id, input="l", append_newline=true, wait_ms=1000)`（查看当前行上下源码）
   - `machine.terminal_send(machine_code, session_id, input="p repr(target_obj)", append_newline=true, wait_ms=1000)`（打印关键变量）
   - `machine.terminal_send(machine_code, session_id, input="p dir(page)", append_newline=true, wait_ms=1000)`（检查对象方法/属性）
   - `machine.terminal_send(machine_code, session_id, input="w", append_newline=true, wait_ms=1000)`（查看完整调用栈）
2. **UI/桌面用例立刻拍下报错前现场截图**：
   - 调用免审批只读工具 `machine.screenshot(machine_code)`，对照视觉画面判断界面是否处于预期状态。

### 4. 单步执行报错语句 `L`
- 想直接看 `L` 执行后的结果：`machine.terminal_send(..., input="n", append_newline=true, wait_ms=5000)`；
- 想钻进 `L` 调用的业务封装/控件库内部逐行看：`machine.terminal_send(..., input="s", append_newline=true, wait_ms=3000)`；
- 若 `L` 耗时较长，可继续用免审批的 `machine.terminal_read(cursor=next_cursor)` 增量看输出；
- 想在不重跑前置步骤的前提下现场试探修复写法（例如换一个控件定位器或参数），可直接在 `(Pdb)` 中执行 `!expr` 验证！
- 报错瞬间后，UI 用例再调一次 `machine.screenshot(machine_code)` 对比执行 `L` 前后的画面变化。

### 5. 干净退出断点
- 发送 `machine.terminal_send(..., input="q", append_newline=true, wait_ms=1500)`；
- 若仍未退出，发送 `machine.terminal_send(..., signal="ctrl_c", wait_ms=1500)` 中断；
- 随后立即移除 `[AI_DEBUG]` 代码并用 `git diff` 核对已恢复干净。
"#;

const BUILTIN_CASE_DEBUG_REF_PRINT: &str = r#"# 临时 Debug 打印插桩与现场还原手册

当某些测试框架在子进程或非交互模式下强行接管 `stdin/stdout` 导致 `pdb` 无法交互，或需要追踪高频循环/多线程/异步回调中的状态变化时，采用**临时 debug 打印插桩**精准还原「报错前一句 + 报错句执行过程」。

## 一、如何确保 Debug 打印一定能看到（不被框架吞掉）
很多测试框架会捕获 `stdout` 甚至只在用例失败时截断输出，因此临时打印遵循两条铁律：
1. **统一带 `[AI_DEBUG]` 前缀 + `file=sys.stderr, flush=True`**（stderr 往往更容易实时透出）；
2. **关键状态同时追加写入项目目录下的临时日志文件 `_ai_debug_trace.log`**（完全不受任何 stdout/stderr 捕获影响，跑完直接 `machine.file_read` 完整读取！）。

推荐轻量辅助写法（保持与原代码缩进一致）：
```python
# [AI_DEBUG] 临时现场打印（排查完毕务必删除）
def _ai_dbg(msg):
    import sys, datetime
    line = f"[AI_DEBUG {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {msg}\n"
    sys.stderr.write(line); sys.stderr.flush()
    with open("_ai_debug_trace.log", "a", encoding="utf-8") as _f:
        _f.write(line)
```

## 二、像人一样在「报错前一句」与「报错句」精准插桩

### 1. 打印报错前的完整现场（在 `L` 之前）
- **接口/后端用例**：打印请求 URL、Method、关键 Headers（注意脱敏 Token）、请求体、响应状态码、响应原文前 2000 字符、解析后的关键字段类型与值；
- **Web / 桌面 GUI 用例**：打印当前窗口标题/URL、目标定位器、匹配的候选元素列表与数量、元素可见/可用/坐标属性；如需要抓拍报错前界面，可在 `L` 前记录日志后短暂 `time.sleep(5)` 同时并发调用 `machine.screenshot`；
- **数据/文件/状态机用例**：打印当前工作目录 `os.getcwd()`、关键文件是否存在及内容摘要、环境变量及前置步骤返回值。

### 2. 包裹报错语句 `L` 捕获精确失败信息（不吞异常）
```python
# [AI_DEBUG] 包裹报错语句观测前后状态
_ai_dbg(f"BEFORE L: target={target!r}, state={state!r}")
try:
    <原来的报错语句 L>
except Exception as _ai_exc:
    _ai_dbg(f"ERROR AT L: {type(_ai_exc).__name__}: {_ai_exc!r}")
    _ai_dbg(f"AFTER_ERR STATE: <关键现场状态/当前URL/当前窗口/响应体>")
    raise
_ai_dbg("AFTER L: succeeded")
```

### 3. 在非 Python 项目中同理适用
- **JS/TS**：使用 `console.error("[AI_DEBUG]", ...)` 或 `fs.appendFileSync("_ai_debug_trace.log", ...)`，在报错行前打印上下文并 `try { L } catch (e) { ...; throw e; }`；
- **Go / Java / Shell**：同理写 stderr 或 `_ai_debug_trace.log`，统一打 `[AI_DEBUG]` 标签。

## 三、排查完毕必须彻底还原现场
1. 用 `git status` 与 `git diff` 检查所有改动文件；
2. 确认删除所有 `# [AI_DEBUG]` 代码块（或用 `git checkout -- <file>` 一键还原测试文件），并删除临时文件 `_ai_debug_trace.log`；
3. 若发现了明确的代码/脚本修复方案，先还原临时 debug 打印，仅保留干净的最小修复验证通过后，用 `git diff` 导出并通过 `create_downloadable_file("fix_xxx.patch", diff, ...)` 交付给用户，再按需决定是否还原工作区。
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::memory::MemoryAiStore;

    #[tokio::test]
    async fn ensure_builtin_skills_seeds_workflow_and_case_live_debugging() {
        let store: Arc<dyn AiStore> = Arc::new(MemoryAiStore::new());
        ensure_builtin_skills(&store).await;

        let skills = store.list_global_skills().await.unwrap();
        let slugs: HashSet<&str> = skills.iter().map(|s| s.slug.as_str()).collect();
        assert!(slugs.contains("testx-business-workflow"));
        assert!(slugs.contains("case-live-debugging"));

        let dbg = skills
            .iter()
            .find(|s| s.slug == "case-live-debugging")
            .unwrap();
        assert!(dbg.is_builtin);
        assert!(dbg.is_enabled);
        assert!(dbg.content.contains("报错语句的前一句停住"));
        assert!(dbg.content.contains("[AI_DEBUG]"));
        assert!(dbg.files.contains_key("references/breakpoint-and-state-restore.md"));
        assert!(dbg.files.contains_key("references/debug-print-instrumentation.md"));

        let idx = render_skills_index(&skills);
        assert!(idx.contains("case-live-debugging"));
    }
}
