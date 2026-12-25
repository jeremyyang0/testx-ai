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
            "references/blocking-screenshot-and-report.md".to_string(),
            BUILTIN_CASE_DEBUG_REF_BLOCKING.to_string(),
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
            description: "像资深测试工程师一样排查自动化用例失败：主动探测驱动框架是否提供可导入 SDK/编程运行接口（如 Python 框架的 Run 类）以进程内打断点（pdb/breakpoint）恢复现场并单步排障；无法走导入接口时，通过在报错步骤前与报错后（teardown 前）插入阻塞暂停函数（input/文件门闩）配合前后截屏与测试报告交叉定位根因，结束后彻底清理调试残留并释放排障机占用。".to_string(),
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
1. 先调用 `machine.get` 确认目标测试机 `agent_status == 'online'` 及 `execution_status`（若为 `busy`，写操作和命令执行会触发忙碌提醒）；**若目标测试机仍存在于机器池中但处于关机态（`hci_power_state == 'stopped'`、未销毁），请直接调用 `machine.diagnostic_acquire(machine_code=...)`（或 `machine.power_on`）开启测试机并等待上线进入维护模式排查，严禁另行克隆新机**。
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
     - **`execution_pipeline`（最核心，默认始终完整返回）**：包含驱动框架 `driver_framework`、项目仓库、分支与**锁定提交 `repository`/`branch`/`git_commit`**、项目相对工作目录 `effective_cwd_relative`、合并后的任务前脚本 `setup`（`shell`/`command`/`env`，含所有前置环境准备动作）及 `template_pre_clone`、驱动命令 `run.command_by_os`、框架 CLI 筛选参数列表 `run.framework_params`、`run.task_params`、`run.retry_config`、`stages` 执行顺序与 `strict_rules` 红线；
     - `project`（项目仓库、绑定机器、`workspace_subdir`）、`allocations`（实际执行机器与在线状态）、`machine_templates`（对应超融合机器模板与克隆机）、`framework_execution`（详细框架配方）；如需查其他框架可调 `framework.get(name, project_id)`。
   - 若失败用例数量较多，先用 `analytics_query(dataset="task_cases", filters=[{"member":"task_id","operator":"equals","values":[task_id]},{"member":"status","operator":"in","values":["failed","error"]}], dimensions=["error_type","machine_code"], measures=["count"])` 聚合定位高频报错类别与问题机器，再按需用 `execution.cases(task_id, status="failed", machine_code=..., case_key=...)` 分页抽样查看具体报错；
   - `execution.logs(task_id, machine_code=..., keyword=...)` 优先带 `keyword` / `is_regex` 精准检索报错行与上下文，或无 `keyword` 时查看尾部日志；
   - 若工具输出超长自动落盘为 `attachment_id`，优先用 `query_attachment_json`（JSON 过滤/分组/抽字段）或 `grep_attachment` 检索，历史附件可用 `list_attachments` 找回；
   - 必要时联动 `machine.file_glob` / `machine.file_grep` / `machine.file_read` / `machine.screenshot` 查看测试机现场。
2. **排障机占用、温热复用、释放占用规范 + 项目目录与前置环境 setup 核查 + 驱动框架复现规范（严禁回退为 `pytest`）**：
   - **获取并占用排障机（未销毁关机机优先唤醒，绝不盲目克隆）**：不要直接对正在调度池中的机器下手，统一先调用 `machine.diagnostic_acquire(task_id=...)`（必要时可传 `machine_code` / `vm_template_id` / `ttl_minutes`）：
     - ① 优先复用原任务在线机器，或复用已释放占用、正处于回收倒计时中的同模板温热排障克隆机（复用后自动绑定本 AI 会话占用并取消其回收倒计时）；
     - ② **若原任务测试机或已有排障机只是关闭/休眠（`hci_power_state="stopped"`、`exists_in_pool=true` / `can_power_on=true`）但尚未销毁，必须开启该测试机进入维护模式后排查，而不是克隆新机**（`machine.diagnostic_acquire` 会自动预登记本 AI 会话占用并开机唤醒，返回 `booted_existing` 或 `booting_in_progress`；若返回 `booting_in_progress`，调用 `machine.diagnostic_status(machine_code=...)` 轮询等待 `ready_for_diagnostics=true` 即可，切勿绕过另行克隆）；
     - ③ 仅当原机器确实已销毁、离线不可唤醒、忙碌或正被另一 AI 会话占用时，才按任务/任务模板对应的超融合模板机克隆 1 台排障机（**不受模板最大克隆数上限影响，仍严格受超融合资源墙影响**，上线自动进维护模式并归属本 AI 会话占用；占用期间不触发销毁倒计时；若还在克隆中可用 `machine.diagnostic_status(operation_id=...)` 轮询）；
   - **进入任务对应项目目录并强制对齐任务 `git_commit`**：先核对 `execution_pipeline.effective_cwd_relative`（对应测试机 PZAgent workspace 下的 `<workspace_subdir>/<framework_workdir>`）及 `execution_pipeline.git_commit`：
     - 若原机器已存在该项目目录，直接 `machine.terminal_open(machine_code, shell=..., cwd=effective_cwd_relative)` 进入；
     - 若新克隆的排障机上尚无 `<workspace_subdir>`，先打开终端在 workspace 根目录执行 `git clone <repository> <workspace_subdir>` 再 `cd` 进入 `effective_cwd_relative`；
     - **代码版本一致性红线**：无论复用原机、温热克隆机还是新克隆排障机，只要任务记录了 `execution_pipeline.git_commit`，**开始读源码或复现前必须先执行 `git rev-parse HEAD` 核对**——若不一致，立刻执行 `git fetch --all --prune && git checkout --force <git_commit>` 使测试机仓库精确停留在任务运行时的 Commit（老任务无 `git_commit` 时则切换到 `branch`）；严禁在 workspace 根目录或与任务 Commit 不一致的代码上排查；
   - **先理解任务前置 setup 动作，先检查现场有没有、再动手**：在项目目录的持久化交互终端中，通读 `execution_pipeline.setup`（及 `template_pre_clone`）明确前置做了哪些环境准备（不限于虚拟环境，可能包括虚拟环境/工具链、依赖安装、配置生成、环境变量、本地服务、测试数据等）；**先逐项检查排障机现场是否已具备**：缺什么就按 `setup` 补齐执行，已存在则直接复用并在当前终端会话中激活/加载，确认驱动命令（如 `markrunner`）与所需环境已就绪；
   - **严格使用任务驱动框架（支持 CLI 与框架原生导入 SDK）+ 智能断点/阻塞截屏排障**：
     - 排查具体用例失败时，务必先调用 `load_skill(slug="case-live-debugging")`：
       1. 对于 Python 等脚本语言框架（如 `markrunner`），**先探测该驱动框架是否提供可导入运行的 SDK / 编程接口**（如查看安装包的 `cli.py` / `run.py` / `__init__.py`），通过临时脚本导入框架自身 SDK 进程内运行目标用例，即可直接在用例/封装方法报错行前打断点（`pdb` / `breakpoint()`）恢复现场并单步排查；
       2. 即使框架无法走导入接口或仅支持 CLI 运行，也应通过在**报错步骤前插入阻塞暂停函数（如 `input()` / 文件门闩）→ 拍报错前截图 → 放行执行报错语句并在 `except`（`teardown` 清理现场前）再次阻塞 → 拍报错后截图 → 放行收尾生成报告**，结合「报错前截图 + 报错后截图 + 测试报告/日志」交叉定位根因；
     - 必须严格基于任务绑定的驱动框架（`execution_pipeline.run.command_by_os[].run_command` 或**该驱动框架自身的原生 SDK 导入接口**，配合对应的 `run_shell`、`env`/`run_env` 与 `run.task_params`），并结合 `run.framework_params`（如 `-p`/`-k`/`-m` 等）或 `run.retry_config.target_param` 定向筛选单条 `case_key` 执行（单机复现可去除平台分布式专用参数如 `--testx-allure-shard`；不确定参数时可执行 `<driver> run --help` 或查看框架 SDK 源码核对）；
     - **红线**：当 `execution_pipeline.driver_framework` 不是 `pytest`（例如 `markrunner`）时，**严禁绕过驱动框架私自改用裸 `pytest` / `python -m pytest` / `unittest` 替代执行用例**！（注：导入该驱动框架自身的 SDK 接口运行，属于严格使用驱动框架，完全合规且鼓励用于断点调试。）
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

const BUILTIN_CASE_DEBUG_SKILL_MD: &str = r#"# 用例现场恢复与智能断点/阻塞截屏排障指南（Human-Style Live Debugging）

本技能指导你像资深测试开发工程师一样排查自动化用例失败，**拒绝仅凭堆栈盲猜、拒绝只会死板跑 CLI、也拒绝盲目全量重跑**。核心原则：

> **先读懂驱动框架能力（CLI + 是否提供可导入 SDK 接口）→ 选择最合适的停住方式，让代码运行到报错语句的前一句停住（完整恢复真实运行现场）→ 观察变量 + 拍「报错前截图」→ 放行执行报错语句，在 `teardown` 破坏现场前再次停住并拍「报错后截图」→ 结合测试报告、日志与前后截图实锤根因 → 最后彻底清理临时调试文件与代码。**

按需加载对应参考手册获取完整实战命令与代码模板：
- **模式 A（首选）：探测驱动框架导入接口（SDK）+ 进程内断点单步**：`load_skill(slug="case-live-debugging", file="references/breakpoint-and-state-restore.md")`
- **模式 B（通用强力兜底）：报错前后阻塞函数（`input()` / 文件门闩）+ 前后双截屏 + 报告联动**：`load_skill(slug="case-live-debugging", file="references/blocking-screenshot-and-report.md")`
- **模式 C（高频循环/异步/多线程）：非阻塞 `[AI_DEBUG]` 轨迹插桩与还原清单**：`load_skill(slug="case-live-debugging", file="references/debug-print-instrumentation.md")`

---

## 智能排障决策树（先选最聪明的入口，不死磕单一手段）

拿到报错文件与精确行号 `L` 后，按以下优先级选择停住恢复现场的方式：

| 优先级 | 适用场景 | 推荐策略 | 为什么更聪明 |
|---|---|---|---|
| **模式 A：框架导入接口（SDK）+ 交互断点** | Python / Node 等脚本语言驱动框架（如 `markrunner` 等），先探测其是否提供可导入运行的类/函数 | 写轻量临时脚本 `_ai_debug_run.py` 导入框架自身 SDK 进程内运行目标用例，并在报错行 `L` 前打 `pdb.set_trace()` / `breakpoint()` | 100% 走驱动框架完整初始化（不违背框架红线），同时在同进程直连 PTY，可自由调整 `timeout`/关闭并发与重跑、交互查变量、单步 `n`/`s`、现场试探 `!expr` 并随时截屏 |
| **模式 B：阻塞暂停函数（`input()` / 文件门闩）+ 前后双截屏 + 报告联动** | 框架无导入接口（编译型 CLI / 子进程包装器 / 跨语言工具），或 CLI 捕获 `pdb` 交互，或 UI/桌面故障重在观察界面变化 | 在报错行 `L` 前插入阻塞函数（优先 `input()`，stdin 被捕获时自动降级文件门闩），停住拍**报错前截图**；放行执行 `L` 并在 `except`（`teardown` 关窗前）再次阻塞拍**报错后截图**；最后放行生成报告，结合报告+前后截图联合定位 | 不依赖 SDK 也不依赖 `pdb`，任何语言/框架通用；杜绝 `sleep(5)` 竞态，保证在 `teardown` 关闭窗口前精确拍到报错瞬间画面，同时保留框架原生测试报告与日志 |
| **模式 C：非阻塞 `[AI_DEBUG]` 日志插桩** | 高频循环、多线程/异步竞态、纯接口/数据流问题 | 在 `L` 前后向 `stderr` + `_ai_debug_trace.log` 输出状态与异常详情 | 零交互阻塞，适合追踪多次迭代或并发时序 |

> **关键认知**：
> - 对于非 `pytest` 驱动框架（如 `markrunner`），**通过导入该框架自身提供的 SDK（如 `from markrunner.run import Run`）运行用例，本质上仍然是在调用该驱动框架**（完整执行其前置钩子、插件、配置与报告流程），**绝不是绕过框架改用裸 `pytest`**；而裸 `pytest` / `python -m pytest` 依然严禁使用！
> - 模式 A 与模式 B 可自由组合：例如用 SDK 进程内跑单用例（保留报告生成）+ 在 `L` 前后设阻塞点拍双截图，或在 `(Pdb)` 停住时同步调用 `machine.screenshot`。

---

## 标准六步排障闭环

### 第 1 步：读懂任务运行方式、已有报告与报错精确定位
1. 调用 `execution.get(task_id)` 完整阅读 `execution_pipeline`（驱动框架 `driver_framework`、仓库与锁定 `git_commit`/`branch`、项目目录 `effective_cwd_relative`、前置 `setup`、运行命令 `run.command_by_os`、`run.framework_params`、报告链接 `result_url`）。
2. 调用 `execution.cases` / `execution.logs` 拿到报错用例的 `case_key`、完整堆栈、**报错文件路径与精确行号 `L`**。
3. 调用 `machine.diagnostic_acquire(task_id=...)` 获取并占用排障机（优先复用在线原机或温热克隆机；**若原机/已有克隆机仅关机休眠但尚未销毁，会自动开机唤醒并进入维护模式排查，严禁直接克隆新机**；若返回 `booting_in_progress` 则轮询 `machine.diagnostic_status(machine_code=...)` 等待就绪）。
4. 在 `effective_cwd_relative` 打开持久化交互终端（`machine.terminal_open`）：**先核对 `git rev-parse HEAD` 是否与任务的 `execution_pipeline.git_commit` 一致（不一致时务必先 `git fetch --all --prune && git checkout --force <git_commit>` 对齐代码版本，避免行号与代码行为错位）**，再理解 `execution_pipeline.setup` 并核查排障机现场（缺则补齐、有则复用/激活），并用 `git status` 记录代码基线。
5. 用 `machine.file_read` 精读报错文件 `L` 行上下 40~80 行及被调用的封装/Fixture，明确 `L-1` 执行后的预期状态与 `L` 的精确动作。

### 第 2 步：主动探测框架 SDK 能力，选定模式 A 或模式 B
- **若为 Python 等可导入语言框架**：先花 1 条命令检查该驱动框架的安装路径、CLI 入口与可导入 API（详见 `references/breakpoint-and-state-restore.md` 第一节），查看它是否暴露了 `Run` / `Runner` / `main` 等编程运行接口以及 `timeout`/`reruns`/`no_report`/`numprocesses` 等控制参数。
  - 查到可用 SDK → 走 **模式 A**（写 `_ai_debug_run.py` 调框架 SDK + 在 `L` 前打断点）。
  - 无可用 SDK / 子进程隔离导致无法同进程 `pdb` / 重在视觉对比 → 走 **模式 B**（用驱动框架 CLI + 报错前/后双阻塞函数 + 双截屏 + 报告联动）。

### 第 3 步：运行到「报错步骤前」停住，完整采集报错前现场
- 在持久化交互终端（`machine.terminal_exec`）启动单用例复现（注意给足 `timeout_seconds` 或去掉短 `--timeout`，超时返回 `completed=false` 时**不会杀掉进程**，会话仍停在断点/阻塞点！）。
- 确认终端输出停在 `(Pdb)` 或 `[AI_DEBUG] PAUSED:before_L` 后：
  - **界面现场**：立刻调用 `machine.screenshot(machine_code)` 拍下**报错前瞬间**截图（确认弹窗、焦点、控件状态、页面加载情况）；
  - **内存与环境现场**：模式 A 在 `(Pdb)` 用 `machine.terminal_send` 执行 `l`/`w`/`p`/`pp`/`!expr` 深度检查变量与试探表达式；模式 B 结合阻塞前已打印的关键变量/上下文与本地日志核查状态。

### 第 4 步：放行执行报错语句 `L`，在 `teardown` 前抓拍「报错后瞬间」并联动报告
- 模式 A：通过 `machine.terminal_send` 发送 `n`（单步执行 `L`）或 `s`（步入内部封装）；观察实时异常堆栈与变量变化，**在 `teardown` 关闭被测应用/浏览器之前**立刻补拍**报错后截图**。
- 模式 B：通过 `machine.terminal_send(signal="enter")`（或创建文件门闩）放行执行 `L`；`L` 触发异常进入 `except` 块后会在 `[AI_DEBUG] PAUSED:after_L_error`（**`teardown` 执行前**）再次停住 → 立刻调用 `machine.screenshot(machine_code)` 拍下**报错后瞬间截图** → 再次发送 `signal="enter"` 放行 `raise`，让框架正常走完收尾并产出测试报告/元数据/日志！
- **多源交叉比对**：将**报错前截图**、**报错后截图**、**本地复现生成的报告/Allure 元数据/日志**与**原任务失败日志/报告**四者对照，彻底锁定根因（避免只看单张事后截图被 `teardown` 或异步延迟误导）。

### 第 5 步：验证假设与交付修复补丁
- 明确归因（产品缺陷 / 自动化脚本缺陷 / 测试数据或环境问题）；
- 若为脚本可修复问题，先清除所有 `[AI_DEBUG]` 调试代码与临时脚本，仅保留干净修复并用任务驱动框架单跑验证，必要时用 `create_downloadable_file` 交付 `.patch` 补丁文件。

### 第 6 步：收尾还原与释放排障机占用（缺一不可）
1. 退出断点/阻塞进程（`q` 或 `signal="enter"` 或 `signal="ctrl_c"`），按需调用 `machine.terminal_close`；
2. **彻底清理所有临时调试产物**：恢复源码中的所有 `[AI_DEBUG]` 修改，删除临时文件 `_ai_debug_run.py`、`_ai_debug_trace.log`、`_ai_debug_go_*`，用 `git status` / `git diff` 核对工作区干净；
3. 调用 `machine.diagnostic_release(machine_code=...)` 仅释放当前 AI 会话占用（克隆机无需主动销毁，释放后自动进入回收倒计时）。
"#;

const BUILTIN_CASE_DEBUG_REF_BREAKPOINT: &str = r#"# 模式 A：探测框架导入接口（SDK）与进程内断点单步实战手册

## 一、先探测驱动框架是否提供可导入运行接口（SDK），不要只盯着 CLI！
很多自动化测试框架（尤其是 Python / Node / Java 等语言实现的框架，例如 `markrunner`）除了命令行 CLI 之外，底层本身就是一个可导入的包/库。直接用 CLI 跑时，往往会遇到子进程包装、默认短 `--timeout`、默认失败重跑 `--reruns`、并发 worker（`-n`）或 `stdin` 捕获等问题，导致无法顺畅打断点。

**聪明做法：先用 1~2 条只读/探测命令把驱动框架的导入入口看明白！**

### 1. Python 框架 SDK 通用探测方法（在已激活项目环境的终端执行）
```bash
# 第一步：从 console_scripts 找到驱动 CLI 指向的真实 Python 模块与函数（把 <driver> 换成实际框架名，如 markrunner）
python -c "import importlib.metadata as m; print([(e.name, e.value) for e in m.entry_points(group='console_scripts') if '<driver>' in e.name.lower()])"

# 第二步：定位该框架源码目录，查看其 cli / run / api / __init__ 文件
python -c "import <pkg>, pathlib; p = pathlib.Path(<pkg>.__file__).parent; print(p); print([x.name for x in sorted(p.glob('*.py'))])"
```
接着用 `machine.file_read` 读一下对应的入口文件（如 `cli.py`、`run.py`、`__init__.py`），立刻就能确认：
1. CLI 底层调用了哪个**可导入的类或函数**（例如 `markrunner` 的 `cli.py` 底层直接调用 `from markrunner.run import Run; Run(**kwargs).run()`，且 `Run.run()` 内部在当前进程内执行 `pytest.main(...)` 并已自带 `-s`）；
2. 该 SDK 支持哪些**调试友好参数**，重点检查：
   - 如何定向只跑单个用例（如 `path=...` / `keywords=...`）；
   - 如何**调大超时**（如 `timeout=3600`），防止停在断点时被用例超时强杀；
   - 如何**关闭失败重跑**（注意检查源码是否有 `self.reruns or setting.RERUNS` 这类“数字 `0` 被当成 falsy 回退默认值”的坑，必要时传 `"0"` 或查看源码传参方式）；
   - 如何**关闭多进程并发**（如 `numprocesses=None`，保证单进程同终端）；
   - 如何按需控制是否生成报告（纯单步调代码时可设 `no_report=True` 提速；需要配合报告查证时设 `no_report=False`）。

### 2. 非 Python 框架同理探测
- **Node/JS/TS**：查看 `node_modules/<pkg>/package.json` 的 `bin` 与 `main`/`exports`，看是否能写临时 `_ai_debug_run.mjs` 导入 runner API 并配合 `node inspect` 或断点/阻塞钩子运行；
- **若探测后确认该框架是纯外部二进制、强制拉起无交互子进程或无导入接口**：不要硬凑，直接切换至 **模式 B（`references/blocking-screenshot-and-report.md`）**，用阻塞暂停函数 + 前后双截屏 + 报告联动同样能精准定位！

---

## 二、通过框架 SDK 写临时启动脚本 + 用例内打断点（跨平台避坑）

**为什么优先写临时 `_ai_debug_run.py` 而不是写很长的 `python -c "..."`？**
Windows `cmd` / PowerShell 对多行 `python -c` 引号、中文、括号与 `::` NodeID 极易拆行或转义出错；用 `machine.file_write` 写一个极简临时脚本 `_ai_debug_run.py`（排查结束删除）既干净又 100% 稳定。

### 1. 示例：通过 Python 框架 SDK 启动单用例（以 `markrunner` 为例，其他框架按实际探测到的 SDK 替换）
```python
# _ai_debug_run.py  [AI_DEBUG] 临时断点调试入口（排查完删除）
from markrunner.run import Run

rc = Run(
    path="tests/xxx/test_demo.py::TestDemo::test_target_case",
    timeout=3600,          # 调大超时避免停在断点被强杀
    no_report=True,        # 若需同步产出本地报告可改为 False
    # reruns / ignore_job_start 等参数请按实读 SDK 源码与任务 params 按需传入
).run()
print(f"[AI_DEBUG] SDK_EXIT_CODE={rc}", flush=True)
```
> 务必核对 `execution_pipeline.run.task_params` 中影响业务行为的任务参数（如环境、账号、测试单、前置脚本开关等），在 SDK 入参中如实传递，确保与原任务执行条件一致！

### 2. 在报错行 `L` 正上方插入断点（带 `[AI_DEBUG]` 标记便于清理）
使用 `machine.file_edit` 在用例或封装方法的报错行 `L` 正上方插入（严格保持原有缩进）：
```python
# [AI_DEBUG] 临时停在报错前一句恢复现场
import sys, pdb
print(f"[AI_DEBUG] BEFORE_L: var1={var1!r}, var2={var2!r}", file=sys.stderr, flush=True)
pdb.set_trace()
```
> 提示：
> - 显式写 `import pdb; pdb.set_trace()` 比 `breakpoint()` 更稳妥（不受环境变量 `PYTHONBREAKPOINT=0` 影响）；
> - 如果不想改业务库源码，也可以在用例调用封装方法前停住后，在 `(Pdb)` 中用 `b <文件>:<行号>` 动态下断点再按 `c` 跳过去，或用 `python -m pdb _ai_debug_run.py` 启动。

---

## 三、在持久化交互终端（PTY）中单步排障与截屏

### 1. 启动复现并停在 `(Pdb)`
- 在已激活环境的持久化终端调用：
  `machine.terminal_exec(machine_code, session_id, command="python _ai_debug_run.py", timeout_seconds=45)`
- 代码执行到 `pdb.set_trace()` 后会停在 `(Pdb)` 提示符；`machine.terminal_exec` 到达 `timeout_seconds` 返回 `completed=false` 时**不会杀掉进程或终端会话**，进程完整冻结在报错前一句！

### 2. 报错前现场检查（变量 + 截屏双管齐下）
1. **立刻拍「报错前截图」**（UI / 桌面客户端用例必做）：调用免审批 `machine.screenshot(machine_code)`；
2. **交互式深挖变量与现场**：通过 `machine.terminal_send(machine_code, session_id, ..., append_newline=true)` 发送：
   - `l`：查看当前停住的源码行及上下文；
   - `w`：查看完整调用栈；
   - `p repr(obj)` / `pp vars(obj)`：检查关键变量、请求体、控件对象、超时配置；
   - `!expr`：直接在不重跑前置步骤的前提下现场试探修复写法（如测试另一个定位器、检查候选控件列表、验证接口返回值）。

### 3. 单步执行报错语句 `L` 并抓拍「报错后现场」
- 发送 `n`（执行 `L` 这一行）或 `s`（步入 `L` 调用的内部封装方法），`wait_ms` 可给 `5000~15000`；若 `L` 耗时较长，用免审批 `machine.terminal_read(cursor=next_cursor)` 增量拉取输出；
- 当 `L` 抛出异常或返回错误状态时，**趁进程还在 `(Pdb)` / `teardown` 尚未关闭窗口**，立刻再调一次 `machine.screenshot(machine_code)` 拍下**报错后瞬间截图**，对照报错前后画面与变量变化直击根因！

### 4. 干净退出与还原
- 发送 `q`（`append_newline=true`）退出 `(Pdb)`；若需强制中止，发 `signal="ctrl_c"`；
- 删除 `_ai_debug_run.py` 与源码中所有 `[AI_DEBUG]` 代码块，用 `git status` / `git diff` 核对完全干净。
"#;

const BUILTIN_CASE_DEBUG_REF_BLOCKING: &str = r#"# 模式 B：阻塞暂停函数（`input()` / 文件门闩）+ 前后双截屏 + 报告联动手册

当驱动框架**无法通过导入接口（SDK）进程内调试**（例如纯二进制 CLI、子进程隔离、非 Python 框架），或 `pdb` 交互受限、以及 UI/桌面用例最需要**亲眼看清「报错前画面」与「报错后（teardown 关窗前）画面」并结合测试报告分析**时，使用本模式——**简单、通用、零竞态、极其有效**！

## 核心思路：两道阻塞门闩 + 两张现场截图 + 一份完整报告

1. **门闩 1（报错步骤 `L` 正上方）**：打印关键上下文 → 阻塞停住（`PAUSED:before_L`）→ AI 调用 `machine.screenshot` 拍**报错前截图** → AI 发回车/解锁放行；
2. **门闩 2（包裹 `L` 的 `except` 中、`raise` 之前、也是 `teardown` 之前！）**：`L` 一旦报错立即捕获，打印异常类型与现场状态 → 阻塞停住（`PAUSED:after_L_error`）→ **此时被测软件/弹窗/报错提示仍在屏幕上，尚未被 `teardown` 关闭！** → AI 调用 `machine.screenshot` 拍**报错后截图** → AI 发回车/解锁放行并 `raise` 原异常；
3. **报告与截图交叉比对**：放行后用例正常走完收尾并生成测试报告/日志/Allure 元数据，AI 结合**报错前截图 + 报错后截图 + 复现报告/原任务报告 + 日志**得出无可辩驳的根因结论。

---

## 一、推荐阻塞暂停模板（自动兼容 `input()` 与无 stdin 环境）

### 1. Python 通用模板（优先 `input()`，若框架捕获/关闭 stdin 自动降级为文件门闩）
在报错行 `L` 所在文件临时插入（严格保持原有缩进，并统一加 `# [AI_DEBUG]` 标记）：

```python
# [AI_DEBUG] 阻塞暂停门闩：优先 input()，若 stdin 被捕获/关闭则自动降级文件门闩轮询（上限 180s 防永久挂死）
def _ai_pause(tag, max_wait=180):
    import os, sys, time
    flag = f"_ai_debug_go_{tag}"
    if os.path.exists(flag):
        os.remove(flag)
    msg = f"[AI_DEBUG] PAUSED:{tag} (send Enter or create {flag} to continue)"
    print(msg, file=sys.stderr, flush=True)
    with open("_ai_debug_trace.log", "a", encoding="utf-8") as _f:
        _f.write(msg + "\n")
    try:
        if sys.stdin and not sys.stdin.closed:
            input()
            return
    except (EOFError, OSError):
        pass
    deadline = time.time() + max_wait
    while time.time() < deadline and not os.path.exists(flag):
        time.sleep(0.3)

# [AI_DEBUG] 门闩 1：报错步骤前暂停，配合截图观察报错前真实界面与状态
_ai_pause("before_L")
try:
    <原来的报错语句 L>
except Exception as _ai_exc:
    import traceback
    with open("_ai_debug_trace.log", "a", encoding="utf-8") as _f:
        _f.write(f"[AI_DEBUG] ERROR_AT_L: {type(_ai_exc).__name__}: {_ai_exc!r}\n")
        _f.write(traceback.format_exc() + "\n")
    # [AI_DEBUG] 门闩 2：报错瞬间、teardown 销毁窗口前暂停，拍下报错后现场截图！
    _ai_pause("after_L_error")
    raise
```

> 关键细节：
> - 若任务驱动框架配置了较短的用例超时（如 `--timeout=60`），单用例复现排查时请按框架参数调大超时（如 `--timeout=600`），避免暂停截屏期间触发用例超时；
> - 若报错并非抛异常而是**后续断言失败**，也可以把门闩 2 放在断言语句之前或 `L` 正下方（`_ai_pause("after_L")`），同样抓拍操作执行后的界面变化！
> - **Node/JS/TS 等其他语言**：同理在 `L` 前与 `catch (e)` 内部打印 `[AI_DEBUG] PAUSED:...` 后，通过 `fs.readFileSync(0)` / `readline` 阻塞，或在 stdin 不可用时轮询 `fs.existsSync("_ai_debug_go_before_L")`（带 180s 上限），再 `throw e`。

---

## 二、标准终端操作与双截屏步骤

1. **在持久化交互终端启动驱动框架单用例复现**：
   - `machine.terminal_exec(machine_code, session_id, command="<任务驱动框架单用例命令>", timeout_seconds=45)`
   - 等待输出出现 `[AI_DEBUG] PAUSED:before_L`（若 `completed=false` 仍在运行，可用免审批 `machine.terminal_read(cursor=next_cursor)` 或 `machine.file_read("_ai_debug_trace.log")` 确认已停在 `before_L`）。
2. **拍「报错前截图」**：
   - 调用 `machine.screenshot(machine_code)`，仔细检查界面当前窗口、弹窗、目标控件是否存在/可点/被遮挡。
3. **放行门闩 1，让报错语句 `L` 真正执行**：
   - **走 `input()` 时**：调用 `machine.terminal_send(machine_code, session_id, signal="enter", wait_ms=10000)`；
   - **若自动降级了文件门闩**（发回车后无反应或日志提示 stdin 不可用）：用 `machine.file_write(path="<项目目录>/_ai_debug_go_before_L", content="go")` 解锁，再用 `machine.terminal_read` 等待输出！
4. **停在门闩 2，拍「报错后截图」**：
   - 观察终端输出或 `_ai_debug_trace.log` 出现 `[AI_DEBUG] PAUSED:after_L_error`（此时 `L` 已报错，但 `teardown` 还没来得及关窗/清环境！）；
   - 立刻调用 `machine.screenshot(machine_code)` 拍下**报错后瞬间截图**。
5. **放行门闩 2，等待收尾与测试报告产出**：
   - 再次发送 `machine.terminal_send(machine_code, session_id, signal="enter", wait_ms=10000)`（或创建 `_ai_debug_go_after_L_error`），让 `raise` 抛出并执行完 `teardown` 与报告生成。
6. **配合报告 + 双截图综合排障**：
   - 读取 `_ai_debug_trace.log` 中的完整异常与时间戳；
   - 检查本次复现生成的本地报告/元数据（用 `machine.file_glob` 查找如 `report/**/*.json`、`report/**/*.md`、`allure-results/*.json` 等，并用 `machine.file_read` 核对步骤耗时、附加日志与框架自带错误信息）；
   - 将**报错前截图**、**报错后截图**、**复现报告/日志**与**原任务失败报告/日志**四方印证，明确是：
     - 前置步骤未到位（报错前截图已异常），还是
     - 执行 `L` 本身触发产品缺陷/弹窗/时序竞态（报错前正常、报错后异常），还是
     - 定位器/断言与当前版本界面不符。

---

## 三、收尾清理（必须执行）
排查完成后务必：
1. 删除源码中插入的 `_ai_pause` 与 `# [AI_DEBUG]` 代码块（或 `git checkout -- <file>` 还原）；
2. 删除临时文件 `_ai_debug_trace.log` 及所有 `_ai_debug_go_*` 门闩文件；
3. 用 `git status` 确认无调试残留。
"#;

const BUILTIN_CASE_DEBUG_REF_PRINT: &str = r#"# 模式 C：临时 Debug 打印插桩与现场还原手册

当问题属于**高频循环、多线程/异步回调、纯接口/数据流**，不适合每次迭代都人工暂停时，采用**非阻塞临时 debug 打印插桩**精准还原「报错前一句 + 报错句执行过程」。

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
- **Web / 桌面 GUI 用例**：打印当前窗口标题/URL、目标定位器、匹配的候选元素列表与数量、元素可见/可用/坐标属性（若需要拍前后界面截图，优先使用 `references/blocking-screenshot-and-report.md` 中的**阻塞门闩暂停截屏**，不要用脆弱的 `time.sleep` 硬等）；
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

## 三、排查完毕必须彻底还原现场（所有模式通用清单）
1. 用 `git status` 与 `git diff` 检查所有改动文件；
2. 确认删除源码中所有 `# [AI_DEBUG]` 代码块（或用 `git checkout -- <file>` 一键还原测试文件），并删除临时文件 `_ai_debug_run.py`、`_ai_debug_trace.log`、`_ai_debug_go_*`；
3. 若发现了明确的代码/脚本修复方案，先还原临时 debug 代码，仅保留干净的最小修复验证通过后，用 `git diff` 导出并通过 `create_downloadable_file("fix_xxx.patch", diff, ...)` 交付给用户，再按需决定是否还原工作区。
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
        assert!(dbg.content.contains("SDK"));
        assert!(dbg.content.contains("input()"));
        assert!(dbg.content.contains("[AI_DEBUG]"));
        assert!(dbg.files.contains_key("references/breakpoint-and-state-restore.md"));
        assert!(dbg.files.contains_key("references/blocking-screenshot-and-report.md"));
        assert!(dbg.files.contains_key("references/debug-print-instrumentation.md"));

        let bp_ref = &dbg.files["references/breakpoint-and-state-restore.md"];
        assert!(bp_ref.contains("markrunner.run"));
        assert!(bp_ref.contains("_ai_debug_run.py"));
        let blk_ref = &dbg.files["references/blocking-screenshot-and-report.md"];
        assert!(blk_ref.contains("_ai_pause"));
        assert!(blk_ref.contains("after_L_error"));

        let idx = render_skills_index(&skills);
        assert!(idx.contains("case-live-debugging"));
    }
}
