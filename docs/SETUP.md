# 部署与运行指南 — 多智能体文学翻译流水线

> 本指南只包含仓库中真实存在、已测试验证的命令。主入口为 `run_translation.py`（完整 API 流水线）与 `scripts/skill_workspace.py`（零 API Key 的 Agent Skill 模式）。

---

## 1. 环境准备

需要 **Python 3.11+**。

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip

# 方式一：直接安装（会自动从 GitHub 安装 agent-core 底座）
pip install -e .

# 若网络访问 GitHub HTTPS 不稳定，也可先单独安装底座再装本项目：
# pip install git+https://github.com/Toffyhu/agent-core.git
# pip install -e . --no-deps
# pip install -r requirements.txt
```

验证安装与测试：

```bash
python run_translation.py --help
pytest tests/ -q
```

> 只想用 **Agent Skill 零 API 模式**（不调用外部模型 API、不花 API 费用）时，连 `pip install -e .` 都可以跳过：仓库内的切块、声音契约、质量门槛、合并脚本只依赖 Python 标准库。见 [第 4 节](#4-agent-skill-零-api-模式)。

---

## 2. 配置模型 API Key

支持 `.env` 文件（复制 `.env.example` 为 `.env` 后填写，`run_translation.py` 会自动读取且不覆盖已有环境变量），或直接 `export`。

### 方案 A：仅用智谱免费模型（最简单起步）

到 [智谱开放平台](https://open.bigmodel.cn/) 获取 API Key：

```bash
export ZHIPU_API_KEY="你的智谱Key"
python run_translation.py --story brothers --models-config config/models_free_glm.yaml
```

- `glm-4-flash` 用于初译与批量分析；`glm-4.5-flash` 用于再创、融合与统稿。
- 配置中已为思考型模型设置 `extra_options.extra_body.thinking.type: disabled`，确保直接输出正文而非被思考耗尽 token。本项目 `BaseAgent` 会将 `extra_body` 透传给 OpenAI 兼容接口。
- 免费档存在平台并发/速率限制（429 code 1302/1305）：本项目内置指数退避重试（2s/4s/8s）与 fallback 模型切换，遇到平台高峰拥堵时运行会变慢，属正常现象。

### 方案 B：阿里云百炼 / DeepSeek 等主力配置

使用 `config/models.yaml`（支持阿里云 Qwen、DeepSeek、智谱 GLM、Kimi）：

```bash
export DASHSCOPE_API_KEY="sk-你的阿里云Key"
export ZHIPU_API_KEY="你的智谱Key"   # 配置跨厂商 fallback 后强烈建议同时配置
python run_translation.py --file examples/brothers_anderson_excerpt.txt --title "Brothers" --author "Sherwood Anderson"
```

**Fallback 机制说明（本项目在 `BaseAgent` 层补齐）**：
- 401/402/403/404、欠费、API Key 被封禁（`API-key is blocked`）等非瞬时错误：立即切换到 `agent_model_mapping` 中该 Agent 的 `fallback`（或 `literary_fallback`）模型，不再无谓重试。
- 429 限流、5xx、网络超时：按 2s/4s/8s 指数退避重试最多 3 次，耗尽后切换 `fallback`。
- `config/models.yaml` 已为 `book_analyzer`、`chapter_translator`、`rewriter` 配置指向智谱 `glm-4-flash` 的跨厂商 fallback——当阿里云 Key 失效或欠费时不会全军覆没。
- `models.yaml` 中 `cost_per_1k_*` 仅为 USD 参考估算值，请以各厂商控制台实时账单为准；免费额度政策同样以官方页面为准。

---

## 3. 常用命令与参数

```bash
# 内置公版节选（仓库 examples/ 目录自带，开箱即用）
python run_translation.py --story brothers --models-config config/models_free_glm.yaml
python run_translation.py --story "BROTHERS[2]" --models-config config/models_free_glm.yaml  # 大小写/旧标记兼容
python run_translation.py --story free_mans_worship --models-config config/models_free_glm.yaml

# 翻译自己的文件（支持 .txt / .md）
python run_translation.py \
  --file /path/to/story.txt \
  --title "My Story" \
  --author "Author Name" \
  --models-config config/models_free_glm.yaml \
  --output ./output \
  --words 800        # 调试时可只翻前 800 词；0 表示全文

# 常用开关
#   --no-rewrite            关闭 V2/V3 再创与融合，仅直译+统稿
#   --voice-guard           开启作者声音契约提示注入（默认关闭：回测未证明流畅度增益；网络梗确定性拦截始终开启）
#   --defect-memory         开启跨章错题本记忆（默认关闭：首轮注入错题本未跑赢静态清单对照）
#   --fusion-strategy       sentence_mix（默认：源文锚定+逐句择优，回测融合臂中最优）或 paragraph_coherent（对照）
#   --mode                  literary（默认）/ legal / academic
```

输出文件：
- `<output>/<标题>_译文.md`：最终译文（取自主编终审工作稿）。
- `<output>/<标题>_运行元数据.json`：总耗时、各阶段成败、成本估算与字数统计。
- `assets_store/defect_memory.json`：本次运行积累的高频错题与修改对照。

---

## 4. Agent Skill 零 API 模式

仓库根目录自带标准格式的 [`SKILL.md`](../SKILL.md) 与纯标准库脚本 [`scripts/skill_workspace.py`](../scripts/skill_workspace.py)。宿主 Agent（如 Claude Code、CodeBuddy、Cursor 等支持文件与终端工具的编程智能体）用自己的模型能力翻译，脚本负责确定性工程保障，**全程不消耗外部模型 API 额度**。

```bash
# 1) 切块 + 生成作者声音契约 + 生成给宿主 Agent 的任务书
python scripts/skill_workspace.py prepare \
  --input examples/brothers_anderson_excerpt.txt \
  --workdir ./skill_work \
  --chunk-words 600 --author "Sherwood Anderson" --era-year 1921

# 2) 宿主 Agent 阅读 ./skill_work/TASK_FOR_AGENT.md，逐块把译文写入 ./skill_work/translations/chunk_001.txt ...

# 3) 运行确定性质量门槛（输出每块问题清单到 reports/）
python scripts/skill_workspace.py check --workdir ./skill_work

# 4) 修订未通过块后，零丢失合并（只要缺一块就拒绝合并）
python scripts/skill_workspace.py merge --workdir ./skill_work --output ./output/skill_译文.md
```

若你希望把本 Skill 注册到宿主 Agent 的技能目录，可将本仓库（或 `SKILL.md` + `scripts/` + `src/utils/`）复制/链接到宿主支持的 skills 目录，或直接在工作区引用 `SKILL.md`。

---

## 5. 常见问题

### Q: 报 `401 API-key is blocked` 或 `arrearage`？
Key 已被封禁或账户欠费，不是普通网络抖动。代码会立即尝试切换 `fallback` 模型；请更换有效 Key 或在环境变量中配置 `ZHIPU_API_KEY` 以启用跨厂商兜底。

### Q: GLM-4.5/4.7-flash 返回空字符串或 JSON 被截断？
这些模型默认开启“思考”。请使用自带 `extra_body.thinking.type=disabled` 的 `config/models_free_glm.yaml`，或在自定义 YAML 中为模型配置 `extra_options.extra_body`。同时避免 `max_tokens` 设得过小（建议 ≥ 4096 用于正文创作）。

### Q: 翻译质量门槛总是报“数字丢失”或“漏译”？
门槛是确定性的保守检查（宁误报不漏报）：中文习惯把英文阿拉伯数字写成汉字数字（如 `twelve` 翻成“十二”），或合并了短段落时可能触发误报。可在 Skill 模式下由宿主 Agent 复核后把定稿写入 `finals/` 覆盖。段落对齐采用比例映射，即使源文 1 大段、译文拆成 35 小段，也不会把整段源文重复配给每段造成全灭误报。

### Q: 旧脚本 `rerun_v2_pipeline.py` / `gen_pdf_v2.py` 和 `docs/` 里的老实验文章？
它们是作者早期在特定机器上跑实验留存的历史脚本/记录（部分写死了当时的目录路径或旧模型名），不属于对外承诺的通用入口。日常使用请以 `run_translation.py` 与 `scripts/skill_workspace.py` 为准。

---

## 6. 安全与版权

1. **密钥安全**：`.env` 已在 `.gitignore` 中。不要把真实 API Key 或邮箱 SMTP 授权码提交到仓库；若曾泄露，请立即在厂商后台轮换。
2. **版权与公版范围**：公版年限因司法辖区而异（如美国当前通常指特定年份前出版作品；中国一般为作者逝世后 50 年）。翻译他人仍在版权保护期内的作品并公开传播前，请确认授权。
3. **AI 译文标识**：本系统产出为 AI 辅助译文，正式出版或公开传播前建议由具备文学素养的人工译者审校，并按规定标注 AI 参与情况。
