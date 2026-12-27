# Multi-Agent Translator — 面向文学经典的“主译交付 + 盲区补位”开源工具

[![CI](https://github.com/Toffyhu/multi-agent-translator/actions/workflows/ci.yml/badge.svg)](https://github.com/Toffyhu/multi-agent-translator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

> **核心定位（2026-12 演进）：单次高质量交付为主稿，只为“单次大模型做不到的事”补位，不堆砌 Agent 角色。**

早期大模型能力弱，需要多个角色互相纠错、查缺补漏。如今单个强模型的文学直译能力已经足够高，再叠一层层“全篇审稿+重写”往往只是把文风磨平庸（过度编辑）。本项目的演进方向因此收敛为：

> **主译手一次给出高质量文学初稿；外部环节只承担三类单次交付在结构上做不到的事——① 确定性的工程底线（不漏段、不截断、术语/数字可核对、语域红线零成本拦截）；② 独立视角的查漏（与主译跨厂商/跨上下文的核查，且只开处方、局部动刀）；③ 单次交付给不出的成品形态（双轨文本、全书一致性资产与校勘说明）。**

本仓库**把新机制的预注册回测与审计结果原样公开**（含未达预期的负结果），并据此设定默认开关，避免把“听起来很美”的复杂架构强加给用户。

同时提供**两种形态**：开箱即跑的 API 流水线（支持 4 槽位极简模型配置与 `--doctor` 跑前体检），以及**零 API Key 费用**的标准 Agent Skill（让 Claude Code / CodeBuddy 等宿主 Agent 用自己的额度干活，Python 脚本负责确定性工程保障）。

---

## 目录
- [四个核心差异点](#四个核心差异点)
- [快速开始（两条路径）](#快速开始两条路径)
- [流水线架构](#流水线架构)
- [模型配置与容错机制](#模型配置与容错机制)
- [质量保障到底查什么](#质量保障到底查什么)
- [与同类工作的关系](#与同类工作的关系)
- [社会价值方向](#社会价值方向)
- [证据与效果声明（诚实分级）](#证据与效果声明诚实分级)
- [开发与测试](#开发与测试)
- [English Summary](#english-summary)

---

## 四个核心差异点

### 1. 可解释的“作者声音契约” + 目标端时代语域护栏（Voice & Era Guard）
把源文的句法节奏转成确定性指纹（平均/中位句长、句长变异系数 CV、长短句占比、对白字符占比、连词频率、词汇丰富度 TTR），生成中文“声音契约”注入再创与融合。与用小波包频谱做黑盒路由的 [SAMAS (arXiv:2602.19840)](https://arxiv.org/abs/2602.19840) 不同：
- **特征透明可审**：人能看到“这位作者习惯短句+高对白比”，而不是不可读的小波系数；
- **管到目标端落地**：自动拦截当代中文互联网流行语（“绝绝子 / yyds / 破防 / 内卷 / 躺平 / 人设 / 吐槽”等 28 类高精度模式）与“译者注/译文如下”等元话语混入。

### 2. 源文锚定的连贯段落融合（Coherent Span Fusion）
不再把三份译文“逐句拼盘”（单句惊艳但整段语气跳戏），也不靠截断 `[:3000]` 硬塞提示词：
- 按源文比例边界对源文与 N 个候选稿做**零丢失单调对齐切块**（`src/utils/text_blocks.py`）；
- 融合器拿到**英文原文 + 声音契约**，遵循“**连贯优先于单句惊艳**”：先选一个与原文气质最合的“主声部”版本保底，只在局部借其他版本修补亮点；
- 默认采用源文锚定的 `sentence_mix`（逐句择优），保留 `paragraph_coherent`（连贯声音契约）供对照——这是回测证据调整后的默认。

### 3. 跨章错题本：负向知识记忆（Defect Memory）
与 [DELTA (ICLR 2025)](https://iclr.cc/virtual/2025/poster/28742) 记录专名/摘要等“正向事实记忆”不同，错题本记的是**本模型在这本书里反复犯的错**：
- 统计确定性门槛的高频问题类型（如特定翻译腔句式、数字遗漏、语域错位），并用 `difflib` 对齐修复前后的真实“坏句 → 改后句”对照；
- **严格因果**：只把前序章节的经验注入后续章节的翻译/重译提示词，绝不偷看未来章节；同时附上“只学改法、勿搬字词”防污染指令；
- 持久化为 `assets_store/defect_memory.json`，可复用、可审计。

### 4. 双形态交付：API 多智能体流水线 + 零 API 费用 Agent Skill
对标近年增长最快的开源翻译项目 [`translate-book`](https://github.com/deusyu/translate-book)（约 2.6k stars）的产品经验：单纯脚本难以传播，**能嵌入宿主 Agent、不额外收 API 费、开箱有内置语料**才有人用。本项目因此提供标准格式的 [`SKILL.md`](SKILL.md) 与纯标准库工作台脚本。

---

## 快速开始（两条路径）

### 路径 A：Agent Skill 模式（零 API Key、零 API 费用，最快 1 分钟）

只需 Python 3.11+ 和你的 AI 编程助手（宿主 Agent 自己充当译者，脚本不调用任何外部模型 API）：

```bash
git clone https://github.com/Toffyhu/multi-agent-translator.git
cd multi-agent-translator

# 1. 对内置公版文本切块并生成作者声音契约与任务书（纯本地，无第三方包依赖）
python scripts/skill_workspace.py prepare \
  --input examples/brothers_anderson_excerpt.txt \
  --workdir ./skill_work \
  --chunk-words 600 --author "Sherwood Anderson" --era-year 1921

# 2. 把下面这句话交给你的 AI 编程助手执行：
#    “请阅读 ./skill_work/TASK_FOR_AGENT.md，逐块完成翻译写入 translations/，
#     然后运行 check、修订未通过块，最后运行 merge 生成最终译文。”
```

宿主 Agent 完成初译后，你可以自己执行或让它执行质量闭环：

```bash
python scripts/skill_workspace.py check --workdir ./skill_work
python scripts/skill_workspace.py merge --workdir ./skill_work --output ./output/译文.md
```

> 安全护栏：只要有一个分块没写译文，`merge` 会**直接拒绝合并**，绝不会静默漏掉后半本书。

### 路径 B：完整多智能体 API 流水线模式

需要 Python 3.11+，以及任一可用模型 Key（最低门槛只需一个智谱免费 Key）：

```bash
git clone https://github.com/Toffyhu/multi-agent-translator.git
cd multi-agent-translator

# 安装依赖（会自动从 GitHub 拉取 agent-core 底座；若 GitHub HTTPS 不稳见 docs/SETUP.md）
pip install -e .

# 仅用智谱免费模型跑全流程（glm-4-flash + glm-4.5-flash，已自动关闭思考模型思维链）
export ZHIPU_API_KEY="你的智谱Key"
python run_translation.py --story brothers --models-config config/models_free_glm.yaml

# 兼容旧写法与大小写
python run_translation.py --story "BROTHERS[2]" --models-config config/models_free_glm.yaml

# 翻译你自己的英文文件（--words 0 表示全文，调试时可设 800）
python run_translation.py \
  --file /path/to/story.txt --title "My Story" --author "A. Author" \
  --models-config config/models_free_glm.yaml --output ./output
```

内置公版试译节选（无需自行下载 Gutenberg 选本）：

| `--story` 参数（大小写不敏感） | 作品与作者 | 风格 |
|---|---|---|
| `brothers` / `brothers[2]` | *Brothers*（节选）— Sherwood Anderson | 美国中西部乡村写实、朴素白描 |
| `free_mans_worship` | *A Free Man's Worship*（节选）— Bertrand Russell | 哲理散文、长句雄辩 |

完整部署、`.env` 配置、常见报错处理见 **[部署指南](docs/SETUP.md)**。

---

## 流水线架构

```text
英文原文
  │
  ├─ 阶段0  全书分析师 + 术语风格师（体裁/人物/术语/风格手册）
  │          └─ 本地确定性：作者声音画像 → 作者声音契约
  │
  ├─ 阶段1  章节译者 V1（直译：事实与细节骨架，温度 0.6）
  │          └─ 若启用再创（文学模式默认开启）：
  │               V2 母语自然再创（Rewriter，带原文+声音契约）
  │               V3 受众/风格再创（Rewriter，带时代语域红线）
  │
  ├─ 阶段1.8 主编融合 fusion_mode（源文锚定 + 连贯优先 + 零丢失切块）
  │          └─ 输出工作稿写入 translation 与 fused（保证下游读到的都是融合稿）
  │
  ├─ 阶段1.9 段落级确定性质量门槛（逐段评分，低于阈值带“问题清单”重译，最多 3 轮）
  │          └─ 跨章错题本：只把前序章节的坏句→改后句经验注入后续章节重译
  │
  ├─ 阶段2  主编统稿终审（优先读取融合/门槛后工作稿 + 对照英文原文）
  ├─ 阶段3  评审 + 事实核查（有人名/实体/数字核查，有原文时做源-译对照核查）
  └─ 阶段4  交付（Markdown 正文 + 运行元数据 JSON + 错题本 JSON）
```

详见 [架构文档](docs/ARCHITECTURE.md)。

---

## 模型配置与容错机制

### 三档推荐预设（面向用户只暴露 4 个槽位）

不必理解内部 7 个 Agent 各自叫什么模型，只需按预算选预设文件，或在命令行覆盖其中任一槽位：

| 预设配置 | 适用场景 | 槽位推荐思路 |
|---|---|---|
| `config/profiles/free_glm.yaml` | **零成本尝鲜**（只需 `ZHIPU_API_KEY`） | 主译 `glm-4.5-flash`（关闭 thinking，fallback `glm-4-flash`），核查/分析用 `glm-4-flash` |
| `config/profiles/balanced_zh.yaml` | **性价比主力（推荐）**（DeepSeek + 智谱，阿里云可选兜底） | 主译/主编用 DeepSeek 保持文风一致；**核查槽位刻意用跨厂商的智谱免费模型**提供异源视角 |
| `config/profiles/literary_pro.yaml` | **文学精品档**（准备发表/出版的高标准文本） | 主译用顶级文学模型，核查用另一家旗舰跨厂商挑刺；模型 ID 以你账号可用为准，先用 doctor 实测 |

**4 个逻辑槽位**（由 `src/utils/model_slots.py` 自动展开到内部 7 个 Agent，旧 `agent_model_mapping` 写法完全兼容且优先级更高）：
- `translator`：主译手（文学质量的核心，预算应优先花在这里）
- `checker`：独立核查眼（负责查漏/一致性补位；建议与主译跨厂商，避免同源自我偏爱）
- `editor`：主编与局部修补（跟随主译文风）
- `analyst`：全书分析、术语与知识抽取（用便宜快速模型）

### 跑前体检（`--doctor`）与命令行槽位覆盖

正式跑书前先探活：自动发现 **Key 封禁/无效（401）**、**模型 ID 写错或未开通（400/404）**、**欠费或限流（429）**、**缺环境变量**等问题，不再等跑到第三章才报错：

```bash
# 1. 体检预设配置（发最小真实请求，几秒出结果）
python run_translation.py --models-config config/profiles/balanced_zh.yaml --doctor

# 2. 临时换主译与核查模型，无需改 YAML 文件
python run_translation.py --story brothers \
    --models-config config/profiles/balanced_zh.yaml \
    --translator-model aliyun/qwen-plus \
    --checker-model zhipu/glm-4-flash
```

自定义 YAML 只需在顶层写 `slots:` 四行，系统会自动映射到内部 7 个 Agent：

```yaml
slots:
  translator: {primary: "aliyun/qwen-plus", fallback: "zhipu/glm-4.5-flash"}
  checker:    {primary: "zhipu/glm-4-flash"}   # 跨厂商核查
  editor:     {primary: "aliyun/qwen-plus"}
  analyst:    {primary: "zhipu/glm-4-flash"}
```

**传统兼容配置**：`config/models_free_glm.yaml` 与 `config/models.yaml` 继续可用。

本项目在 `src/agents/base.py` 补齐了底座原本未生效的能力：
- **真正的 `fallback` 消费**：`401/402/403`、欠费、`API-key is blocked` 立即切换 fallback 模型（建议配跨厂商 fallback，避免同一账户集体失效）；429/5xx/超时按 2s/4s/8s 退避重试后切换。
- **`extra_options.extra_body` 透传**：支持 GLM 思考模型关闭 thinking，避免 `max_tokens` 被思考耗尽导致正文为空。
- **`finish_reason="length"` 显式告警**：输出被 token 上限截断时记入日志与上下文元数据，不再静默交付半截译文。

---

## 质量保障到底查什么

`src/utils/quality_gate.py` 坚持“**机器能判的交给确定性代码，需要理解的留给模型与人工**”：

| 检查项 | 类型 | 说明 |
|---|---|---|
| 漏译 / 长度比异常 | 确定性 | 字符比偏离合理区间；段落数不一致时按**源句中心比例映射**到目标段桶，避免源 1 段译 35 段导致全灭误报 |
| 数字丢失 | 确定性 | 核对源文关键数字是否在对应译文片段出现 |
| 翻译腔句式 | 确定性 | 识别“通过…的方式 / 当…的时候 / 对于…来说 / 做出…决定”等高频欧式句套 |
| 术语漂移 | 确定性 | 结合术语表检查锁定译法 |
| 时代语域错位（C5b） | 确定性（`era_guard` 开启） | 拦截与作品年代违和的当代网络流行语 |
| 元话语混入（C5c） | 确定性（默认开启） | 拦截“译者注 / 翻译说明”等混入正文的非文学语句 |
| 语义与声音复审 | 可选 LLM | 有原文对照的事实核查与主编评审（已修复旧版“只看中文查百科、不看英文原文”的假核查） |

为什么重视“段落间质量稳定”而不仅是平均分？2026 年一项真实读者研究 [LAIT（arXiv:2606.26040，Findings of EMNLP 2026）](https://arxiv.org/abs/2606.26040) 表明：读者在同一本书内更容易感受到机器译文的质量波动；而且**包括 LLM-as-a-judge 在内的自动指标并不能还原真人读者的偏好**。这也是本项目坚持“确定性底线 + 盲审证据校验 + 如实报告负结果”的原因。

---

## 与同类工作的关系

我们不把 Agent 数量当卖点，也不声称已“超越人类译者”。诚实对标如下：

| 方案 | 核心思路 | 相对本项目的差异 / 我们吸收的经验 |
|---|---|---|
| [Andrew Ng `translation-agent`](https://github.com/andrewyng/translation-agent)（5.8k★） | 单 Agent“直译→反思→改进”三步 | 极简通用；本项目聚焦文学多版本**并行搜索+合成**与跨章记忆 |
| [MAATS](https://arxiv.org/abs/2505.14848)（2025） | 1 译 + 7 个 MQM 维度评审 + 主编合成 | MQM 强在语义/漏译；其论文自己指出对**反讽、情绪语气、修辞重复**捕捉不足——这正是“作者声音契约”要补的位 |
| [TransAgents](https://arxiv.org/abs/2405.11804)（2024/2025） | 多角色模拟出版社（主编/译者/编辑） | 验证了多角色对超长文学文本的价值；本项目吸收角色分工，额外强化确定性门槛与原文注入 |
| [TACTIC](https://arxiv.org/abs/2506.08403)（2025） | 认知翻译学 6 Agent，基础快翻早停 + 难题 Research/Context 慢磨 | “按难度分配算力”值得吸收到后续路线图（避免每段都全开 3 版融合烧钱） |
| [DELTA](https://iclr.cc/virtual/2025/poster/28742)（ICLR 2025） | 专名记录、双语摘要、长短时记忆四层正向记忆 | 我们互补地记**负向错题经验**（什么错别再犯），而非只记术语事实 |
| [SAMAS](https://arxiv.org/abs/2602.19840)（2026） | 小波包变换“风格频谱”动态路由 Agent | 同样关注风格保真，但本项目强调**可读的节奏契约 + 目标语时代语域护栏** |
| [CHORUS](https://arxiv.org/abs/2602.19016)（2026） | MQM 专家 Agent + 人类译者最终裁决 + LCS 最小补丁同步 | 其“人机协同、译者掌握终审权”理念很有价值；本项目未来可借鉴其 LCS 最小补丁机制 |
| [`translate-book`](https://github.com/deusyu/translate-book)（2.6k★） | Agent Skill 借宿主订阅翻译、断点续传、全格式支持 | **产品形态标杆**：我们因此新增零 API Skill 模式与内置试译语料，同时保留独有的声音契约与质量门槛 |
| [`InkOS`](https://github.com/Narcooo/inkos)（11.9k★） | 创作+翻译一体化工作台、高 star 增长 | 启示是“工作台体验与社区运营”比纯论文脚本更能带来外部用户 |

---

## 社会价值方向

比起单纯刷 Benchmark 分数，这条路线希望产生真实公共价值：

1. **让公版文化遗产“再被读一遍”**：大量 20 世纪初公版英美小说、非英语世界经典缺乏好的现代中译本，旧译本又常带半个世纪前的翻译腔。声音契约 + 时代语域护栏的目标不是把古典作品改成网红爽文，而是**用当代人读得顺的中文，保住原作者那个年代的声音**。仓库已内置 Anderson 与 Russell 的公版试译文本。
2. **双轨译本：原声文学版 + 无障碍易读版（规划）**：同一套声音契约与错题本资产可以派生 Easy Read（认知无障碍、适老化短句）版本，让阅读障碍者、银发读者与二语学习者共享经典文学——后者甚至可以作为学校与公益图书馆的免费数字阅读材料。
3. **建设中文文学翻译“读者偏好与波动”开放评测资产（规划）**：LAIT 数据集聚焦法/波/日→英，且揭示自动指标测不准读者偏好。面向英→中文学翻译开放带读者沉浸感/清晰度评价的语料，对整个开源翻译社区都有公共价值。

---

## 证据与效果声明（诚实分级）

为了避免把“跑通一次”包装成“科学证明”，这里把证据分成三级：

- **A 级 · 确定性测试**：仓库 `tests/` 下 25 项测试覆盖零丢失分块、源-译比例对齐、暗管修复（源文读取与融合稿传递）、错题本跨章因果注入、401 fallback 与 `extra_body` 透传、CLI 与 YAML 无重复键、Skill 工作台缺块拒合与语域拦截。可通过 `pytest tests/ -q` 复现。
- **B 级 · 早期内部探索实验（非盲审、小样本）**：`docs/article_literary_translation_agent.md` 记录了早期三版融合在小样本上的内部评分（如融合版 8.4/10 vs 直译 8.0）。这些分数受旧版截断与暗管影响，**仅作历史探索记录，不应作为对外宣传的性能承诺**。
- **C 级 · 预注册消融回测**：针对上述新机制（源文锚定、连贯融合、声音契约/语域护栏、跨章错题本），使用免费 GLM 模型做受控消融与双序交换盲审（A = 实验组，B = 对照组），并用错误注入标定裁判。

### 2026 预注册消融回测结论（真实负结果也公开）

> 复现材料：`benchmarks/run_backtest.py` + `benchmarks/corpus_passages.json`（内置 9 段三种文风公版原文与 12 段等长连续段）+ `benchmarks/results_glm_free_v03.json`（全部候选译文、原始判分与事后探索对照均完整保留）。

- **模型分工**：`glm-4-flash` 扮演基础译者（初译与再创候选）；`glm-4.5-flash` 做强单译基线 / 融合器 / 裁判（关闭思考；原计划的 `glm-4.7-flash` 因平台持续 429 限流在正式生成前整体替换，避免跨臂混用模型）。裁判与融合同厂商是明确局限。
- **防偏设计**：随机代号盲名 + **物理顺序交换双评**（两次都选同一稿才算胜，否则记 tie）+ 成对 Bootstrap 2000 次 95% CI + 双轨（盲审 + 确定性指标）。
- **预注册前标定修正**：合成错误注入标定发现，“每稿最多列 6 条错误片段计罚”会偏袒删节短稿（可挑错的 span 更少），故主终点改用**双序一致成对胜率 + 确定性门槛**，span-MQM 仅作可选诊断（未看实验结果前修正）。

#### H1：多版本融合消融（N=9 段/对比；前 4 项预注册，F_C 扩展对比明确标为事后探索 post-hoc）

| 对比（A vs B） | A胜-B胜-平 | 净胜差均值 [95% CI] | 结论 |
|---|---|---|---|
| `F_B` 旧盲拼融合 vs `V1` 弱直译 | 3 - 0 - 6 | +0.33 [0.00, 0.67] | 融合优于弱直译（流畅 4:0），CI 触界 |
| `F_C` 源文锚定+逐句择优 vs `F_B` 旧盲拼 | 3 - 1 - 5 | +0.22 [-0.22, 0.67] | 加英文原文方向偏正，未达显著 |
| `F_D` 连贯+声音契约 vs `F_C` | 1 - 4 - 4 | -0.33 [-0.78, 0.11] | 纯连贯策略未优于源文锚定择优 |
| `F_D` vs `S_strong` 强模型单译 | 1 - 4 - 4 | -0.33 [-0.78, 0.11] | 融合 3 份弱候选打不过强模型直译 |
| `F_C` vs `V1` 弱直译（post-hoc） | **6 - 0 - 3** | **+0.67 [0.33, 1.00]** | **源文锚定融合对弱直译有显著增值**（声音 6:0） |
| `F_C` vs `S_strong` 强模型单译（post-hoc） | 2 - 3 - 4 | -0.11 [-0.56, 0.33] | 融合与强模型单译相比无优势 |
| `F_C` vs `V3_plain` 单版青年再创（post-hoc） | **1 - 7 - 1** | **-0.67 [-1.00, -0.11]** | **逐句拼接融合显著输给一次目标清晰的深度再创**（流畅 0:7） |

#### H2：声音契约/护栏提示注入（`V3_guard` vs `V3_plain`，N=9，预注册）
- 基线 `V3_plain` 在“青年读者、节奏明快”提示下本身就产生了 **0 个网络流行语**（地板效应，护栏无用武之地）：两臂网络梗命中均为 0，翻译腔命中均为 11。
- 盲审结果：`V3_guard` **1 胜 3 负 5 平**（净胜差 -0.22 [-0.67, 0.22]），声音偏好 2:3、流畅偏好 1:4。
- **结论**：提示词层声音契约注入未证明提升，且可能轻微约束中文自然表达。**默认关闭 `voice_guard`（提示注入）**；但质量门槛中的确定性网络流行语正则拦截与元话语检查**在文学模式下仍默认开启**（零 LLM 成本、只在真正出现网络梗时触发）。

#### H3：跨章错题本记忆（Exp3，3 臂 × 12 段严格因果串行，主终点热身期 t=4..12）
- **门槛指标全部撞天花板**：NoMemory / StaticTips / Memory 三臂首轮通过率均为 **100%**，门槛均分均为 **0.9111**，重试调用均为 **0 次**（文本实际互不相同——说明确定性门槛对同义改写是量化粗评，只能当底线不能当排序器）。
- **错题本注入非空但内容退化**：12 段中有 11 段确实注入了错题提示，但因没有任何段落“挂科重译”，`record_repair` 从未触发，导致 `❌坏句→✅改后句` 对照库为空，提示块里只剩通用规则（“减少‘的字堆叠’”），退化成了更短的 StaticTips。
- **盲审与对照**：
  - Memory vs NoMemory：3 胜 1 负 5 平（+0.22 [-0.22, 0.67]），看似略好；
  - 但 Memory vs **等长 StaticTips 静态清单**：**0 胜 1 负 8 平**（-0.11 [-0.33, 0.00]），无增量；StaticTips vs NoMemory 亦仅 1 胜 4 负 4 平（小样本噪声范围）。
  - Goodhart 防线（Memory 终稿 vs NoMemory）未见语义劣化证据（同 3 胜 1 负 5 平，CI 跨 0）。
- **结论**：`defect_memory` **默认关闭**（保留 `--defect-memory` 开关与模块）。未来要让错题本真正有价值，应改为**从每章都发生的“初译稿 → 主编定稿差异”中提取对照**，而不是只依赖“挂科重译”才产生的样本。

#### 回测给架构带来的真正教训（与量化因子研究同理）
1. **“目标清晰的一次深度再创” > “把三个普通版本逐句缝起来”**：融合臂对弱直译有显著提升（6:0），但面对单版再创（1:7）和强模型单译（2:3）都不占优。多 Agent 的价值更可能在于**把有限的模型算力集中做一次有强约束的再造**，或对**明确薄弱的初稿**做定点修补，而非无条件三版拼接。
2. **确定性正则门槛是“防爆雷底线”，不是“质量计分牌”**：7 个候选臂通过率全部 100%。出版级文学质量评价仍需人评或异源强模型审校（且注意 LAIT 研究指出 LLM 裁判并不能完全还原真实读者偏好）。
3. **复杂默认开关被证据收回**：我们没有把三个新机制硬设为默认开启，而是让代码默认与现有证据对齐；所有机制保留参数可独立复测。

---

### Agent 去留审计实验（`benchmarks/agent_value_audit.py`，2026-12 新增）

针对“单模型能力已够强后，哪些环节还必须靠外部 Agent/机制补位”这一问题，我们做了一个**真值已知、指标纯代码可算**的审计实验：
用 `glm-4.5-flash` 对 12 个文学段落做单次直译得到共享基线稿，再用代码精准植入 36 个错误（15 处短语漏译、7 处否定反转、13 处网梗语域穿越、1 处数字篡改），分别交给 4 个审计臂处理。原始数据见 `benchmarks/results_agent_value_audit.json`。

| 审计臂（审校/裁判模型均为 `glm-4-flash`） | 真错检出率 | 非注入区改动率（误伤面，越低越好） | 注入区改动率 | 网梗残留数 |
|---|---|---|---|---|
| A1 自由全篇审校 + 全篇重写 | **88.9%** (32/36) | **42.66%** | 68.6% | 0 / 13 |
| A2 带 5 类清单全篇审校 + 全篇重写 | **86.1%** (31/36) | **17.84%** | 62.1% | 0 / 13 |
| A3 只开 `quote→fix` 处方，代码局部替换 | 75.0% (27/36) | **2.19%** | 36.9% | 1 / 13 |
| A4 规则预扫辅助 + 代码局部替换 | 72.2% (26/36) | **2.34%** | 24.1% | **0 / 13** |

补充参考：同源 LLM 双序盲审（A1 修订稿 vs A3 修订稿）为 **A1 7 胜 0 负 5 平**。

**这组数据同时给出了正、反两面的启示（不挑着说）：**
1. **全篇自由审改的“副作用”极大**：为了清掉病灶，A1 改动了 **42.66%** 根本没错的原文文字；而代码级局部补丁只动了 **2.2%–2.3%**。如果珍视主译手已经写出的文风，就不该让审校 Agent 无差别重写全篇。
2. **“指得出位置”≠“开得出好药方”**：A3/A4 的补丁中约 **40%（30/72、28/75）是“原词=>原词”的空操作**——小模型能认出坏句子，却常在一次短替换里写不出更好的句子；漏译类补写（A4 召回 53.3%）尤其不适合“4–12 字短片段替换”格式。否定反转的检出率也普遍偏低（43%–71%），属于真盲区。
3. **盲审 A1 7:0 不能当成“全篇重写万岁”的证据**：A1/A2 的底稿本身被我们植入了大量错误，全篇重写顺手修掉了大半，成稿自然比没修干净的局部补丁好读；且**裁判与 A1 同为 `glm-4-flash`**，存在同源文风自偏好。这恰恰印证了 LAIT 2026 的观点：LLM 裁判偏爱顺滑腔，不能直接等同于读者对原声音质的偏好。
4. **下一步落地方向——“找错与改错分离”**：让确定性工具与异源模型负责**找错**（给句子编号与错误类型），交给**主译手自己**结合原文**整句重译该句**，再由代码替换回原句位置——避免小校对模型开烂处方，也避免全篇重写误伤无辜句子。上述实验结果目前受免费小模型能力约束，换更强核查模型后需在异源裁判下复测。

## 开发与测试

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

```text
.
├── SKILL.md                     # 标准 Agent Skill 定义（零 API 宿主模式）
├── scripts/skill_workspace.py   # Skill 确定性工作台（prepare / check / merge，纯标准库）
├── run_translation.py           # 统一调用 TranslationPipeline 的正式入口
├── benchmarks/                  # 可复现回测脚本、内置公版语料与完整原始结果 JSON
├── examples/                    # 内置公版试译文本与 manifest.json
├── config/
│   ├── models_free_glm.yaml     # 仅需智谱 Key 的免费配置
│   ├── models.yaml              # 多厂商配置（含跨厂商 fallback）
│   └── default.yaml             # 流水线阶段配置
├── src/
│   ├── agents/                  # base(重试/fallback)、全书、术语、译者、rewriter、chief_editor、fact_checker
│   ├── models/registry.py       # 模型注册表（继承 agent_core）
│   ├── pipeline/orchestrator.py # 主调度器（含融合、质量门槛、错题本接线）
│   └── utils/
│       ├── quality_gate.py      # 段落确定性质量门槛（含 era_guard 与元话语检查）
│       ├── voice_profile.py     # 作者声音指纹、声音契约、网络梗检测
│       ├── defect_memory.py     # 跨章错题本账本
│       ├── text_blocks.py       # 零丢失比例对齐分块
│       └── post_processor.py    # 交付后处理
└── tests/                       # 25 项离线确定性测试（CI 在 Python 3.11/3.12 运行）
```

欢迎通过 Issue 提交流程 bug、翻译腔误判例句、以及你想支持的公版语种方向。

---

## 许可证

[MIT License](LICENSE)。注：项目运行依赖的底座 [`agent-core`](https://github.com/Toffyhu/agent-core) 同样开源在 GitHub；二次分发时请留意各组件仓库的许可证文件。

---

## English Summary

**Multi-Agent Translator** treats literary translation as **parallel candidate generation under explicit constraints + deterministic selection**, rather than single-pass self-refinement.

- **Author Voice Contract & Era Guard**: interpretable rhythm/dialogue/TTR fingerprints from the source guide rewrites and fusion, while deterministic rules block anachronistic Chinese internet slang and meta-notes.
- **Source-Anchored Coherent Fusion**: lossless ratio-aligned chunking (`text_blocks.py`) and paragraph-coherent fusion that prioritizes voice consistency over one-off flashy sentences. Legacy sentence-mixing remains available as an ablation baseline.
- **Cross-Chapter Defect Memory**: a persistent "negative knowledge ledger" of recurring translation failures and verified `bad → fixed` pairs, injected strictly causally into subsequent chapters (complementing positive term/summary memory like DELTA).
- **Two ways to run**:
  - Zero-API-cost **Agent Skill** (`SKILL.md` + `scripts/skill_workspace.py`, standard-library only): your coding agent translates, deterministic scripts chunk, gate-check, and merge with a hard refusal on missing chunks.
  - Full **multi-agent API pipeline** (`run_translation.py`) with a free-model config (`config/models_free_glm.yaml`, Zhipu `glm-4-flash` + `glm-4.5-flash`) and cross-provider `fallback` + `extra_body` support.

Quickstart (Skill mode, no API key needed):
```bash
python scripts/skill_workspace.py prepare --input examples/brothers_anderson_excerpt.txt --workdir ./skill_work --era-year 1921
# Have your coding agent follow ./skill_work/TASK_FOR_AGENT.md, then:
python scripts/skill_workspace.py check --workdir ./skill_work
python scripts/skill_workspace.py merge --workdir ./skill_work --output ./output/final.md
```

MIT licensed. Bug reports and public-domain corpora suggestions are welcome via GitHub Issues.
