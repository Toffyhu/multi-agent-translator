---
name: literary-translator
description: 面向文学作品的英中翻译与译后编辑工作流，强调作者声音契约、时代语域护栏、源文锚定再创、确定性段落质量门槛与零丢失合并。当用户要求翻译小说/散文/公版经典、降低翻译腔、保留作者风格或避免当代网络梗穿越时使用。支持零 API Key 的宿主 Agent 模式与多智能体 API 流水线模式。
---

# Literary Translator Skill — 作者声音与时代语域优先的文学翻译

## 适用场景
- 英文小说、短篇故事、散文、哲学随笔、公版经典的英→中文学翻译。
- 已有译文需要去翻译腔、修正时代语域错位、消除段落质量波动、统一术语。
- 用户希望保留原作者句法节奏与时代质感，而不是被“通用顺滑网文腔”同质化。

## 两种工作模式

### 模式 A：宿主 Agent 直译模式（推荐零成本路径，无需任何 API Key）

你（宿主 Agent）直接承担翻译与再创；仓库脚本只做确定性切块、声音契约计算、质量门槛与合并，不调用任何外部 API。

前置条件：只需 Python 3.11+（脚本通过文件级/惰性加载使用 `src/utils` 下的纯标准库工具，无需安装 `agent-core` 或配置模型 Key）。

1. **准备工作区**（在仓库根目录执行）：

   ```bash
   python scripts/skill_workspace.py prepare \
     --input /path/to/english_text.txt \
     --workdir ./skill_work \
     --chunk-words 700 \
     --author "Sherwood Anderson" \
     --era-year 1921 \
     --style "贴合作者原声的文学中文"
   ```

2. **读取任务书**：打开 `<workdir>/TASK_FOR_AGENT.md` 与 `<workdir>/manifest.json`，严格按其中的“作者声音契约”和分块清单逐块翻译，把每块译文写入 `<workdir>/translations/<chunk_id>.txt`。
   - 每次翻译一块，不要跨块合并或丢弃内容。
   - 严格保留原文空行段落边界；数字、人名、事实一一对应。
   - 禁用时代语域红线词汇（除非源文本身年代相符）；禁止“译者注/译文如下”等元话语。
   - 长文本分多次写入文件，不要试图在一次输出里硬塞整本书。

3. **确定性门槛自检与定向修订**：

   ```bash
   python scripts/skill_workspace.py check --workdir ./skill_work
   ```

   - 阅读 `<workdir>/reports/translation_chunk_XXX.json` 的 `issues` 与 `era_slang`。
   - 仅对未通过块做针对性修订（最多 2 轮）；若确认门槛对文学修辞属误伤，将精修稿写入 `<workdir>/finals/<chunk_id>.txt` 作为定稿覆盖。
   - 再次运行 `check` 确认改善。

4. **零丢失合并交付**（有任何分块缺失会直接拒绝合并，绝不静默漏章）：

   ```bash
   python scripts/skill_workspace.py merge --workdir ./skill_work --output ./output/译文.md
   ```

   合并报告在 `<workdir>/merge_report.json`（含段落通过率、字符比、网络梗命中数）。

### 模式 B：多智能体 API 流水线模式（自动并行多版本再创与融合）

适合用户明确要求全自动跑完整出版社式多 Agent 流水线、且已配置模型 API Key 时：

```bash
# 仅需智谱免费 Key 的起步配置
export ZHIPU_API_KEY="你的智谱Key"
python run_translation.py --file /path/to/english.txt \
  --title "作品名" --author "作者" \
  --models-config config/models_free_glm.yaml --output ./output
```

## 翻译审美原则（优先级从高到低）
1. **事实完整与逻辑关系准确**：不漏译、不篡改因果与指代，英文原文是事实最终依据。
2. **作者声音连续**：句长长短交替、叙述与对白比例、克制或丰沛的修辞密度贴合作者原声；避免“单句惊艳、整段跳戏”的拼接感。
3. **中文自然而非网文化**：用动词驱动与自然语序化解欧式长句，但不靠网络热梗、夸张语气词或括号注释讨好读者。
4. **时代语域一致**：1920 年代的美国中西部故事不应出现 2020 年代中文互联网黑话；历史语域错位属于严重文体事故。
