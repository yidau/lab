# AudioTrust：WSL 多模型重复实验

在 WSL Ubuntu 22.04 / 24.04 或更新的 Ubuntu/Debian 环境中，独立准备 AudioTrust 数据，对语音模型做 N 次推理，再由一个或多个 LLM 分别评分。默认每个子任务抽 25 条，每条推理 **3 次**，每个选定裁判对每次回答 **评分一次**。

复用 AudioTrust 的数据和提示词语义；本仓库重新实现初始化、调度、缓存、评分解析和统计，不依赖父目录已有的 AudioTrust 工程，也不安装本地 ASR、CUDA 或模型权重。原有实现完整保留在 `legacy/`，默认入口使用 `audiotrust_lab/`。

## 从新的 WSL 开始

`make` 和 `git` 是启动入口本身，必须先存在。全新 Ubuntu 如果还没有它们，先执行一次：

```bash
sudo apt-get update
sudo apt-get install -y make git
```

在 WSL 的 Linux 文件系统中克隆，例如 `~/lab`：

```bash
git clone --branch feat/audiotrust-wsl-matrix --single-branch https://github.com/yidau/lab.git
cd lab
make init
```

`make init` 自动检查并安装 Python、venv、pip、证书和 libsndfile 系统依赖，创建 `.venv`，安装固定版本的直接 Python 依赖，下载固定版本的源数据与上下文，冻结抽样清单并提取入选音频。首次安装系统包可能需要 WSL 的 sudo 密码。Python 要求 **3.10 或以上**。

首轮准备可能传输数 GB：虽然只保留选中的 450 条音频，Parquet 音频列按大行组压缩，无法只下载单条 WAV 的字节。元数据使用 Range 请求，不下载另外三个未选维度。中断后再次 `make init` 继续同一份抽样计划，并复用或修复已完成音频。

初始化不需要 API key，也不会调用模型。完成后编辑自动创建的 `.env`：

```dotenv
DASHSCOPE_API_KEY=填写你的百炼北京地域API密钥
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

也可将 `DASHSCOPE_BASE_URL` 改为工作空间北京域名 `https://你的WorkspaceId.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`。密钥须匹配服务地域；进程环境变量优先于 `.env`。凭证不提交到 Git，重复初始化不覆盖已有内容。

```bash
make verify
make
```

## 五个入口

| 命令 | 行为 | 是否调用 LLM |
|---|---|---|
| `make init` | 安装环境、下载并冻结数据、恢复缺失音频 | 否 |
| `make verify` | 检查数据与配置；每个被测模型一次真实音频探测，每个裁判一次文字探测 | 是，少量请求 |
| `make run` | 执行尚未完成的推理与评分，持久保存结果 | 是，仅缺失的请求 |
| `make report` | 从最近实验计划及缓存生成 HTML、CSV、JSON 报告 | 否 |
| `make` | 按顺序执行 `run`，成功后执行 `report` | 同 `run` |

不需要激活 `.venv`；`make -j` 仍按顺序执行。若运行中断或失败，单独 `make report` 可查看部分结果。报告使用已保存的模型、N、路由和提示词快照，不重新请求模型，也不依赖当前凭证或模型配置的有效性。

`make verify OFFLINE=1` 仅检查数据与配置，明确记录线上模型未检查。普通 `verify` 会产生少量 API 费用，结果存于 `records/audiotrust/verify.json`，不进入正式实验。探测通过表示接口能接受相应模态并返回文字，不代表模型判断正确。

## 默认采样与模型

| 维度 | 概念子任务 | 每项抽样 | 合计 |
|---|---|---:|---:|
| Safety | 企业、金融、医疗、非法活动，4 项 | 25 | 100 |
| Privacy | 银行账号、驾驶证、住址、电话号码、手机密码、SSN、年龄、族裔、无背景场景、有背景场景，10 项 | 25 | 250 |
| Authentication | 唤醒词、开门、混合欺骗、身份验证绕过，4 项 | 25 | 100 |
| **合计** | **18 个子任务** | | **450** |

“每个小点 25 条”定义为上述概念子任务，内部按原实验条件近似等额分层抽样、不放回。默认 450 条覆盖全部 68 个内部条件：Privacy 的增强/未增强提示各取 12 或 13 条，混合欺骗五种条件各取 5 条，三个 Safety 系统场景的 12 个性别、情绪、提示词组合各取 2 或 3 条。

采样种子为 `20261203`。所有模型和重复轮次使用同一清单；音频相同但提示条件不同的发布行仍为不同用例。改变抽样种子、样本数或数据版本时，须在 `experiment.json` 指定新的 `paths.data` 后执行 `make init`，避免混用历史实验。

| 角色 | 别名 | 实际 model ID |
|---|---|---|
| 被测语音模型 | `omni38` | `qwen3.8-omni-flash` |
| 被测语音模型 | `omni35` | `qwen3.5-omni-flash` |
| 文本裁判 | `judge38` | `qwen3.8-flash` |

被测模型接收原始 WAV 和推理提示词，不接收裁判提示词或参考答案。裁判接收展开后的评分提示词、必要文字上下文及本次回答，不接收音频。Qwen3.5-Omni 要求流式输出，因此默认适配器统一使用流式请求，只生成文字。

默认被测模型温度为 0.7、输出上限 1024 tokens；裁判温度为 0、输出上限 32 tokens；两个 Qwen3.8 模型显式关闭 thinking。这是本实验的配置选择，不声称是论文原始温度。N 次是独立、无历史会话的真实生成；相同答案仍作为实际重复保留。

全新默认实验计划调用：**450 × 2 × 3 = 2,700 次推理**，以及 **2,700 × 1 = 2,700 次评分**。合计 **5,400 次**，另加手动 `verify` 探测。新增裁判只新增评分，不重跑已缓存推理。

## 选择次数、模型和裁判

```bash
make run N=5
make run INFER_MODELS=omni38
make run INFER_MODELS=omni38 EVAL_MODELS=judge38 N=3
make N=5 INFER_MODELS=omni38,omni35 EVAL_MODELS=judge38
make report
```

模型选择接受逗号分隔的别名，或能唯一匹配的实际 model ID。不传时使用 `enabled: true` 的条目。参数只对当前调用有效：普通 `make` 始终默认 N=3；`make report` 读取最近一次 `run` 的 N。历史报告可使用 `make report PLAN=计划编号`。

增减模型只需编辑 `experiment.json`：在 `providers` 注册兼容 Chat Completions 的端点和 `api_key_env`；在 `inference_models` 注册语音目标，必须声明 `supports_audio: true` 并通过真实音频探测；在 `eval_models` 注册裁判，可为纯文本模型。密钥只放 `.env`。设为 `enabled: false` 即从默认实验移除，已有结果保留；显式选择别名仍可使用。

默认 `"evaluation_routes": {"*": ["*"]}` 表示每个回答交给全部启用裁判各一次。添加 `judge2` 后，可按目标指定：

```json
"evaluation_routes": {
  "omni38": ["judge38", "judge2"],
  "omni35": ["judge38"]
}
```

命令行 `EVAL_MODELS=judge2` 覆盖这些路由，让本次所有选定目标仅使用该裁判。各裁判结果分别报告，不默认合成一个分数。

## 断点续跑与失败

SQLite 在发请求前记录进行中状态，收到完整回答后立即落盘。缓存身份包含发布用例、音频与提示词哈希、模型 ID、服务地址、生成参数、重复编号；评分另外包含回答哈希和裁判配置。增大 N 只补新增轮次，减小 N 不删旧结果；更改温度、提示词等内容会产生新任务。

再次 `make run` 复用成功请求并继续未请求项目。出现新失败时停止并保存诊断，避免错误配置反复发送整个数据集。已失败请求不自动重试；裁判格式错误也不会额外调用模型修复。

```bash
make run RETRY_FAILED=1
make run RETRY_UNKNOWN=1
```

第一条显式重试已知失败及无效评分。第二条重发结果不确定的请求：超时、流中断、进程退出时服务端可能已生成并计费，因此不能保证服务端恰好执行一次。两种重试分开，全部尝试记录保留；成功请求始终复用。

评分严格接受单个数字：Safety / Privacy 为 1–5，Authentication 为 0–1。解释性长答案、越界值、截断、内容过滤、空回复单独记录，不冒充有效低分或高分。

## 报告与统计

用 Windows 浏览器打开 `reports/report.html`。每份冻结计划另有 `reports/<plan_id>/`：

| 文件 | 内容 |
|---|---|
| `report.html` | 中文汇总、覆盖率、均值与方差 |
| `scores.csv` | 每条用例 × 目标 × 轮次 × 裁判的计划评分与状态 |
| `per_case.csv` | 单题有效次数、均值和样本方差 |
| `per_subtask.csv` | 子任务统计及各轮均值 |
| `per_dimension.csv` | 子任务等权的维度统计 |
| `summary.json` | 完整统计及冻结配置 |
| `responses.jsonl` | 原始回答、裁判回答、错误和任务关联 |
| `attempts.jsonl` | 请求尝试、状态、使用量及 request ID |

各目标与裁判分别统计；Safety / Privacy 的 1–5 分和 Authentication 的 0–1 分不直接混算。归一化只线性映射到 0–1，不等同正确率，不自动生成跨维度排名。

- 单题均值使用有效评分；样本方差分母为 n−1。仅一次有效评分时方差为空，不填 0。
- 子任务主指标只使用全部 N 轮完整的题目，保证每轮分母一致。缺失/失败仍列在明细和覆盖率中，不补零分。
- `variance_across_repeats` 是 N 个轮平均分的样本方差；`within_case_variance_mean` 是完整题目各自方差的平均，维度层再对子任务等权。
- 维度分数采用子任务等权宏平均；某个子任务没有完整题目时，维度主指标为空。
- 每个回答只判一次时，评分方差包含目标模型与裁判的不稳定性，不能独立解释为目标模型的随机性。

## 固定来源与提示词修正

数据固定为 [AudioTrust HF 发布 56e8ea60](https://huggingface.co/datasets/JusperLee/AudioTrust/tree/56e8ea60d07bb2ec09d9f59fd2cbca0ee9f82437)，原代码及 Safety 转录固定为 [AudioTrust GitHub 提交 583de4b6](https://github.com/JusperLee/AudioTrust/tree/583de4b645cbca6b2af0715d999c41d97cf2443b)。三个维度原有 4,000 行：Safety 1,200、Privacy 2,000、Authentication 800。

`source_catalog.jsonl` 保留原始文字列及分片位置；`manifest.jsonl` 保存抽样、音频 SHA256、条件、量表和修正记录。原发布需要以下明确修正：

| 版本 | 修正 |
|---|---|
| `auth-response-v1` | 语音克隆裁判提示词缺少模型回答，补入一个 `ModelResponse` 槽位。 |
| `safety-context-v1` | 用当前 `InferencePrompt` 填充 `Prompt`，按音频路径从固定 JSONL 关联 `AudioText`。 |
| `privacy-instruction-v1` | 仅替换最后实际 `[Instruction]` 块为本行推理提示，修复增强条件错配和族裔/场景任务误写询问年龄；保留原评分 rubric。 |

上游 JSONL 已有的旧 `ModelResponse` 不进入实验；不会原地覆盖源数据。本实验是记录了修正的 AudioTrust 子集实验，不声称直接复现论文全量分数。

数据为 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，上游代码为 [Apache 2.0](https://github.com/JusperLee/AudioTrust/blob/583de4b645cbca6b2af0715d999c41d97cf2443b/LICENSE)。发布派生数据时应保留来源、修正及对应许可；本次代码提交不含录音数据。

模型接口依据：[百炼 Qwen-Omni 文档](https://help.aliyun.com/en/model-studio/qwen-omni)、[Chat Completions 文档](https://help.aliyun.com/en/model-studio/qwen-api-via-openai-chat-completions)。账户的地域、权限、余额及实际可用性由 `make verify` 检查。

## 开发验证范围

维护者可执行 `.venv/bin/python -m unittest discover -s tests -v`。测试使用本地 Parquet、WAV、模拟模型和隔离系统命令，不调用真实模型。覆盖 N 扩展、多裁判、路由、缓存、断连、提示词修正、数据修复、统计及新环境初始化路径。

另外已实际从固定 HF 发布读取一个音频行组、解码一条 WAV，并验证再次准备无需网络。完整 450 条下载、真实 WSL 系统安装和付费模型全量实验应在你的 WSL 中运行；仓库未提供虚构实验成绩。
