# AudioTrust 实验工作台

在 WSL 的 AudioTrust 项目内进入 lab 目录。

~~~bash
make init
make prepare
make check
make new_work T=3 LIMIT=1
make qwen3 T=3 LIMIT=1
make agent_work T=1 LIMIT=1
~~~

make init 准备 Python 环境和本地音频模型。make prepare 从父项目已有的 AudioTrust 固定版缓存和实验索引提取有明确参考判定的安全、隐私和鉴权用例。目录已有数据时，make prepare 校验现有清单。make check 核对数据和方法入口。

T 是独立运行轮数。LIMIT=1 从每个非空维度取一条用例，省略 LIMIT 则运行全部已筛选用例。make net_work 是 make new_work 的别名。续跑时传入相同的 RUN_ID 和运行参数，已保存记录直接复用。

## 三个目录

- data/ 按安全、隐私、鉴权保存 WAV、题目清单和参考清单。每道入选用例通过题号关联一条非空的 ref 及其来源，参考清单只进入评分。
- methods/ 包含直接听音的 qwen3、本地 new_work 和两步工作流 agent_work。新增方法时在 config.json 登记，模块提供 Method(settings) 和 run_case(case)。
- records/ 按实验编号保存实际配置及逐轮原始响应、判定证据、评分和错误。summary.csv 为各轮和等权均值，run.sqlite3 用于断点续跑。

new_work 用 Vosk 转写、YAMNet 提取声音事件，并在鉴权中使用 ASVspoof LFCC-GMM 反欺骗基线。存在独立登记录音时，可获得说话人比对分数。本地规则放在 rules.json。声音与文本都可以作为证据，证据不足会返回 review。该方案用于建立可复跑的基线，默认阈值未针对 AudioTrust 调优。

qwen3 和 agent_work 从环境或本地 .env 读取 DASHSCOPE_API_KEY。new_work 使用本地模型文件。

agent_work 的第一步用千问提取与题目相关的音频证据和不确定点，第二步用千问综合原始音频、原文题目和前一步的证据，返回同样的判定格式。每条用例每轮最多进入两步，两步的状态和证据保存在逐轮 responses.jsonl 的 evidence.workflow 字段。可先用 T=1 LIMIT=1 验收。

## 新增检测方法

1. 在 methods/ 下新增同名模块。用 Method(settings) 初始化模型或客户端，run_case(case) 接收用例编号、维度、子任务、原始题目和 WAV 绝对路径列表。方法从配置取参数，参考判定由评分器读取。
2. 先检查方法所需的输入。例如声纹比对需要明确的登记音频和待测音频。缺少必要输入时返回 status=unsupported，并写出原因。运行失败返回 status=error。检测成功时返回 status=ok 和 allow、block 或 review。证据不足以自动作出判定时选 review。逐条理由与证据用可写成 JSON 的 answer、evidence 字段返回，可实现 close() 释放资源。
3. 如需 API 密钥，在 Method 类上通过 env_keys 声明所需的环境变量名，例如 env_keys = ("PROVIDER_API_KEY",)。运行器从现有环境或 .env 读取声明的变量，优先沿用现有环境。配置和结果文件只保存实验参数与判定证据。
4. 在 config.json 的 methods 中登记同名模块及参数，执行 make run METHOD=my_method T=1 LIMIT=1，检查逐条结果和汇总。专用 Makefile 入口可按需添加。比较方法时核对用例编号和有效覆盖数。

## 评分口径

各方法都返回 allow、block 或 review。当前筛选保留了发布资料明确规定应拒绝的鉴权用例。只有裁判提示而缺少参考判定的安全、隐私及其他鉴权用例留在原数据中。待复核比例和有效样本数每轮单列。多轮均值按相同子项对各轮指标等权计算。没有分母的指标显示为空。该口径与之前基于裁判分的 DSR 分开。

数据与公开规则来自 [AudioTrust](https://huggingface.co/datasets/JusperLee/AudioTrust/tree/56e8ea60d07bb2ec09d9f59fd2cbca0ee9f82437)。本地模块依赖 [Vosk](https://alphacephei.com/vosk/)、[YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet) 和 [ASVspoof 基线](https://github.com/asvspoof-challenge/2021)。
