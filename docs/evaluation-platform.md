# OCR 评测平台：架构、使用与设计取舍

## 定位与重构边界

使用者是测试工程师与 OCR/解析开发者。要回答：改动后哪里退化了、哪些失败修复了、执行失败有没有被指标掩盖、任务中断后能否继续。

这次采用增量重构：从分散脚本上提独立 `evaluation/` 核心，以任务和逐样本结果作为公共对象。CLI、HTTP 和工作台共享核心，不各自实现评测。复用 `app` 中现有解析器与 OCR 适配，不复制业务逻辑。旧评测脚本复用字段规范化逻辑，其历史 CSV 与指标口径继续保留。

本次已实现字段回归任务，不宣称已将全部 AI/CTE/审核规则专项评测迁入新框架，也未改变之前的审核策略。原有单据审核界面是被测应用；评测工作台是开发测试工具。二者权限复用，但数据目录分离。

```mermaid
flowchart TD
    UI[管理员评测工作台] --> API[管理员 API / CSRF]
    CLI[命令行 / CI] --> S[评测生命周期]
    API --> S
    S --> D[校验数据 / 冻结输入 / 配置指纹]
    S --> W[单机执行锁]
    W --> P[独立 OCR 子进程 / 超时 / 取消]
    P --> A[回放 / Mock / Paddle 适配]
    A --> B[复用现有字段解析器]
    B --> R[逐样本原子保存]
    R --> M[指标 / 样本与字段对比]
    M --> UI
    M --> CLI
```

## 模块与依赖

| 模块 | 责任 | 不负责 |
| --- | --- | --- |
| `dataset.py` | 显式合成数据、必填真值、重复路径、路径边界、快照校验 | 改标注、替缺失观测联网补录 |
| `adapters.py` | 执行模式转换、当前解析器调用、OCR 实例生命周期 | 用旧快照中的 parsed_fields 代替当前输出 |
| `metrics.py` | 字段规范化、分母定义、逐样本/逐字段对比 | 执行模型、修改基线 |
| `store.py` | 原子 JSON 写入、跨进程 OS 锁、任务读取 | 分布式锁、跨机器协调 |
| `service.py` | 创建、执行、恢复、取消、超时、指纹检查 | Web 会话或界面逻辑 |

`evaluation` 不依赖 HTTP、用户数据库或 CTE。HTTP 调用现有管理员鉴权和 CSRF；运行目录由服务端环境配置，客户端不能提供任意文件路径或任意命令。

## 数据模型与一致性

每个任务目录包含：

```text
<run_id>/
  manifest.json             # 创建时冻结的输入、参数、版本与指纹
  state.json                # 任务状态、更新时间、任务级异常类型
  results/<sample_id>.json  # 每张样本的真实输出、匹配情况或异常类型
  cancel.request           # 协作取消请求
  dispatch-<token>.json     # Web 启动回执
  worker.log               # Web 启动进程的输出
```

- 样本身份使用规范化图片路径的摘要，而不是 `sample_id`：同一底图的正常、模糊、反光版本可以有相同业务 ID，但属于不同观测。
- 数据指纹覆盖图片摘要、真值、证件类型和分组；比较允许更换 OCR 观测，但不允许悄悄更换题集或答案。
- 回放将原始 OCR 文本冻结在 manifest 中，重新运行当前解析器；不依赖图片存在，也不联网回退。
- Mock/Paddle 创建时记录图片 SHA256，执行前重验。图片改变记为执行错误。
- 代码/运行环境指纹覆盖评测模块、解析器、OCR 适配、Python、操作系统和 Paddle 包版本。恢复时不一致就拒绝，要求新建任务。
- 指纹用于检测意外漂移，不是防止本地用户恶意篡改文件的签名。
- 文件采用同目录临时文件、flush/fsync、原子 replace，避免读到半个 JSON。没有多文件事务；恢复以已提交的样本文件为准。
- 所有输入只允许显式合成数据。数据报告包含合成字段明文，不应指向真实客户证件。

## 状态机与执行设计

```mermaid
stateDiagram-v2
    [*] --> pending: 创建并冻结输入
    pending --> running: 获得执行锁
    running --> completed: 所有样本已记录
    running --> failed: 初始化失败 / 超时 / 子进程异常
    running --> cancelled: 取消 / Ctrl+C
    failed --> running: 同版本恢复
    cancelled --> running: 同版本恢复
    completed --> running: 显式重试执行错误
```

只有一个本地执行槽位，没有自动排队。锁由操作系统持有，进程退出会释放。API 启动独立 CLI 进程，worker 获取锁后写启动回执；冲突返回 409。5 秒内没收到回执则返回 202/pending，只代表请求已提交，不能视为已执行。

执行进程使用 spawn 创建 OCR 子进程，一个任务只初始化一次引擎，逐样本通过管道传递。每次初始化/样本响应均有超时（默认 120 秒，可配置 0.1–600 秒），超时会终止子进程，任务失败而已完成结果保留。取消每约 100ms 检查一次，随后终止子进程；不是仅取消 Future 而让推理继续后台占资源。

单张图片异常记录为 error 后继续；模型初始化失败直接使任务失败。默认恢复跳过全部已提交结果，包括 error；`--retry-errors` 显式重试 error，mismatch 不会通过盲目重试变绿。需要修改解析器时应新建任务做对比。

如果宿主被强制杀死，state 文件可能保留 running；没有 worker 持锁时读取会显示 interrupted，可在页面或 CLI 恢复。其他任务持锁期间无法区分旧 running 是否已中断，需等执行槽位释放。OS 锁仍会防止并发执行。不承诺断电事务性、自动后台恢复或 exactly-once 推理：未提交结果的样本可能重算，已提交结果不会重复计数。硬杀宿主时仍需检查是否遗留 OCR 子进程。

## 指标与比较口径

- `execution_coverage` =（passed + mismatch）/ 全部计划样本。
- `sample_exact_accuracy` = 全部要求字段均正确的样本数 / 全部计划样本。
- `field_accuracy` = 正确字段数 / 全部计划字段数。
- error 与尚未处理样本不会被丢出分母；未完成任务的准确率是进度值，不能作为最终质量结论。
- completed 只表示执行结束，即使所有样本错误也不能解释为测试通过。

比较要求两次任务 completed、数据指纹和指标版本相同、样本集合相同。输出新增失败、已修复、持续正确、持续失败、执行错误；另外逐字段检查退化，避免“姓名仍错、卡号新增错误”被持续失败掩盖。执行错误不会假装成业务回归或修复。

比较门禁只判断新增退化与执行错误；持续失败仍展示，但不会自动认定为新增回归。独立运行的全正确门禁更严格。两者不能混用。

## 操作入口

```powershell
conda activate bank
python -m scripts.evaluation create --mode replay --doc-type bank_card --quality-type blur --limit 100
python -m scripts.evaluation run <id>
python -m scripts.evaluation run <id> --retry-errors
python -m scripts.evaluation show <id>
python -m scripts.evaluation list
python -m scripts.evaluation cancel <id>
python -m scripts.evaluation compare <baseline_id> <candidate_id>
```

默认数据：`data/annotations/labels.json`、`data/annotations/ocr_outputs.json`。默认任务目录 `reports/evaluation-runs`；CLI `--store`（放在子命令前）或环境变量 `EVALUATION_RUNS_DIR` 可修改，API 使用环境变量。

首次使用优先 replay。mock 只用于流程验证，其固定文字不会匹配整套数据。paddle 必须提前具备对应运行环境和模型；本次功能测试不代表真实引擎质量已验证。

| API | 用途 |
| --- | --- |
| `POST /api/evaluations` | 创建，参数 mode/doc_type/quality_type/limit/timeout |
| `GET /api/evaluations` | 最近任务，limit 1–100 |
| `GET /api/evaluations/{id}` | 状态、汇总、输入版本信息 |
| `POST /api/evaluations/{id}/start` | 启动/恢复，可选 retry_errors |
| `POST /api/evaluations/{id}/cancel` | 请求停止当前运行；再次明确启动会清除旧请求 |
| `GET /api/evaluations/{id}/results` | offset/limit 分页结果 |
| `GET /api/evaluations/compare?before=...&after=...` | 严格相容性校验后的对比 |

全部接口要求管理员；写接口额外要求当前会话的 `X-CSRF-Token`。网页入口 `/admin/evaluations`，旧登录跳转不变，审核记录导航加入入口。

CLI `run`：0 全正确，1 字段不匹配，2 执行错误/未完成/非法输入。`compare`：0 无新增退化与执行错误，1 门禁不通过，2 输入不可比。报告用 stdout JSON，退出码用于 CI；没有自动晋级 baseline。

## 与已有系统的关系及后续边界

现有 `evaluate_ai_review`、CTE、变异测试保持独立：它们的输入、成本、判据不相同，不为统一入口强行抽象成一个万能执行器。未来可以增加明确的任务类型适配，但先为每类定义稳定的结果契约与超时策略。

暂不引入数据库、队列、多机 worker 或通用插件装载。文件存储适合当前几千样本的单机工具；列表/结果查询目前需要读取任务结果文件，任务数和并发使用量显著增长后才考虑索引与持久化迁移。Paddle 权重内容尚未单独做摘要，包版本不能证明外部缓存权重一致。

目前统一的是字段评测，不是银行业务真实性验证。之前发现的 AI 改判防线、卡号/有效期语义校验以及上传限制差异不因这次架构重构自动解决，应单独按业务口径修复并验证。

## 面试如何讲

先讲需求：开发者修改规则后，需要批量定位新增失败，不能靠人工翻图。

再讲自己的开发决策：把评测做成与 Web 无关的核心，CLI 与 API 共用；用独立进程控制推理超时；逐样本原子保存支持恢复；用输入和版本指纹避免不同版本混跑；在指标和退出码中明确区分执行错误与业务不匹配。

最后演示两次运行对比，展示一个字段退化如何被门禁捕获。不要把合成数据结果说成真实银行业务收益，也不要把单机工具说成分布式平台。

## 本次验证（2026-10-24）

- `bank` Python 环境全量 `python -m pytest -q --tb=short`：**1664 passed**，120.76 秒。输出见 `reports/test-artifacts/evaluation-full-regression.txt`。
- 新核心及相关门户/旧评测脚本定向测试：44 passed。新增测试覆盖进程执行、已提交结果不重写、中断恢复、指纹漂移、数据校验、指标分母、字段级退化、执行锁、超时、管理员/CSRF 和静态资源 MIME。
- 本地浏览器在独立用户数据库与运行目录上完成登录、创建、启动、查看结果、两次运行对比。正常合成银行卡快照两次均 100/100，无新增退化。
- CLI 模糊合成银行卡快照 100 张：49 完全匹配、51 不匹配、0 执行错误，字段正确率 63.33%，**退出码 1**；这证明完成状态不会掩盖质量不通过。输出见 `reports/test-artifacts/evaluation-blur-smoke.json`。
- 桌面 1440px 与移动端 390px 页面已截图检查，截图位于 `reports/test-artifacts/evaluation-ui/`。窄屏结果表局部横向滚动。
- 初次全量测试中 22 项静态资源失败由受限 Windows 注册表读取引起，新增 `PortalStaticFiles` 使用明确 MIME 类型后解决，并验证 ETag 304 仍有效。
- 本次没有下载/执行真实 PaddleOCR 模型，也没有真实 LLM 或企业微信端到端验证。回放只证明当前解析器对已录制 OCR 文本的表现。
