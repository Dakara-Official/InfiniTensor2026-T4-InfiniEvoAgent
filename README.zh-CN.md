<div align="center">

# InfiniEvoAgent

**100% 本地闭环的边端推理引擎多层级自主进化智能体**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-4338CA?style=for-the-badge" alt="MIT 开源协议" /></a>
  <a href="records/v54_live_pro6000/dashboard.html"><img src="https://img.shields.io/badge/离线仪表盘-141.5KB-0D9488?style=for-the-badge" alt="离线演进仪表盘" /></a>
</p>

**2026 秋季启元人工智能大赛 · 智能体赛道 · 赛题二（边端推理引擎自主进化智能体）**

团队：**河豚姥爷（费肖禹、李昆洋、张宏宇）** · 纯 Python `>=3.10` 标准库 · 零外部云端 API

</div>

---

## 为什么做 InfiniEvoAgent？

在异构边端推理引擎（`InfiniLM` / `InfiniOps`）上构建真正可用的自主优化智能体，长期面临三类核心工程痛点：

1. **跨层级强耦合与易碎修改**：边端显存占用与解码吞吐横跨 Python 调度层、C++/CUDA `csrc/` 算子层与 `xmake.lua` 构建层；人工调优难以跨芯片迁移，而朴素大模型改写极易截断 C++ 文件或破坏贪心解码比特级一致性。
2. **自问自答式闭环与越界风险**：单会话代码智能体容易轻信自身推理叙事、绕过失败门禁、篡改测试脚本，甚至在后台隐式调用外部云端 API。
3. **评测噪声与证据不可验**：GPU 抢占干扰、残留 `.so` 编译产物以及可篡改日志，导致优化幅度与边端显存余量难以独立复现与核验。

**`InfiniEvoAgent` 将 Humanize 评判工程（Judgement Engineering）、KDA 模块化技能（Skills）与 RSIBench-Infra 全栈优化协议融为一体，在 100% 本地回环（`127.0.0.1`）马尔可夫状态机内，以 24 道确定性机械门禁与防篡改 SHA-256 哈希链账本驱动多层级自主进化。**

---

## 核心架构

- **Humanize 评判工程（`infinievo/humanize/`）**：冻结 SHA-256 `PlanContract` 契约，强制执行计划理解预检门禁（Pre-Flight Gate），将全新会话的 **Builder** 与完全隔离的 **Independent Reviewer** 解耦（零 Builder 思维链泄漏），并以 **24 道确定性机械门禁**覆盖大模型乐观误判，未通过即触发原子级 git 与 `.so` 快照回滚。
- **KDA 模块化技能（`skills/`）**：集成模式校验知识库 **`InfiniWiki`**（`8` 张 `L1`/`L2` 硬件与架构卡片 + SHA-256 验签门控的 `L3` 实证卡片蒸馏）、芯片无关性能分析器 **`profiler_report`**（支持 `NVIDIA` / `MetaX` / `Ascend` / `CPU` 四类适配器与多版本 `compare-series` 轨迹对比）以及边端自动调优器 **`edge_autotuner`**（`24GB` / `16GB` / `12GB` 显存合规校验与 `.env` 自动生成）。
- **RSIBench-Infra 全栈优化协议（`infinievo/rsibench/`、`infinievo/edit.py`、`docker/`）**：覆盖 `engine` / `kernel` / `build_runtime` 全部三层，内置 AST 与 C++/CUDA 词法括号守卫的多模式编辑器（`line_range`、`unified_diff`、`search_replace`）、**三维 Pareto `(Speedup, VRAM, Accuracy)` UCB1 档案库**、无干扰交错 A/B 评测（`wait_for_gpu_quiet` → 独占空闲预检）及确定性 OCI 边端镜像层打包。

```mermaid
flowchart LR
    subgraph S1["阶段一 · 基线画像与冻结契约"]
        P["芯片无关性能分析器<br/>observed_engine_config"] --> W["InfiniWiki 知识库<br/>L1 / L2 / L3 实证卡片"]
        W --> C["冻结 PlanContract<br/>plan.json + SHA-256"]
    end

    subgraph S2["阶段二 · 100% 本地 127.0.0.1 多层级 RLCR 闭环"]
        C --> PF["预检门禁<br/>Pre-Flight"] --> B["Builder（独立新会话）<br/>line_range | diff | s/r"]
        B --> LEX["C++ 词法 / AST 校验<br/>+ 增量 xmake 编译"] --> G24["24 道确定性机械门禁<br/>比特一致 Oracle + A/B"]
        G24 --> R["独立 Reviewer<br/>零思维链 · 机械门禁覆盖"]
        R -->|"拒绝 / 门禁未过"| RB["原子级 Git + .so 回滚"] --> PA["三维 Pareto UCB1 档案库"]
        R -->|"COMPLETE + 24/24"| CM["提交 Git + 累积补丁"] --> PA
        PA -->|"调度下一父节点与层级"| PF
    end

    subgraph S3["阶段三 · 知识蒸馏、边端合规与审计"]
        CM --> L3["InfiniWiki L3 卡片蒸馏"]
        CM --> CONF["24 / 16 / 12 GB 显存合规<br/>+ OCI 边端镜像层"]
        L3 --> DASH["零 CDN 离线 HTML 仪表盘<br/>+ SHA-256 哈希链账本"]
        CONF --> DASH
    end
```

---

## 核心实测成果

### 100% 本地 27B 多层级自主演进实测（`NVIDIA RTX PRO 6000 Blackwell`）

由本地零 Torch 的 `QuantTrio/Qwen3.5-27B-AWQ` 在 `http://127.0.0.1:8120` 端到端自主驱动（[`host_ldd.txt`](records/v54_live_pro6000/host_ldd.txt)：`0 libtorch`），在纯净基线 `InfiniLM@3d46cab0`（`Qwen3-8B` BF16）上无人值守执行 12 轮（`113` 条 SHA-256 链式事件、`0` 次输出截断，三层 RSIBench 均完成实机编辑与编译验证：`engine: 4 / kernel: 3 / build_runtime: 2`）：

| 演进代际 | 轮次 | 编辑模式 | 峰值显存（`Qwen3-8B` BF16） | 单路 / 4 并发解码（`tok/s`） | `L` / `T` / `M` | 综合得分 `G` | 三维 Pareto `HV` |
| :--- | :-: | :-: | ---: | ---: | :---: | ---: | ---: |
| `v0_baseline` | 0 | — | `34,660.0 MiB` | `77.79 / 306.41` | `1.0000 / 1.0000 / 1.0000` | **`1.0000`** | `0.010000` |
| `v1_round03`（`852f8bb7`） | 3 | `line_range` | `20,836.0 MiB`（`-39.88%`） | `78.55 / 309.66` | `1.0048 / 1.0104 / 1.2564` | **`1.0845`** | `0.039347` |
| **`v2_round11`（`80f6ed83`）** | **11** | **`search_replace`** | **`16,804.0 MiB`（`-51.52%`）** | **`78.59 / 309.61`** | **`1.0068 / 1.0104 / 1.3841`** | **`1.1208`** | **`0.053445`** |

- **真实两代连续复利演进**：智能体跨 3 个文件同步收敛 `num_blocks: 512 → 128 → 16`（保留 `4,096` token KV 池 `>= 2,048` 预算），两代晋级均全量通过 **24/24 机械门禁 + 独立 27B Reviewer `COMPLETE`** 与 **`6/6` 贪心解码比特级一致**（Pareto 超体积 `+434.4%`，**稳过 `24GB` 边端档位且保有 `+6,543.2 MiB` 余量**）。
- **安全全栈探索**：C++ `kernel` 层修改（`kv_cache.cpp`、`base_linear.cpp`、`w4_marlin_adapter.cpp`）与 `build_runtime` 层修改（`xmake.lua`）均经增量 `xmake` 真实编译验证，未达收益阈值或编译失败时由 `G-PERF-05` / `G-BUILD-01` 精准拦截并原子回滚。直接用浏览器打开零 CDN 离线仪表盘 [`records/v54_live_pro6000/dashboard.html`](records/v54_live_pro6000/dashboard.html)（`141.5 KB`），即可交互式查看 9 轮完整代码 Diff、Pareto 轨迹、显存合规矩阵与 24 道门禁详情。

### 跨厂商洁净室 A/B 复核与四平台边端验证

| 验证维度 | 实测关键指标 | 原始证据 |
| :--- | :--- | :--- |
| **沐曦 C550（64 GiB · 8 对交错 A/B）** | **`G = 1.0999`**（`M = 1.3245`），显存 `34,704 → 18,576 MiB`（`-46.47%`），`8/8` 全胜（`p = 0.0078`），`8/8 × 9/9` 比特一致 | [`records/ab_metax_c550.json`](records/ab_metax_c550.json) |
| **NVIDIA PRO 6000（96 GiB · 8 对交错 A/B）** | **`G = 1.0976`**（`M = 1.3212`），显存 `34,982 → 18,854 MiB`（`-46.10%`），`8/8` 全胜（`p = 0.0078`），`8/8 × 9/9` 比特一致 | [`records/ab_nvidia_pro6000.json`](records/ab_nvidia_pro6000.json) |
| **边端显存档位合规（`24/16/12GB`）** | BF16 R11（`16,804 MiB`）通过 **`24GB` 档位**（`+6,543.2 MiB`）；零 Torch Marlin `W4A16` `Qwen3-8B-AWQ`（`13,281 MiB`、`166.02 tok/s` `2.11×`）通过 **`16GB` 档位**（`+2,283.8 MiB`） | [`conformance_report.md`](records/v54_live_pro6000/conformance/conformance_report.md)、[`w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json) |
| **四平台边端构建与密码学审计** | 零 Torch `Qwen3.5-27B-AWQ`（单路 `52.58` / 4 并发 `174.88 tok/s`，`0` torch）；ARM64 与 x86_64 纯 CPU 构建（`ldd` 零 GPU/Torch）；**`710` 条 SHA-256 链式事件**（C550 `597` + PRO 6000 `113`）；**`162/162` 零告警单测通过** | [`edge_verification_summary.json`](edge/edge_verification_summary.json)、[`records/README.md`](records/README.md) |

---

## 官方模型与边端 `W4` 量化对齐说明

根据 `2026-12-16` 与 `2026-12-22` 智能体赛道官方通知，决赛阶段指定模型为 **`Qwen3.8-27B`**，且边端部署场景支持 **`W4` 量化**。截至本次中期提交，上游 `InfiniLM` 尚未实现 `Qwen3.8-27B` 模型架构，且官方 `Qwen3.8-27B` 权重尚未公开发布。

- **诚实透明的中期实测方案**：本中期阶段采用当前最接近的 27B 混合注意力 `W4A16` 模型（**`QuantTrio/Qwen3.5-27B-AWQ`**，零 Torch Marlin，运行于 `http://127.0.0.1:8120`）完成 100% 本地 27B 多层级自主演进闭环验证，并以 **`Qwen3-8B-AWQ`**（`13,281 MiB`、`166.02 tok/s`，稳过 `16GB` 边端档位且保有 `+2,283.8 MiB` 余量；[`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json)）实证边端 `W4` 量化链路就绪。
- **零代码改动即插即用**：`InfiniEvoAgent` 核心引擎、[`scripts/start_model.sh`](scripts/start_model.sh)（自动探测 `nvidia`/`metax`/`cpu` 并自动附加 `--awq`/`--gptq`）、[`scripts/run_agent.sh`](scripts/run_agent.sh) 与 [`skills/edge_autotuner/`](skills/edge_autotuner/SKILL.md) 均完全模型无关；待上游 `InfiniLM` 合入 `Qwen3.8-27B` 支持及官方权重发布后，仅需替换 `--model-path` / `HOST_MODEL_PATH` 即可一键无缝切换。

---

## 30 秒快速上手

### 1. 一键全量离线验证（无需 GPU，约 `<50 s`）

```bash
# 全量校验 SHA256SUMS.txt（132/132 精确匹配、0 重复）、原文签署 HONOR_CODE.md、Python AST、
# InfiniWiki（8 卡片 0 死链）、162 项零告警单测、双 SHA-256 哈希链（710 事件）及安全合规检查
python3 -B scripts/verify_repo.py
pytest -q -W error
```

### 2. 标准三脚本入口（`install.sh` → `start_model.sh` → `run_agent.sh`）

```bash
# 第一步：校验纯 Python AST、KDA 模块化技能及全部 162 项测试
bash scripts/install.sh

# 第二步：启动 100% 本地回环 InfiniLM 服务（自动识别 nvidia/metax/cpu 与 --awq/--gptq）
HOST_INFINILM_DIR=/path/to/host_infinilm \
HOST_ENGINE_INSTALL=/path/to/infini_deps \
HOST_MODEL_PATH=/path/to/QuantTrio-Qwen3.5-27B-AWQ \
GPU_ID=0 REQUIRE_ZERO_TORCH=1 bash scripts/start_model.sh

# 第三步：运行多层级 RLCR 自主进化闭环并自动验签 SHA-256 哈希链
bash scripts/run_agent.sh \
  --target-repo /path/to/clean_infinilm_3d46cab0 \
  --deps-prefix /path/to/infini_deps \
  --model-path /path/to/Qwen3-8B \
  --output-dir /tmp/infinievo_live_run \
  --rounds 12 --layers engine,kernel,build_runtime --require-zero-torch
```

> **单卡一键全流程复现**：执行 `HOST_INFINILM_DIR=... HOST_MODEL_PATH=... TARGET_REPO=... TARGET_DEPS_PREFIX=... TARGET_MODEL_PATH=... ROUNDS=12 OUTPUT_DIR=/tmp/infinievo_campaign bash scripts/run_multilayer_pro6000.sh`，自动拉起本地 27B 宿主服务、执行 12 轮多层级进化、蒸馏 `L3` 知识卡片、评估 `24/16/12GB` 显存合规并生成离线 `dashboard.html`。

### 3. 子系统独立离线核验

```bash
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v54_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records
python3 -B scripts/render_dashboard.py --run-dir records/v54_live_pro6000 --out /tmp/infinievo_dashboard.html
```

---

## 仓库目录一览

```text
InfiniEvoAgent/
├── infinievo/                        # 纯 Python 无环核心包（零外部云端 SDK）
│   ├── backend.py                    # 严格 127.0.0.1 回环客户端 + 代理与重定向剥离
│   ├── cli.py                        # 统一命令行入口：run / verify-chain / verify-ab / wiki / autotune
│   ├── edit.py                       # 多模式编辑器（line_range / unified_diff / search_replace）+ C++ 词法守卫
│   ├── evo_cpp_prof.cpp              # 轻量级原生 C++ 计时探针
│   ├── _guard/                       # 子进程非回环 socket.connect 阻断防火墙
│   ├── humanize/                     # PlanContract、PreFlight 门禁、24 道机械门禁、RLCR 状态机、SHA-256 账本
│   └── rsibench/                     # 三层动作空间、三维 Pareto UCB1 档案库、洁净室交错 A/B 评测
├── skills/                           # KDA 模块化技能（SKILL.md + 纯 Python 执行引擎）
│   ├── infini_wiki/                  # 8 张 L1/L2 硬件与架构知识卡片 + L3 实证卡片蒸馏器
│   ├── profiler_report/              # 四平台性能适配器（NVIDIA / MetaX / Ascend / CPU）+ compare-series
│   └── edge_autotuner/               # 24/16/12GB 显存合规套件与边端 .env 配置生成器
├── docker/                           # 确定性 OCI 边端镜像层打包（Dockerfile.edge、build_oci_layer.sh）
├── edge/                             # 硬件探测、跨后端编译、部署验收脚本、5 套边端配置与 W4 算子清单
├── scripts/                          # 标准三脚本（install.sh / start_model.sh / run_agent.sh）与全流程工具
│   ├── install.sh                    # AST、KDA 技能与 162 项测试一键校验
│   ├── start_model.sh                # 自动识别 nvidia/metax/cpu 的本地回环服务启动器（支持 W4 与零 Torch）
│   ├── run_agent.sh                  # 标准命令行/环境变量自主进化入口 + 自动哈希链验签
│   ├── run_multilayer_pro6000.sh     # 单卡多层级自主进化与离线仪表盘一键流水线
│   ├── render_dashboard.py           # 零 CDN 离线 HTML/SVG 仪表盘生成器
│   └── verify_repo.py                # 一键离线仓库完整性、SHA-256 账本、Wiki 与单测验证器
├── records/                          # 标准证据索引目录（详见 records/README.md）
│   ├── v54_live_pro6000/             # PRO 6000 本地 27B 两代复利实测（113 事件、9 轮 Diff、dashboard.html）
│   ├── trajectory.jsonl              # 沐曦 C550 597 事件 SHA-256 账本（含 trajectory.sha256 与 22 轮汇总）
│   ├── ab_metax_c550.json            # 沐曦 C550 洁净室 8 对交错 A/B 原始实测（G=1.0999，p=0.0078）
│   ├── ab_nvidia_pro6000.json        # NVIDIA PRO 6000 洁净室 8 对交错 A/B 原始实测（G=1.0976，p=0.0078）
│   └── w4_qwen35_readiness.json      # 零 Torch Marlin W4A16 与 qwen3_5 就绪实测数据
├── artifacts/                        # final_cumulative.patch、分步补丁、洁净室应用日志与依赖溯源补丁
├── tests/                            # 162 项零告警单元与集成测试（pytest -q -W error）
├── docs/REPORT.md                    # 完整技术架构、24 道门禁规范、统计显著性表与防作弊证明
├── README.md / README.zh-CN.md       # 中英双语完整项目说明
├── HONOR_CODE.md                     # 原文完整签署的大赛诚信承诺书
├── REFERENCE.md                      # 满足全部 6 项必填字段的外部开源资源披露与人工复核表
├── SHA256SUMS.txt                    # 全仓库 132 文件 SHA-256 校验清单（0 重复文件）
└── LICENSE                           # MIT 开源许可证
```

---

## 延伸阅读

- **[完整技术与验证报告](docs/REPORT.md)** — 详述 `Humanize × KDA × RSIBench-Infra` 架构、24 道机械门禁清单、12 轮本地 27B 实测明细、双平台 8 对交错 A/B 统计检验及防作弊证明。
- **[交互式离线演进仪表盘](records/v54_live_pro6000/dashboard.html)** — 零 CDN 独立单文件 HTML（`141.5 KB`），内置 3 张矢量 SVG 图表、9 轮语法高亮代码 Diff、`24/16/12GB` 边端合规表与 SHA-256 链校验徽章。
- **[实测证据与哈希链索引](records/README.md)** — 索引 [`records/v54_live_pro6000/`](records/v54_live_pro6000/README.md)（`113` 事件）以及跨厂商沐曦 C550 / NVIDIA PRO 6000 档案（`597` 事件 + `22` 轮历史汇总）。
- **[四平台边端部署指南](edge/README.md)** — 覆盖硬件自动探测、`InfiniRT`/`InfiniOps` 跨后端编译（`CUDA`、`MACA`、`ARM64`/`x86_64` 纯 CPU）与 `W4` 量化实践。
- **[KDA 模块化技能规范](skills/infini_wiki/SKILL.md)** — 查阅 [`infini_wiki`](skills/infini_wiki/SKILL.md)、[`profiler_report`](skills/profiler_report/SKILL.md) 与 [`edge_autotuner`](skills/edge_autotuner/SKILL.md) 技能定义。

---

## 合规声明、协议与致谢

- **竞赛诚信与可审计性**：完整原文签署 [`HONOR_CODE.md`](HONOR_CODE.md)，外部资源按全部 6 项必填字段披露于 [`REFERENCE.md`](REFERENCE.md)，全仓 132 个文件由 [`SHA256SUMS.txt`](SHA256SUMS.txt) 100% 校验覆盖（`0` 重复）。所有自主进化运行均严格锁定本地回环 `127.0.0.1`，零外部云端 API、零硬编码作弊补丁。
- **开源协议**：本项目基于 **[MIT License](LICENSE)** 开源。
- **致谢**：基于 [InfiniTensor](https://github.com/InfiniTensor) 开源生态（[InfiniLM](https://github.com/InfiniTensor/InfiniLM)、[InfiniCore](https://github.com/InfiniTensor/InfiniCore)、[InfiniRT](https://github.com/InfiniTensor/InfiniRT)、[InfiniOps](https://github.com/InfiniTensor/InfiniOps)、[InfiniCCL](https://github.com/InfiniTensor/InfiniCCL)）构建，并参考了 [PolyArch/humanize](https://github.com/PolyArch/humanize)、[NVlabs/kda](https://github.com/NVlabs/kda) 与 [RSIBench-Infra](https://arxiv.org/abs/2611.24395) 的公开研究方法论（未拷贝任何上游代码，详见 [`REFERENCE.md`](REFERENCE.md)）。
