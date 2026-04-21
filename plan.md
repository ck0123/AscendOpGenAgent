# Adaptive Search 迁移方案 — 从 AKG Agents 到 AscendOpGenAgent

## 1. 背景与目标

### 1.1 现状

- **AKG Agents** 中的 Adaptive Search 基于 Python asyncio + LangGraph 实现，包含 UCB 父代选择、异步任务池、SuccessDB、灵感采样等核心机制
- **AscendOpGenAgent** 是纯 OpenCode/Claude Code 驱动的算子生成项目，已有完整的 Triton-Ascend 算子生成流水线（kernel-designer → kernel-generator → kernel-verifier → latency-optimizer）

### 1.2 目标

将 Adaptive Search 的核心逻辑迁移到 AscendOpGenAgent，利用 OpenCode 的 `Task` 工具原生并行能力，实现**多 NPU 并发的进化搜索**，生成高性能 Triton Ascend 算子。

### 1.3 核心原则

- **不重写，复用优先**：复用 AscendOpGenAgent 现有的 skill（kernel-generator、kernel-verifier 等）
- **固定逻辑最大化**：所有策略逻辑（UCB、灵感采样、停止条件、收敛检测）封装为独立 Python CLI 脚本，主 Agent 只做极薄编排
- **Agent 做编排**：主 Agent 只做 读 JSON → 启动 Task → 等结果 → 调脚本，不做任何策略决策
- **Subagent 极简**：每个 subagent 只做 生成→验证→benchmark→写 result.json，无循环、无 Conductor、不重试

---

## 2. 架构设计

### 2.1 整体架构

```
adaptive-search 主 Agent (极薄编排层)
│
├── [串行] Phase 0: 参数确认
├── [串行] Phase 1: 任务构建 (op-task-extractor skill)
├── [串行] Phase 2: 算法设计 (kernel-designer skill → sketch.txt)
│
├── [串行] bash: search_engine.py init → 创建目录 + search_db.json
│
├── [串行] bash: search_engine.py analyze --initial → next_round_plan.json
│
├── [并行] 读 next_round_plan.json → 单消息发 N 个 Task (初始生成)
│   ├── Task("NPU=0: 首次生成 → 退化检查 → 验证 → benchmark → result.json")
│   ├── Task("NPU=1: 首次生成 → 退化检查 → 验证 → benchmark → result.json")
│   └── Task("NPU=2: 首次生成 → 退化检查 → 验证 → benchmark → result.json")
│
├── [循环] Phase 4: 进化搜索
│   ├── [串行] bash: search_engine.py analyze → next_round_plan.json
│   ├── 读 next_round_plan.json
│   │   action="stop" → 跳出循环
│   │   action="evolve" → 继续
│   ├── [并行] 单消息发 N 个 Task (进化生成)
│   │   ├── Task("NPU=0: 进化生成(parent=X) → 验证 → benchmark → result.json")
│   │   ├── Task("NPU=1: 进化生成(parent=Y) → 验证 → benchmark → result.json")
│   │   └── Task("NPU=2: 进化生成(parent=Z) → 验证 → benchmark → result.json")
│   └── 等待 subagent 完成 → 回到 analyze
│
├── [串行] Phase 5: 对 best 做性能优化 (latency-optimizer skill)
└── [串行] bash: search_engine.py report → summary.json + lineage_graph.md
```

### 2.2 核心设计：search_engine.py — 固定策略的单一入口

将所有策略逻辑合并为一个 `search_engine.py`，通过子命令区分：

```bash
# 初始化搜索
python3 search_engine.py init \
    --op-name softmax \
    --output-dir /path/to/output \
    --max-tasks 10 \
    --initial-tasks 3 \
    --exploration-coef 1.414

# 分析当前状态，给出下一轮计划（核心入口）
python3 search_engine.py analyze \
    --output-dir /path/to/output \
    --npu-count 3

# 查看搜索状态
python3 search_engine.py status \
    --output-dir /path/to/output

# 生成最终报告
python3 search_engine.py report \
    --output-dir /path/to/output
```

**`analyze` 命令的核心逻辑**：

```python
def analyze(output_dir, npu_count):
    # 1. 扫描 iterations/ 下所有 result.json
    results = scan_results(output_dir)

    # 2. 重建搜索树
    tree = LineageTree.from_results(results)

    # 3. 同步 DB（从 result.json 更新 search_db.json）
    db = SuccessDB.load(output_dir / "search_db.json")
    for r in results:
        if r.success and r.id not in db.records:
            db.add(r)
        elif not r.success and r.parent_id:
            db.decrement_selection(r.parent_id)

    # 4. 检查停止条件（收敛检测）
    should_stop, reason = convergence_detector.should_stop(db, tree)
    if should_stop:
        return {"action": "stop", "reason": reason}

    # 5. UCB 选择 N 个父代
    parents = db.ucb_select(count=npu_count, exploration_coef=...)

    # 6. 为每个父代采样灵感
    plans = []
    for parent in parents:
        inspirations = sample_inspirations(db, parent, archive_dir, cases_dir)
        hints = generate_hints(parent, inspirations)
        plans.append({...})

    # 7. 输出 next_round_plan.json
    plan = {"action": "evolve", "tasks": plans}
    write_json(output_dir / "next_round_plan.json", plan)
    return plan
```

**主 Agent 的全部"智能"就是**：读 JSON → 启动 Task → 等结果 → 调脚本。所有策略决策在 Python 里。

### 2.3 并行机制

使用 OpenCode 的 `Task` 工具原生并行能力：

- **方式**：在单个消息中调用多个 Task 工具，LLM provider 自动并行处理
- **参考**：OpenCode `packages/opencode/src/tool/task.txt` 第 19 行 — "Launch multiple agents concurrently whenever possible; to do that, use a single message with multiple tool uses"
- **限制**：Batch 工具最多 25 个并行调用（实际受 NPU 数量限制，通常 4-8 个）
- **NPU 隔离**：每个 subagent 通过 `ASCEND_RT_VISIBLE_DEVICES` 环境变量绑定到不同 NPU

### 2.4 Subagent 职责

每个 subagent 收到自包含的 prompt，独立完成一轮迭代，**不重试，失败即弃**：

```
subagent (单个 Task) 内部流程:
│
├── 1. 设置环境: export ASCEND_RT_VISIBLE_DEVICES=${npu_id}
├── 2. skill: kernel-generator
│       输入: task_desc, sketch, previous_code (进化时), inspirations (进化时)
│       输出: generated_code.py
├── 3. bash: validate_triton_impl.py → 退化检查
│       失败 → 写 result.json {"success": false} → 结束
├── 4. skill: kernel-verifier (verify.py) → 功能验证
│       失败 → 写 result.json {"success": false, "error": "..."} → 结束
├── 5. skill: kernel-verifier (benchmark.py) → 性能测试
└── 6. 写 result.json {"success": true, "code_path": "...", "perf_data": {...}}
```

### 2.5 与 triton-ascend-coder 的关系

| Agent | 策略 | 适用场景 |
|-------|------|---------|
| `triton-ascend-coder` | 单次生成 + Conductor 迭代修复 + 性能优化 | 快速出结果 |
| `adaptive-search` | UCB 多轮进化搜索 + 并行 | 追求极致性能 |

两者并行提供，用户按需选择。

---

## 3. 新增文件清单

```
AscendOpGenAgent/
├── agents/
│   └── adaptive-search.md                    # [新增] 自适应搜索 Agent 定义
├── skills/
│   └── triton/
│       └── adaptive-search/                  # [新增] 搜索流程 Skill
│           ├── SKILL.md                      # 搜索流程指引（主 Agent 用）
│           └── scripts/
│               └── search_engine.py          # 🔑 唯一核心脚本（合并所有策略逻辑）
├── tests/
│   └── test_search_engine.py                 # [新增] 单元测试（不需要 LLM/NPU）
└── utils/
    └── run_benchmark_adaptive_search.sh      # [新增] 批量搜索评测脚本
```

---

## 4. 关键组件设计 + AKG 源码映射

### 4.1 `search_engine.py` — 唯一核心脚本

合并 AKG Agents 的以下组件为一个 CLI 脚本：

| search_engine.py 子命令 | 功能 | AKG Agents 源码（直接迁移/参考） |
|------------------------|------|-------------------------------|
| `init` | 初始化目录 + DB + 配置 | `controller.py` L73-109 (`AdaptiveSearchController.__init__`) |
| `analyze` | 扫描 result.json → 重建树 → UCB 选择 → 灵感采样 → 输出计划 | 见下方详细映射 |
| `status` | 查看搜索状态 | `controller.py` L289-322 (`_send_progress_update`) |
| `report` | 生成报告 + 谱系图 | `controller.py` L580-650 + `lineage_tree.py` |

#### `analyze` 子命令的内部模块映射

| search_engine.py 内部模块 | 功能 | AKG Agents 源码（直接迁移/参考） |
|--------------------------|------|-------------------------------|
| `scan_results()` | 扫描 iterations/ 下所有 result.json | `controller.py` L340-380 (`_process_results`) |
| `LineageTree.from_results()` | 从 result.json 重建搜索树 | **直接迁移** `evolution_controller/lineage_tree.py` 全文 (228行) |
| `SuccessDB` 同步 | 从 result.json 更新 search_db.json | **直接迁移** `success_db.py` 的 `add`/`increment_selection`/`decrement_selection` (核心约 80 行) |
| `ucb_select()` | UCB1 选择 N 个父代 | **直接迁移** `ucb_selector.py` 的 `_compute_ucb_score`/`_compute_quality`/`_compute_exploration`/`select` (核心约 100 行) |
| `sample_inspirations()` | 灵感采样（DB + archive + cases） | **参考** `evolution_core.py:L158-262` `sample_inspirations()` + `task_generator.py:L160-210` `_prepare_inspirations()` |
| `sample_from_archive()` | 从 archive_tasks/ 采样 | **参考** `handwrite_loader.py` 的 `HandwriteLoader` + `HandwriteSampler` (文件系统模式) |
| `sample_from_cases()` | 从 cases/ 采样 | **参考** `evolution_utils.py` `load_meta_prompts()` |
| `generate_hints()` | 生成优化方向提示 | **参考** `evolution_controller/inspiration_selector.py` 的 Boltzmann 采样逻辑 |
| `ConvergenceDetector` | 收敛检测 | **直接迁移** `evolution_controller/convergence_detector.py` (332行) |
| `LineageAwareParentSelector` | 谱系感知父代选择（可选增强） | **直接迁移** `evolution_controller/parent_selector.py` (239行) |
| `LineageBoltzmannInspirationSelector` | Boltzmann 灵感选择（可选增强） | **直接迁移** `evolution_controller/inspiration_selector.py` (223行) |

#### AKG 源码文件 → search_engine.py 内部类的映射

```
AKG 源码文件                                     → search_engine.py 内部
─────────────────────────────────────────────────────────────────────────
success_db.py (314行)
  SuccessRecord (L33-67)                          → SuccessRecord dataclass
  SuccessDB.add (L86-116)                         → SuccessDB.add()
  SuccessDB.increment_selection (L173-177)        → SuccessDB.increment_selection()
  SuccessDB.decrement_selection (L179-186)        → SuccessDB.decrement_selection()
  SuccessDB._save_to_disk / _load_from_disk       → SuccessDB.save() / load()
  SuccessDB.get_statistics (L222-248)             → SuccessDB.get_statistics()

ucb_selector.py (266行)
  UCBParentSelector._compute_quality (L68-96)     → UCBSelector._compute_quality()
  UCBParentSelector._compute_exploration (L98-121)→ UCBSelector._compute_exploration()
  UCBParentSelector._compute_ucb_score (L123-150) → UCBSelector._compute_ucb_score()
  UCBParentSelector.select (L152-180)             → UCBSelector.select(count=N)

evolution_controller/lineage_tree.py (228行)
  LineageTree.rebuild (L56-92)                    → LineageTree.from_results()
  LineageTree.get_diversity_index (L94-110)        → LineageTree.get_diversity_index()
  LineageTree._compute_lineage_stats (L136-170)   → LineageTree._compute_lineage_stats()

evolution_controller/convergence_detector.py (332行)
  MultiDimensionalConvergenceDetector (全文)       → ConvergenceDetector (全文迁移)

evolution_controller/parent_selector.py (239行)
  LineageAwareParentSelector (全文)               → LineageAwareParentSelector (可选增强)

evolution_controller/inspiration_selector.py (223行)
  LineageBoltzmannInspirationSelector (全文)      → LineageBoltzmannInspirationSelector (可选增强)

evolution_controller/config.py (161行)
  所有 dataclass                                  → 配置 dataclass (全文迁移)

evolution_core.py (351行)
  sample_inspirations (L158-262)                  → sample_inspirations() (适配新数据源)
  classify_implementations_by_performance          → classify_implementations()

task_generator.py (291行)
  TaskGenerator._prepare_inspirations (L160-210)  → 合并到 sample_inspirations()

handwrite_loader.py (416行)
  HandwriteLoader (文件系统模式)                   → sample_from_archive() (简化版)
  HandwriteSampler.sample (L355-395)              → 加权随机采样逻辑

controller.py (1055行)
  AdaptiveSearchController (主循环)                → 不迁移，由 Agent 编排替代
  SearchConfig (L36-56)                           → SearchConfig dataclass
  _process_results (L340-380)                     → scan_results()
  _update_selection_batch (L382-420)              → SuccessDB 批次更新逻辑
```

#### 不需要迁移的 AKG 组件

| AKG 组件 | 原因 |
|---------|------|
| `AsyncTaskPool` (task_pool.py, 415行) | 由 OpenCode Task 并行替代 |
| `controller.py` 主循环 (L440-650) | 由 Agent 编排替代 |
| `LangGraphTask` (langgraph_op/task.py) | 由 subagent + kernel-generator skill 替代 |
| `Sketch` agent (op/sketch.py) | 由 kernel-designer skill 替代 |
| `_send_progress_update` / `_send_profile_to_history` | CLI UI 通知，AscendOpGenAgent 不需要 |
| `HandwriteLoader` RAG 模式 | AscendOpGenAgent 没有 CoderDatabase，只用文件系统模式 |

### 4.2 Agent 定义: `agents/adaptive-search.md`

```yaml
---
name: adaptive-search
description: >
  基于 UCB 策略的自适应搜索 Agent — 通过多轮进化搜索生成高性能 Triton Ascend 算子。
  利用 OpenCode Task 工具实现多 NPU 并行，每个 subagent 独立完成生成+验证+benchmark。
  所有策略逻辑在 search_engine.py 中，Agent 只做极薄编排。
temperature: 0.1

tools:
  write: true
  edit: true
  bash: true
  skill: true
  read: true

skills:
  - op-task-extractor
  - kernel-designer
  - kernel-generator
  - kernel-verifier
  - latency-optimizer
  - adaptive-search

argument-hint: >
  必需：op_file（算子描述文件路径）、arch、output_dir。
  可选：npu_list（默认"0"）、max_tasks（默认10）、initial_tasks（默认3）、
  exploration_coef（默认1.414）、max_opt_iterations（默认3）。
---
```

### 4.3 kernel-generator Skill 扩展

在现有 `kernel-generator/SKILL.md` 中新增**进化生成模式**：

| 模式 | 触发条件 | 行为 |
|------|---------|------|
| 首次生成 | 无 `previous_code` | 现有逻辑不变 |
| 代码修改 | 有 `previous_code` + `user_requirements` | 现有逻辑不变 |
| 迭代修复 | 有 `previous_code` + `verifier_error` | 现有逻辑不变 |
| **进化生成** | 有 `previous_code` + `inspirations` | **新增** |

进化生成模式新增输入参数：

| 参数 | 说明 |
|------|------|
| `previous_code` | 父代代码（性能基准） |
| `parent_perf` | 父代性能数据 |
| `inspirations` | 灵感来源列表（sketch/code 片段） |
| `optimization_hints` | 优化方向建议 |

### 4.4 灵感采样策略 — 适配 AscendOpGenAgent

| AKG Agents 来源 | AKG 源码 | AscendOpGenAgent 替代 | search_engine.py 实现 |
|----------------|---------|----------------------|----------------------|
| `sample_inspirations(db)` | `evolution_core.py:L158-262` | 从 search_db.json 按性能排名分层采样 | `sample_from_db()` |
| `HandwriteLoader` (文件系统模式) | `handwrite_loader.py:L32-200` | 从 `archive_tasks/` 按算子类型匹配 | `sample_from_archive()` |
| `load_meta_prompts()` | `evolution_utils.py` | 从 `kernel-designer/references/cases/` 按算子类型匹配 | `sample_from_cases()` |
| `LineageBoltzmannInspirationSelector` | `inspiration_selector.py` (全文) | 谱系内 Boltzmann 采样 + 跨谱系迁移 | `sample_inspirations_boltzmann()` (可选增强) |

算子类型匹配逻辑：

```python
OP_TYPE_MAP = {
    "elementwise": ["relu", "sigmoid", "tanh", "gelu", "silu", ...],
    "reduce": ["softmax", "layernorm", "rmsnorm", "sum", "mean", ...],
    "matmul": ["matmul", "linear", "bmm", "gemm", ...],
    "attention": ["flash_attention", "scaled_dot_product", ...],
}
```

---

## 5. Subagent Prompt 模板

### 5.1 初始生成 Prompt

```
你是 Triton Ascend 算子生成专家。请完成以下任务：

## 配置
- arch: {arch}
- NPU: {npu_id}
- 输出目录: {iter_dir}

## 任务描述
{task_desc_content}

## 算法草图
{sketch_content}

## 执行步骤
1. 设置环境: export ASCEND_RT_VISIBLE_DEVICES={npu_id}
2. 使用 kernel-generator skill 生成代码（首次生成模式，传入 sketch）
3. 运行退化检查: python3 {verifier_path}/scripts/validate_triton_impl.py <生成代码路径>
4. 运行功能验证: python3 {verifier_path}/scripts/verify.py --op_name {op_name} --verify_dir {verify_dir}
5. 验证失败 → 写 {iter_dir}/result.json {"success": false, "error": "<错误信息>"} → 结束
6. 验证通过 → 运行性能测试: python3 {verifier_path}/scripts/benchmark.py --op_name {op_name} --verify_dir {verify_dir} --output {iter_dir}/perf_result.json
7. 写 {iter_dir}/result.json {"success": true, "code_path": "<生成代码路径>", "perf_data": {从 perf_result.json 读取}}
```

### 5.2 进化生成 Prompt

```
你是 Triton Ascend 算子优化专家。请基于父代代码和灵感来源生成更优的实现：

## 配置
- arch: {arch}
- NPU: {npu_id}
- 输出目录: {iter_dir}

## 父代代码
{parent_code_content}
当前性能: avg_latency={parent_latency}ms, speedup={parent_speedup}x

## 灵感来源
{inspirations_content}

## 优化方向
{optimization_hints}

## 算法草图
{sketch_content}

## 执行步骤
1. 设置环境: export ASCEND_RT_VISIBLE_DEVICES={npu_id}
2. 使用 kernel-generator skill 生成代码（进化生成模式，传入 previous_code + inspirations）
3. 运行退化检查: python3 {verifier_path}/scripts/validate_triton_impl.py <生成代码路径>
4. 运行功能验证: python3 {verifier_path}/scripts/verify.py --op_name {op_name} --verify_dir {verify_dir}
5. 验证失败 → 写 {iter_dir}/result.json {"success": false, "error": "<错误信息>"} → 结束
6. 验证通过 → 运行性能测试: python3 {verifier_path}/scripts/benchmark.py --op_name {op_name} --verify_dir {verify_dir} --output {iter_dir}/perf_result.json
7. 写 {iter_dir}/result.json {"success": true, "code_path": "<生成代码路径>", "perf_data": {从 perf_result.json 读取}}
```

### 5.3 result.json 标准格式

成功：

```json
{
  "success": true,
  "iter_id": "iter_3",
  "generation": 1,
  "parent_id": "iter_2",
  "code_path": "/path/to/iter_3/generated_code.py",
  "perf_data": {
    "avg_latency_ms": 2.31,
    "speedup_vs_torch": 1.85,
    "total_cases": 1,
    "per_shape_results": [...]
  }
}
```

失败：

```json
{
  "success": false,
  "iter_id": "iter_3",
  "generation": 1,
  "parent_id": "iter_2",
  "error": "验证失败: AssertionError: 输出不一致",
  "error_phase": "verify"
}
```

### 5.4 next_round_plan.json 格式

```json
{
  "action": "evolve",
  "round": 2,
  "total_submitted": 3,
  "remaining": 7,
  "diagnostics": {
    "diversity_index": 0.85,
    "convergence_state": "exploring",
    "best_speedup": 1.85
  },
  "tasks": [
    {
      "iter_id": "iter_3",
      "generation": 1,
      "npu_id": 0,
      "parent": {
        "id": "iter_2",
        "code_path": "/path/to/iter_2/generated_code.py",
        "speedup": 1.85
      },
      "inspirations": [
        {
          "source": "archive",
          "name": "rms_norm",
          "content_path": "/path/to/archive_tasks/rms_norm/design/tile_level/rms_norm.py"
        }
      ],
      "optimization_hints": [
        "考虑使用二次切分策略处理大 shape",
        "参考 rms_norm 的 reduce 优化模式"
      ]
    }
  ]
}
```

停止时：

```json
{
  "action": "stop",
  "reason": "converged",
  "total_submitted": 10,
  "best_speedup": 2.31,
  "best_iter_id": "iter_7"
}
```

---

## 6. 验证策略

### 6.1 核心原则：80%+ 逻辑不需要 LLM/NPU 即可验证

因为所有策略逻辑都在 `search_engine.py` 中，可以**完全用单元测试验证**。

### 6.2 验证层级

| 层级 | 验证内容 | 方法 | 需要 LLM? | 需要 NPU? |
|------|---------|------|----------|----------|
| L1 | UCB 公式、质量得分、探索项 | 单元测试 | ❌ | ❌ |
| L1 | SuccessDB CRUD、持久化 | 单元测试 | ❌ | ❌ |
| L1 | LineageTree 重建、谱系统计 | 单元测试 | ❌ | ❌ |
| L1 | 灵感采样（分层、去重、类型匹配） | 单元测试 | ❌ | ❌ |
| L1 | 收敛检测（三信号、状态机） | 单元测试 | ❌ | ❌ |
| L1 | result.json schema 校验 | 单元测试 | ❌ | ❌ |
| L2 | 完整搜索循环（mock subagent） | 集成测试 | ❌ | ❌ |
| L3 | Subagent prompt 质量 | 手动测试 | ✅ | ✅ |
| L3 | 端到端真实搜索 | 真实算子测试 | ✅ | ✅ |

### 6.3 单元测试示例

```python
# tests/test_search_engine.py

def test_ucb_select():
    """UCB 公式正确性 — 直接迁移自 ucb_selector.py 逻辑"""
    db = create_mock_db([
        Record(id="iter_0", gen_time=3000, speedup=1.0, selection_count=5),
        Record(id="iter_1", gen_time=2000, speedup=1.5, selection_count=1),
    ])
    result = db.ucb_select(count=1, exploration_coef=1.414)
    # iter_1 的 UCB 分数应该更高（高 reward + 低 selection）
    assert result[0].id == "iter_1"

def test_tree_reconstruction():
    """从 result.json 重建搜索树 — 直接迁移自 lineage_tree.py 逻辑"""
    results = [
        Result(iter_id="iter_0", success=True, parent_id=None, speedup=1.0),
        Result(iter_id="iter_1", success=True, parent_id=None, speedup=1.2),
        Result(iter_id="iter_2", success=True, parent_id="iter_0", speedup=1.5),
        Result(iter_id="iter_3", success=False, parent_id="iter_1"),
    ]
    tree = LineageTree.from_results(results)
    assert tree.num_lineages == 2
    assert tree.get_lineage_root("iter_2") == "iter_0"
    assert tree.get_best_record_id() == "iter_2"

def test_convergence_detector():
    """收敛检测 — 直接迁移自 convergence_detector.py 逻辑"""
    detector = ConvergenceDetector(patience=3)
    # 模拟持续无改善
    for _ in range(5):
        detector.update(best_gen_time=1000.0, diversity=0.8)
    should_stop, reason = detector.should_stop(total_submitted=10, total_success=8)
    assert should_stop == True
    assert reason == "converged"

def test_inspiration_sampling():
    """灵感采样 — 参考自 evolution_core.py sample_inspirations"""
    db = create_mock_db([...])
    inspirations = sample_inspirations(db, parent, archive_dir, cases_dir)
    assert len(inspirations) <= 3
    assert all(i.source in ["db", "archive", "cases"] for i in inspirations)

def test_full_search_loop_with_mock_subagent():
    """完整搜索循环 — 用 mock subagent 验证 search_engine.py 状态流转"""
    output_dir = tempfile.mkdtemp()
    search_engine("init", output_dir=output_dir, max_tasks=6, initial_tasks=2)

    # 初始计划
    plan = search_engine("analyze", output_dir=output_dir, npu_count=2)
    assert plan["action"] == "evolve"
    assert len(plan["tasks"]) == 2

    # 模拟 subagent 写入 result.json
    write_mock_result(output_dir / "iterations/iter_0", success=True, speedup=1.0)
    write_mock_result(output_dir / "iterations/iter_1", success=True, speedup=1.5)

    # 进化计划
    plan = search_engine("analyze", output_dir=output_dir, npu_count=2)
    assert plan["action"] == "evolve"
    assert plan["tasks"][0]["parent"]["id"] in ["iter_0", "iter_1"]

    # 模拟进化结果
    write_mock_result(output_dir / "iterations/iter_2", success=True,
                      parent_id="iter_1", speedup=2.0)
    write_mock_result(output_dir / "iterations/iter_3", success=False,
                      parent_id="iter_0")

    # 继续直到 stop
    plan = search_engine("analyze", output_dir=output_dir, npu_count=2)
    assert plan["total_submitted"] == 4
```

---

## 7. 批量评测脚本: `run_benchmark_adaptive_search.sh`

```bash
bash utils/run_benchmark_adaptive_search.sh \
    --benchmark-dir /path/to/KernelBench \
    --level 1 \
    --range 1-30 \
    --npu-list "0,1,2,3" \
    --output /path/to/output \
    --max-tasks 10 \
    --initial-tasks 3 \
    --exploration-coef 1.414
```

与现有 `run_benchmark_triton.sh` 的区别：

| 维度 | run_benchmark_triton.sh | run_benchmark_adaptive_search.sh |
|------|------------------------|--------------------------------|
| Agent | triton-ascend-coder | adaptive-search |
| 策略 | 单次生成 + 迭代修复 | UCB 进化搜索 |
| 每算子耗时 | 2-5 分钟 | 10-30 分钟 |
| 目标 | 快速出结果 | 追求极致性能 |

---

## 8. 实施计划

### 阶段 1：核心脚本（P0）

| 任务 | 说明 | AKG 源码迁移 |
|------|------|-------------|
| `search_engine.py` — SuccessDB | DB CRUD + 持久化 | **直接迁移** `success_db.py` L33-248 |
| `search_engine.py` — UCBSelector | UCB1 选择 | **直接迁移** `ucb_selector.py` L68-180 |
| `search_engine.py` — LineageTree | 搜索树重建 | **直接迁移** `evolution_controller/lineage_tree.py` 全文 |
| `search_engine.py` — ConvergenceDetector | 收敛检测 | **直接迁移** `evolution_controller/convergence_detector.py` 全文 |
| `search_engine.py` — sample_inspirations | 灵感采样 | **参考** `evolution_core.py:L158-262` + `task_generator.py:L160-210` |
| `search_engine.py` — sample_from_archive | archive 采样 | **参考** `handwrite_loader.py` 文件系统模式 |
| `search_engine.py` — init/analyze/status/report | CLI 入口 | **参考** `controller.py` 的初始化和主循环逻辑 |
| `test_search_engine.py` | 单元测试 | 基于 AKG 逻辑编写 |

### 阶段 2：Agent + Skill 定义（P0）

| 任务 | 说明 | AKG 源码参考 |
|------|------|-------------|
| `adaptive-search/SKILL.md` | 搜索流程 Skill | `controller.py` 主循环逻辑 → Agent 编排 |
| `agents/adaptive-search.md` | Agent 定义 | 新写 |
| `kernel-generator/SKILL.md` 扩展 | 新增进化生成模式 | `task_generator.py` 的 inspirations/meta_prompts 传递方式 |

### 阶段 3：可选增强（P1）

| 任务 | 说明 | AKG 源码迁移 |
|------|------|-------------|
| LineageAwareParentSelector | 谱系感知父代选择 | **直接迁移** `evolution_controller/parent_selector.py` 全文 |
| LineageBoltzmannInspirationSelector | Boltzmann 灵感选择 | **直接迁移** `evolution_controller/inspiration_selector.py` 全文 |
| EvolutionControllerConfig | 配置 dataclass | **直接迁移** `evolution_controller/config.py` 全文 |

### 阶段 4：批量评测 + 端到端验证（P1）

| 任务 | 说明 | 依赖 |
|------|------|------|
| `run_benchmark_adaptive_search.sh` | 批量评测脚本 | 阶段 2 |
| 端到端测试 | 单算子 + 多算子验证 | 阶段 2 |

---

## 9. 风险与注意事项

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| OpenCode Task 并行数限制 | 最多 25 个并行 | 实际受 NPU 数量限制，通常 4-8 个 |
| Task 启动开销 | 每次约 30s | 每轮并行生成多个变体，摊薄开销 |
| DB 并发写入冲突 | 数据损坏 | 主 Agent 串行更新 DB，subagent 只写文件 |
| Subagent 失败无 result.json | 无法收集结果 | 主 Agent 检查文件存在性，缺失视为失败 |
| 进化生成模式 prompt 质量 | 生成代码质量不稳定 | 充分测试 prompt 模板，迭代优化 |
| Token 消耗 | 成本高 | 控制 max_tasks 和 initial_tasks |

---

## 10. AKG Agents → AscendOpGenAgent 完整映射表

### 直接迁移（代码逻辑基本不变，改接口）

| AKG 源码文件 | 行数 | 迁移到 | 改动 |
|-------------|------|--------|------|
| `success_db.py` L33-67 (SuccessRecord) | ~35 | `search_engine.py` SuccessRecord | `impl_code` 改为 `impl_code_path`（代码存文件，DB 只存路径） |
| `success_db.py` L86-248 (SuccessDB 核心) | ~160 | `search_engine.py` SuccessDB | 去掉 `add_from_result`（不再从 LangGraphTask 结果创建），简化为 `add(record_dict)` |
| `ucb_selector.py` L68-180 (UCB 核心算法) | ~110 | `search_engine.py` UCBSelector | 新增 `select(count=N)` 支持一次选多个 |
| `evolution_controller/lineage_tree.py` 全文 | 228 | `search_engine.py` LineageTree | `rebuild(db)` 改为 `from_results(result_json_list)` |
| `evolution_controller/convergence_detector.py` 全文 | 332 | `search_engine.py` ConvergenceDetector | 接口不变，输入改为从 DB+Tree 获取 |
| `evolution_controller/config.py` 全文 | 161 | `search_engine.py` 配置 dataclass | 接口不变 |

### 参考适配（逻辑参考，重写接口）

| AKG 源码文件 | 行数 | 迁移到 | 改动 |
|-------------|------|--------|------|
| `evolution_core.py` L158-262 (sample_inspirations) | ~100 | `search_engine.py` sample_from_db() | 数据源从内存 list 改为 search_db.json；分层采样逻辑保留 |
| `task_generator.py` L160-210 (_prepare_inspirations) | ~50 | 合并到 sample_from_db() | 去掉 LangGraphTask 依赖 |
| `handwrite_loader.py` L32-200 (文件系统模式) | ~170 | `search_engine.py` sample_from_archive() | 简化为按算子类型匹配 archive_tasks/ 目录 |
| `evolution_utils.py` (load_meta_prompts) | ~30 | `search_engine.py` sample_from_cases() | 改为从 kernel-designer/references/cases/ 加载 |
| `controller.py` L73-109 (SearchConfig) | ~35 | `search_engine.py` SearchConfig | 去掉 asyncio 相关参数，新增 npu_count |

### 不迁移（由新架构替代）

| AKG 源码文件 | 行数 | 替代方案 |
|-------------|------|---------|
| `task_pool.py` (AsyncTaskPool) | 415 | OpenCode Task 工具并行 |
| `controller.py` 主循环 (L440-650) | ~210 | Agent 编排 + search_engine.py analyze |
| `controller.py` UI 通知 (L200-330) | ~130 | 不需要 |
| `langgraph_op/task.py` (LangGraphTask) | ~500 | subagent + kernel-generator skill |
| `op/sketch.py` (Sketch agent) | ~200 | kernel-designer skill |
| `handwrite_loader.py` RAG 模式 | ~200 | 不需要（AscendOpGenAgent 无 CoderDatabase） |

### 可选增强（阶段 3）

| AKG 源码文件 | 行数 | 迁移到 | 说明 |
|-------------|------|--------|------|
| `evolution_controller/parent_selector.py` 全文 | 239 | `search_engine.py` LineageAwareParentSelector | 谱系感知选择，比基础 UCB 更强 |
| `evolution_controller/inspiration_selector.py` 全文 | 223 | `search_engine.py` LineageBoltzmannInspirationSelector | Boltzmann 采样 + 跨谱系迁移 |
| `evolution_controller/controller.py` (EvolutionController 门面) | 178 | `search_engine.py` EvolutionController | 协调三个 Solver |
