# Ml-for-MSE-exercise

AI + MSE（计算材料 / 机器学习）工程化实验工作台。当前已完成 **Stage 1：防数据泄露交叉验证 + BoTorch 贝叶斯优化闭环**，为后续 Stage 2（PyTorch / PyG 三维周期性晶体图神经网络）与 Stage 3（ASE + MACE 通用势分子动力学）预留了统一数据与配置底座。

---

## 目录结构

```text
Ml-for-MSE-exercise/
├── pyproject.toml                 # 标准 src/ 包配置与命令行入口
├── configs/
│   └── stage1_leakage_bo.yaml     # 数据源、防泄露划分与 BO 超参配置
├── src/mse_ml/
│   ├── config.py                  # YAML 配置、随机种子与 CUDA 设备解析
│   ├── cli.py                     # 统一 CLI 入口
│   ├── data/loader.py             # matminer / mp-api / synthetic 数据加载与去重
│   ├── features/descriptors.py    # matminer Magpie 特征提取（不做全局缩放）
│   ├── validation/leakage.py      # 三种验证范式对照 + SHAP 归因
│   ├── bo/active_learning.py      # BoTorch SingleTaskGP + LogEI / UCB 闭环
│   └── utils/plotting.py          # 误差膨胀对比图、Parity 图、SHAP 图与 BO 收敛图
├── scripts/
│   ├── run_leakage_check.py       # 单独运行防泄露对照 + SHAP
│   ├── run_bo_benchmark.py        # 单独运行贝叶斯优化基准
│   └── run_stage1_pipeline.py     # 一键跑通 Stage 1 全流程
└── tests/
    └── test_pipeline.py           # 离线 pytest 单元测试
```

---

## PyCharm（WSL2）配置指南

1. **打开项目**：在 Windows 端 PyCharm 选择 **Open**，路径填入：
   ```text
   \\wsl.localhost\Ubuntu-26.04\home\rog\Ml-for-MSE-exercise
   ```
2. **绑定 WSL2 Conda 解释器**：
   - `Settings` → `Project: Ml-for-MSE-exercise` → `Python Interpreter` → `Add Interpreter` → `On WSL...`
   - Linux 发行版选 **`Ubuntu-26.04`** → 选择 `Existing`（或 `Conda Environment`），解释器路径指向：
     ```text
     /home/rog/anaconda3/envs/compmat-ml/bin/python
     ```
3. **验证目录标记**：确保 `src` 文件夹在 PyCharm 左侧目录树里被标为 **Sources Root**（已配置 `pip install -e .` 时直接即可导入 `mse_ml`）。
4. **直接运行入口**：右键点击 [scripts/run_stage1_pipeline.py](scripts/run_stage1_pipeline.py) → `Run 'run_stage1_pipeline'`（Working directory 保持项目根目录 `/home/rog/Ml-for-MSE-exercise`）。

---

## 命令行快速运行

在 WSL2 终端激活环境后运行：

```bash
conda activate compmat-ml
cd ~/Ml-for-MSE-exercise

# 1. 运行离线单元测试
pytest -v

# 2. 快速离线冒烟测试（无需联网，几秒跑完）
python scripts/run_stage1_pipeline.py --source synthetic --max-samples 240 --n-iters 20 --n-trials 3

# 3. 使用默认真实钙钛矿数据集（matbench_perovskites，无需 MP_API_KEY）
python scripts/run_stage1_pipeline.py --config configs/stage1_leakage_bo.yaml

# 4. 仅运行防泄露对比 / 仅运行 BO
python scripts/run_leakage_check.py --config configs/stage1_leakage_bo.yaml
python scripts/run_bo_benchmark.py --config configs/stage1_leakage_bo.yaml
```

> 若改用 `source: "mp_api"`，需先在终端或 PyCharm Run Configuration 中设置 `MP_API_KEY`。

---

## 如何解读输出结果（`outputs/stage1/`）

1. **`leakage_comparison.png` & `leakage_metrics.json`**：对比三种划分方式：
   - `naive_random_pre_scaled`：全表先标准化/填充再随机 `KFold`（**双重泄露反面教材**）；
   - `random_kfold_pipeline`：折内 `Pipeline` 隔离了缩放，但同一 `chemsys` 的近邻组分仍跨折泄露；
   - `group_kfold_chemsys`：折内 `Pipeline` + 严格按化学体系 `GroupKFold`（**真实外推误差基准**）。
2. **`shap_top_features.png`**：展示无泄露模型中对预测贡献最大的 Top-15 物理化学特征。
3. **`bo_convergence.png` & `bo_metrics.json`**：对比在完全相同的初始观测样本下，**Random Search**、**GP + LogEI** 与 **GP + UCB** 随查询次数增加的最优目标收敛曲线与 Top-$k$ 发现召回率。

## 学习笔记 Traditional ML for MSE，for navigation of development of new ratio or system
1. 特征选择 泄露风险 在离散度极高，噪声极大的情况下，随机切分导致预测精度严重高估 
2. 折内隔离vs化学隔离 
3. BO-GP相关，ucb参数过大，倾向于寻找离群点，迭代无法逼近最值，参数过小，困于局部最优，类似贪心算法。在近乎单调的情况下，有时贪心可以最快得到极值
4. pca-dim，维度过小，掺混严重，维度过大，高维过拟合，触发步长停止截断
5. 传统材料信息学，通常用于工业小体系的优化与预测
