# ML-for-MSE-exercise (`mse-ml` v0.3.0)

端到端 **AI + MSE（计算材料 / 机器学习）工程化科研工作台**，覆盖从**防数据泄露表格建模与贝叶斯优化（Stage 1）**、**手写 PyTorch 训练闭环与三维周期性晶体图网络（Stage 2）**，到 **ASE 晶体建模 + 通用神经势 `MACE-MP` 弛豫与分子动力学 + uMLIP 微调 + Quantum ESPRESSO DFT 收敛验证（Stage 3）** 的完整闭环。

- **工程化规范**：`src/` 标准化可编辑包 + `pyproject.toml` 9 个 CLI 入口 + YAML 超参/硬件解耦（RTX 5080 Laptop $\to$ Slurm 超算平滑迁移）+ **19/19** 离线 `pytest` 单元测试全绿。

---

## 总体架构与模块全景

```text
Ml-for-MSE-exercise (mse-ml v0.3.0)
│
├── Stage 1: 防泄露验证 + 贝叶斯主动学习
│   └── Magpie 描述符 -> Pipeline + GroupKFold(chemsys) 对照 -> SHAP 归因 -> BoTorch GP + LogEI/UCB
│
├── Stage 2: 手写 PyTorch + 三维周期性晶体 GNN
│   └── CIF/Structure -> PBC 周期多图 (Gaussian RBF + 平滑截断) -> PyG CGCNN -> 早停/Checkpoint/TensorBoard
│
└── Stage 3: 原子尺度建模 + uMLIP 仿真与微调 + DFT 基准
    ├── 3.1 ASE/pymatgen 构建体相/空位/替位/Slab/Li3OCl Schottky -> 几何安检 & P1 CIF (VESTA)
    ├── 3.2 MACE-MP (cuda/float32) BFGS 弛豫 (Cu 空位形成能) + NVE 守恒 + NVT MD -> Unwrap/RDF/MSD (OVITO)
    ├── 3.3 REF_energy/REF_forces .extxyz 契约 -> mace_run_train 微调 -> .model 无缝接回 ASE
    └── 3.4 ASE + Quantum ESPRESSO 7.6 (pw.x) 单晶 Si ecutwfc & k-mesh SCF 收敛曲线
```

---

## 核心实验指标总览

| 阶段 | 数据集 / 体系 | 核心方法与对照基准 | 关键量化指标（实测） |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `matbench_steels`（312 合金，12 `chemsys`） | `Random KFold` vs `GroupKFold(chemsys)` + BoTorch GP | 泄露导致 MAE 虚高 **44.06%**（103.16 vs 184.41 MPa）；**UCB** Top-10 召回率 **`0.90`**（Random `0.15`） |
| **Stage 2** | `matbench_log_kvrh`（10,987 晶体，7,300 `chemsys`） | 同划分 5 折 `GroupKFold(chemsys)`：XGBoost / MLP / 3D CGCNN | **3D CGCNN** OOF MAE **`0.0711`** / $R^2$ **`0.8811`**，击败 XGBoost（`0.0868`）**18.1%** |
| **Stage 3.2** | Cu 108 原子超胞 / $\text{Li}_3\text{OCl}$ Schottky 131 原子 | `MACE-MP (small, float32)` BFGS + NVE + Nose-Hoover NVT | Cu $E_v^f = \mathbf{1.0349\ eV}$；NVE 漂移 **`-0.000037 meV/atom/ps`**；300–1200 K RDF 展宽与 MSD 抬升 |
| **Stage 3.3** | Cu32 应变+热扰动（36 train / 12 valid） | `MACE-MP (small)` 单头全参微调（40 epochs, 37.8 s） | 力 RMSE **`168.48 -> 4.35 meV/Å`**（**-97.42%**，$R^2 = \mathbf{0.999969}$），相对能量 RMSE `0.27 meV/atom` |
| **Stage 3.4** | 单晶 Si（2 原子原胞，PBE PAW） | `Quantum ESPRESSO 7.6 (pw.x)` 静态 SCF 扫描 | `ecutwfc = 40 Ry` 收敛 $\le 1\text{ meV/atom}$；$k$ 点 $2^3 \to 10^3$ 跨过 `1 meV/atom` 线（7.2–11.2 s/点） |

---

## 核心实验可视化（`docs/assets/`）

### Stage 1：数据泄露误差膨胀、SHAP 物理归因与 BO 主动选点

![Stage 1 Anti-Leakage Comparison](docs/assets/stage1_leakage_comparison.png)

![Stage 1 SHAP Summary](docs/assets/stage1_shap_top_features.png)

![Stage 1 BoTorch BO Convergence](docs/assets/stage1_bo_convergence.png)

### Stage 2：`matbench_log_kvrh` 5 折化学分组基准对比（3D CGCNN vs XGBoost / MLP）

![Stage 2 Benchmark Comparison](docs/assets/stage2_benchmark_comparison.png)

### Stage 3：NVT RDF/MSD 分析、uMLIP 微调力 Parity 与 QE DFT 收敛曲线

![Stage 3 NVT RDF and Unwrapped MSD](docs/assets/stage3_nvt_rdf_msd.png)

![Stage 3 uMLIP Fine-Tuning Validation](docs/assets/stage3_finetune_validation.png)

![Stage 3 Quantum ESPRESSO Si DFT Convergence](docs/assets/stage3_si_dft_convergence.png)

---

## 仓库目录结构

```text
Ml-for-MSE-exercise/
├── pyproject.toml                         # 包元数据（v0.3.0）、依赖声明与 9 个 CLI 入口
├── README.md                              # 项目全景、实验汇总、复现指南与个人学习笔记
├── docs/
│   └── assets/                            # 精选 7 张实验结果高清图（纳入 Git 版本跟踪）
├── configs/
│   ├── stage1_leakage_bo.yaml             # Stage 1 数据源、防泄露划分与 BO 超参
│   ├── stage2_crystal_gnn.yaml            # Stage 2 构图、MLP 与 CGCNN 超参
│   ├── stage3_simulation.yaml             # Stage 3.1/3.2 结构、MACE-MP 弛豫与 MD 配置
│   ├── stage3_md_high_temp.yaml           # Stage 3.2 高温对照组配置（1000/1200 K）
│   ├── stage3_finetune.yaml               # Stage 3.3 .extxyz 契约与微调超参
│   └── stage3_dft.yaml                    # Stage 3.4 Quantum ESPRESSO Si 收敛配置
├── src/mse_ml/
│   ├── __init__.py                        # 包版本 (0.3.0)
│   ├── config.py                          # YAML 加载、随机种子固定与 CUDA 设备解析
│   ├── cli.py                             # 统一 CLI 入口调度
│   ├── data/loader.py                     # matminer / mp-api / synthetic 数据加载与多晶型去重
│   ├── features/descriptors.py            # matminer Magpie 特征提取
│   ├── validation/leakage.py              # 三种验证范式对照 + SHAP 归因
│   ├── bo/active_learning.py              # BoTorch SingleTaskGP + LogEI / UCB / Greedy 闭环
│   ├── graphs/                            # 3D 周期晶体多图构建（PBC + Gaussian RBF）与 PyG 缓存
│   ├── models/                            # 表格残差 MLP 与 PyG MessagePassing CGCNN
│   ├── training/                          # 手写 PyTorch 训练闭环与 Stage 2 基准对照
│   ├── sim/                               # Stage 3 建模、弛豫、NVE/NVT MD、RDF/MSD、微调与 QE DFT
│   └── utils/plotting.py                  # Stage 1–2 科研图表绘制
├── scripts/                               # 与 pyproject console_scripts 一一对应的运行脚本
└── tests/                                 # 19 项离线 pytest 单元测试（Stage 1–3 全覆盖）
```

---

## 快速复现与 PyCharm (WSL2) 配置

### 命令行一键运行

```bash
conda activate compmat-ml
cd ~/Ml-for-MSE-exercise

# 1. 运行全套离线单元测试（19/19 通过）
pytest -v

# 2. Stage 1：防泄露交叉验证 + BoTorch 主动学习
python scripts/run_stage1_pipeline.py --source synthetic --max-samples 240 --n-iters 20 --n-trials 3   # 离线冒烟
python scripts/run_stage1_pipeline.py --config configs/stage1_leakage_bo.yaml                         # 真实数据

# 3. Stage 2：手写 PyTorch 训练 + 3D CGCNN 基准
python scripts/run_stage2_crystal_gnn.py --source synthetic --max-samples 60 --epochs 8 --n-splits 3  # 离线冒烟
python scripts/run_stage2_crystal_gnn.py --config configs/stage2_crystal_gnn.yaml                     # 全量 10,987 晶体
tensorboard --logdir outputs/stage2/tb_logs

# 4. Stage 3：ASE 建模 -> MACE-MP 弛豫/MD -> uMLIP 微调 -> QE DFT 收敛
python scripts/run_stage3_build_structures.py
python scripts/run_stage3_relax.py
python scripts/run_stage3_md.py
python scripts/run_stage3_md.py --config configs/stage3_md_high_temp.yaml
python scripts/run_stage3_md.py --analyze-only
python scripts/run_stage3_finetune.py
python scripts/run_stage3_dft.py
```

> 可编辑安装后，上述脚本也可直接通过全局命令启动：`mse-leakage`、`mse-bo`、`mse-stage1`、`mse-stage2`、`mse-stage3-build`、`mse-stage3-relax`、`mse-stage3-md`、`mse-stage3-finetune`、`mse-stage3-dft`。

### PyCharm（WSL2）配置指南

1. **打开项目**：Windows 端 PyCharm → **Open** → `\\wsl.localhost\Ubuntu-26.04\home\rog\Ml-for-MSE-exercise`。
2. **绑定 WSL2 Conda 解释器**：`Add Interpreter` → `On WSL...` → **`Ubuntu-26.04`** → `Existing` → `/home/rog/anaconda3/envs/compmat-ml/bin/python`（Stage 3.4 的 `pw.x` 位于独立环境 `/home/rog/anaconda3/envs/qe-dft/bin/pw.x`，由 `configs/stage3_dft.yaml` 自动调用）。
3. **Sources Root**：确保 `src` 目录标记为 **Sources Root**，右键任意 `scripts/run_*.py` 即可在根目录运行。

---

## 各阶段详细实验与学习笔记

### Stage 1：防数据泄露交叉验证与 BoTorch 贝叶斯优化（`outputs/stage1/`）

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
4. 钢合金屈服强度上 UCB > Greedy > LogEI >> Random 
5. pca-dim，维度过小，掺混严重，维度过大，高维过拟合，触发步长停止截断 
6. 传统材料信息学，通常用于工业小体系的优化与预测

---

### Stage 2：`matbench_log_kvrh` 5 折 `GroupKFold(chemsys)` 基准对比（RTX 5080 Laptop GPU）

- 数据规模：`10,987` 个 3D 晶体结构，覆盖 `7,300` 个独立化学体系（`chemsys`）；所有模型使用**完全相同的 5 折化学体系分组划分**。

| 模型 | 输入表征 | OOF MAE | OOF RMSE | OOF $R^2$ | Fold MAE Std | 参数量 | 耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mean Baseline** | 折内均值基线 | 0.2897 | 0.3693 | -0.0001 | 0.0056 | - | 0.00 |
| **PyTorch MLP (Magpie)** | 仅成分 Magpie 描述符 | 0.0907 | 0.1590 | 0.8146 | 0.0057 | 464,385 | 81.76 |
| **XGBoost (Magpie)** | 仅成分 Magpie 描述符 | 0.0868 | 0.1481 | 0.8393 | 0.0049 | - | 5.48 |
| **Crystal GNN (3D CGCNN)** | **3D 周期性晶体多图** | **0.0711** | **0.1274** | **0.8811** | **0.0035** | 281,217 | 508.90 |

> **关键发现**：体模量 $\log_{10}(K_{\text{VRH}})$ 强依赖三维键长、配位环境与原子堆积密度；仅靠化学式统计特征的 `XGBoost` 与 `PyTorch MLP` 无法区分同分异构/多晶型及局部键合几何差异，而端到端 **3D CGCNN** 在严格防泄露外推下将 OOF MAE 从 `0.0868` 降至 **`0.0711`**（相对降幅 **18.1%**）。

### 学习笔记：CGCNN流程
1. 构建图与用GP基处理键长信息：拉取晶体，清洗数据，邻接半径K以内，层层递进，排除各种极端情况，在边界保留容差应对旋转浮点数溢出，将拉取的二维链表改写成稀疏图，在键上构建等距径向基并施加平滑包络以适应成键强度的真实情况。同时将原子性质构建为向量。
2. 构建神经网络核心：将范围内的边投影至[E,64]的矩阵，原子投影至[A,128]的矩阵，并构建[E,320]的nij，同时构建[320,256]的权重矩阵，归一化向量与b向量。并进项前向传播，获得A的原始值+传播值作为新A。
3. 构建单轮次三次前向的外壳：在每次传播前使用SiLU激活函数进行平滑，完成后进行池化与计算平均
4. 构建学习骨架：构建从拉入显存，处理每一个epoch的不同batch，反向传播更新W，计算loss，MAE，RMSE等指标，对于学习率进行修正，保存checkpoint并进行早停/回滚的过程。

---

### Stage 3：NVT 四温区扩散对照、uMLIP 微调与 DFT 收敛细节

- **NVT 四温区实测对比（$\text{Li}_3\text{OCl}$ Schottky 超胞，131 原子，去前 1.0 ps 平衡段）**：

| 温度设定 / 目录 | 后半段均温 (K) | 时长 | RDF 首峰高 $g(r_1)$ | $\text{Li}^+$ 最大 MSD (Å²) | 拟合 $D$ ($\text{cm}^2/\text{s}$) | 线性拟合 $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **300 K** (`outputs/stage3/md`) | 305.11 | 6.0 ps | 2.8943 | 0.1457 | $1.436 \times 10^{-8}$ | 0.0053 |
| **800 K** (`outputs/stage3/md`) | 804.99 | 6.0 ps | 1.9485 | 0.3346 | $2.577 \times 10^{-8}$ | 0.0069 |
| **1000 K** (`outputs/stage3/md_high_temp`) | 983.66 | 8.0 ps | 1.7797 | 0.3950 | $1.111 \times 10^{-8}$ | 0.0045 |
| **1200 K** (`outputs/stage3/md_high_temp`) | 1202.17 | 8.0 ps | 1.6534 | 0.4649 | $7.664 \times 10^{-8}$ | 0.1866 |

- **3.3 Toy uMLIP 微调**：零样本 `MACE-MP (small)` 力 RMSE `168.48 meV/Å` $\to$ 微调后 `cu_emt_ft.model` **`4.35 meV/Å`**（**-97.42%**），接回 ASE 跑 14 步 `BFGS` 收敛（`fmax = 0.0185 eV/Å`）且 200 步 NVE 漂移仅 `+0.0070 meV/atom/ps`。
- **3.4 单晶 Si DFT 收敛**：`ecutwfc` 在 `40 Ry` 收敛至 `+0.9139 meV/atom`；`kpts` 从 $2^3$（`+1277.71 meV/atom`）至 $10^3$（47 IBZ $k$ 点）收敛至 $\le 1\text{ meV/atom}$。

### 学习笔记：Stage 3（uMLIP 模拟、微调与 DFT）
1. MD 流程：新建 cif 结构/拉取结构 ->  MACE 弛豫到能量基态 -> 对于 MD 模拟进行预处理 -> 进行迭代，每隔一定模拟步数保留帧进行留档 -> 模拟完成后反过来利用各帧的数据算扩散稀疏等参量
2. uMLIP 微调：检查前序帧中条件是否满足，微调时起初力权重更大。--ema 之后可以调大能量权重
3. 流程中最关键的处理：防止跳变发散，如 MACE 中使用多项式包络， MD 模拟前弛豫至能量基态，在模拟过程中除去平动矢量，并对于穿越晶体边界的位置坐标进行修正。
4. 精确性： MACE 的优势：使用正交球贝塞尔基与球谐函数分别作为密度与角度的基，原生具备角度信息并可以模拟多体震动，两次传播即可得到结果（ stage2 的 CGCNN 采用高斯基，物理拟合度更差，且仅能直接反应键长信息，角度由余弦定理隐式给出，无法模拟多体运动），多项式包络在接近边界处衰减更小，且计算速度快。
5. MACE 相比 DFT 的优势：速度极快，可达传统 DFT 的 1000 倍以上， MACE 在 MD 过程中仅仅求出静态能量和力，动态过程仍然由 VelocityVerlet/NoseHooverChainNVT 等 MD 引擎处理， 整体精度接近 DFT， 且权重文件体积极小，进行微调也极其方便，具有极强的工程可拓展性和迁移性。
