# Ml-for-MSE-exercise

AI + MSE（计算材料 / 机器学习）工程化实验工作台。当前已完成 **Stage 1：防数据泄露交叉验证 + BoTorch 贝叶斯优化闭环**，为后续 Stage 2（PyTorch / PyG 三维周期性晶体图神经网络）与 Stage 3（ASE + MACE 通用势分子动力学）预留了统一数据与配置底座。

---

## Stage 1: 传统唯象的基于小数据集的宏观性能预测ML

### 目录结构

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

### PyCharm（WSL2）配置指南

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

### 命令行快速运行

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

### 如何解读输出结果（`outputs/stage1/`）

1. **`leakage_comparison.png` & `leakage_metrics.json`**：对比三种划分方式：
   - `naive_random_pre_scaled`：全表先标准化/填充再随机 `KFold`（**双重泄露反面教材**）；
   - `random_kfold_pipeline`：折内 `Pipeline` 隔离了缩放，但同一 `chemsys` 的近邻组分仍跨折泄露；
   - `group_kfold_chemsys`：折内 `Pipeline` + 严格按化学体系 `GroupKFold`（**真实外推误差基准**）。
2. **`shap_top_features.png`**：展示无泄露模型中对预测贡献最大的 Top-15 物理化学特征。
3. **`bo_convergence.png` & `bo_metrics.json`**：对比在完全相同的初始观测样本下，**Random Search**、**GP + LogEI** 与 **GP + UCB** 随查询次数增加的最优目标收敛曲线与 Top-$k$ 发现召回率。

### 学习笔记 Traditional ML for MSE，for navigation of development of new ratio or system
1. 特征选择 泄露风险 在离散度极高，噪声极大的情况下，随机切分导致预测精度严重高估 
2. 折内隔离vs化学隔离 
3. BO-GP相关，ucb参数过大，倾向于寻找离群点，迭代无法逼近最值，参数过小，困于局部最优，类似贪心算法。在近乎单调的情况下，有时贪心可以最快得到极值
4. 钢合金屈服强度上 UCB > Greedy > LogEI >> Random 
5. pca-dim，维度过小，掺混严重，维度过大，高维过拟合，触发步长停止截断 
6. 传统材料信息学，通常用于工业小体系的优化与预测

---

## Stage 2：手写 PyTorch 训练闭环 + PyG 三维周期性晶体图神经网络

在 **Stage 1** 相同防数据泄露原则（`GroupKFold(chemsys)` + 折内严格隔离标准化）基础上，新增完整的三维晶体结构深度学习模块：

### 新增模块结构

```text
├── configs/
│   └── stage2_crystal_gnn.yaml          # matbench_log_kvrh、构图、MLP 与 CGCNN 超参
├── src/mse_ml/
│   ├── graphs/
│   │   ├── crystal_graph.py             # PBC 周期性多图构建 + 高斯 RBF 边特征 + 壳层安全截断
│   │   └── dataset.py                   # PyG InMemoryDataset 缓存封装
│   ├── models/
│   │   ├── mlp.py                       # 表格特征残差 MLP（LayerNorm + Dropout）
│   │   └── cgcnn.py                     # 手写 PyG MessagePassing 门控图卷积 + global_mean_pool
│   └── training/
│       ├── trainer.py                   # 纯手写 PyTorch 训练闭环（早停、Grad Clip、ReduceLROnPlateau、Checkpoint、TensorBoard）
│       └── stage2_benchmark.py          # 同划分对比 Mean / XGBoost / PyTorch MLP / 3D CGCNN
├── scripts/
│   └── run_stage2_crystal_gnn.py        # Stage 2 一键运行入口（亦可通过 `mse-stage2` 启动）
└── tests/
    └── test_stage2_gnn.py               # 超胞 / 平移 / 37° 旋转 / 置换不变性与手写训练闭环测试
```

### 运行命令

```bash
conda activate compmat-ml
cd ~/Ml-for-MSE-exercise

# 1. 运行全套离线单元测试（含 Stage 1 + Stage 2 不变性测试）
pytest -v

# 2. 快速离线冒烟测试（合成 3D 晶体结构）
python scripts/run_stage2_crystal_gnn.py --source synthetic --max-samples 60 --epochs 8 --n-splits 3

# 3. 完整运行 matbench_log_kvrh（10,987 晶体，RTX 5080 GPU）
python scripts/run_stage2_crystal_gnn.py --config configs/stage2_crystal_gnn.yaml

# 4. 查看 TensorBoard 训练与早停曲线
tensorboard --logdir outputs/stage2/tb_logs
```

### `matbench_log_kvrh` 5 折 `GroupKFold(chemsys)` 基准对比（RTX 5080 Laptop GPU）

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

## Stage 3：ASE 晶体建模 + MACE-MP 弛豫与 MD + uMLIP 微调 + 极简 DFT 体验

在 **Stage 1–2** 的表格/图性质预测基线之上，进一步打通“**原子尺度建模 $\to$ 通用神经力场（uMLIP）弛豫与分子动力学 $\to$ 小样本微调闭环 $\to$ 第一性原理 DFT 收敛验证**”全链条物理仿真与工程流水线。

### 新增模块结构

```text
├── configs/
│   ├── stage3_simulation.yaml          # 3.1/3.2 构型参数、MACE-MP 弛豫、NVE/NVT(300/800K) 与分析窗口
│   ├── stage3_md_high_temp.yaml        # 3.2 高温对照组配置（1000/1200K，输出至 outputs/stage3/md_high_temp/）
│   ├── stage3_finetune.yaml            # 3.3 .extxyz 数据契约、mace_run_train 微调超参与 ASE 冒烟校验
│   └── stage3_dft.yaml                 # 3.4 Quantum ESPRESSO (pw.x) Si 截断能与 k 点收敛配置
├── src/mse_ml/sim/
│   ├── structures.py                   # ASE/pymatgen 体相/空位/替位/Slab/Li3OCl Schottky 构建、重叠安检与 P1 CIF 导出
│   ├── relax.py                        # MACECalculator 工厂（支持远程基座或本地 .model）、BFGS/FIRE 弛豫与 Cu 空位形成能
│   ├── md.py                           # VelocityVerlet(NVE) + NoseHooverChain/Langevin(NVT) 引擎与 .extxyz/CSV 采样
│   ├── analysis.py                     # 分数坐标最小镜像 unwrap、质心漂移扣除、RDF g(r) 与多原点 MSD/扩散系数拟合
│   ├── finetune.py                     # REF_energy/REF_forces 契约校验、mace_run_train 调度、微调前后对比与画图
│   └── dft.py                          # ASE + QE pw.x SCF 封装、UPF 赝势管理、espresso.pwo 解析与收敛曲线绘制
├── scripts/
│   ├── run_stage3_build_structures.py  # 3.1 一键构建并导出 6 个晶体 .cif（亦可通过 `mse-stage3-build` 启动）
│   ├── run_stage3_relax.py             # 3.2 结构弛豫与 Cu 空位形成能校核（`mse-stage3-relax`）
│   ├── run_stage3_md.py                # 3.2 NVE/NVT 模拟与轨迹分析，支持 `--analyze-only`（`mse-stage3-md`）
│   ├── run_stage3_finetune.py          # 3.3 uMLIP 微调闭环与 ASE 接入校验（`mse-stage3-finetune`）
│   └── run_stage3_dft.py               # 3.4 Si 平面波赝势 DFT 收敛扫描（`mse-stage3-dft`）
└── tests/
    ├── test_stage3_structures.py       # 真空层换算、Schottky 电荷中性、CIF 往返与重叠拦截单测
    ├── test_stage3_md_analysis.py      # 周期展开、已知扩散率爱因斯坦拟合与 EMT 端到端单测
    ├── test_stage3_finetune.py         # .extxyz 契约校验、训练命令构建与 JSONL 解析单测
    └── test_stage3_dft.py              # QE 输出解析、收敛差值判定与 DFT 绘图单测
```

### 运行命令

```bash
conda activate compmat-ml
cd ~/Ml-for-MSE-exercise

# 1. 运行全套离线单元测试（Stage 1 + Stage 2 + Stage 3 共 19 项）
pytest -v

# 2. Stage 3.1：生成 6 个标准晶体构型（导出 .cif 供 VESTA 检查）
python scripts/run_stage3_build_structures.py

# 3. Stage 3.2：MACE-MP 弛豫与 Cu 空位形成能计算 + NVE/NVT MD 与后处理
python scripts/run_stage3_relax.py
python scripts/run_stage3_md.py
python scripts/run_stage3_md.py --config configs/stage3_md_high_temp.yaml   # 高温对照组 (1000/1200 K)
python scripts/run_stage3_md.py --analyze-only                             # 仅重算 RDF/MSD 并重绘图表

# 4. Stage 3.3：Toy uMLIP 微调闭环（MACE-MP small + .extxyz 契约 + ASE 接入验证）
python scripts/run_stage3_finetune.py

# 5. Stage 3.4：Quantum ESPRESSO (pw.x) 单晶 Si 截断能与 k 点收敛测试（需隔离环境 qe-dft）
python scripts/run_stage3_dft.py
```

### 核心实测结果汇总（RTX 5080 Laptop GPU + QE 7.6）

1. **3.1 ASE 晶体建模（`outputs/stage3/structures/`）**：导出 6 个显式 P1 `.cif` 文件：`cu_bulk_3x3x3`（108 原子，`Fm-3m`）、`cu_vacancy_3x3x3`（107 原子）、`cu_substitutional_ni_3x3x3`（108 原子）、`cu_111_slab`（45 原子，精确 15.00 Å 周期真空隙 + 固定底层 18 原子）、`li3ocl_bulk_3x3x3`（135 原子，`Pm-3m`）、`li3ocl_schottky_3x3x3`（131 原子，$\text{Li}_{79}\text{Cl}_{25}\text{O}_{27}$ 电荷中性空位对）。
2. **3.2 `MACE-MP (small, float32)` 弛豫与 MD（`outputs/stage3/relax/` & `md/` & `md_high_temp/`）**：
   - **Cu 单空位形成能**：先对体相开启 `FrechetCellFilter` 变胞平衡，再定容弛豫空位超胞，得 $E_v^f(\text{unrelaxed}) = 1.0625\text{ eV} \to E_v^f(\text{relaxed}) = \mathbf{1.0349\text{ eV}}$（弛豫释放 `-0.0276 eV`）。
   - **NVE 能量守恒自检**（`cu_bulk_nve`, 108 原子, `dt = 1.0 fs`, 2.0 ps）：均温 `303.24 K`，总能量漂移 **`-0.000037 meV/atom/ps`**，波动比 $\text{Std}(E_{\text{tot}})/\text{Std}(E_p) = \mathbf{0.000218}$。
   - **NVT 四温区对照**（`li3ocl_schottky`, 131 原子, `NoseHooverChainNVT`, 丢弃前 1.0 ps 平衡段）：

| 温度设定 / 目录 | 后半段均温 (K) | 时长 | RDF 首峰高 $g(r_1)$ | $\text{Li}^+$ 最大 MSD (Å²) | 拟合 $D$ ($\text{cm}^2/\text{s}$) | 线性拟合 $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **300 K** (`md`) | 305.11 | 6.0 ps | 2.8943 | 0.1457 | $1.436 \times 10^{-8}$ | 0.0053 |
| **800 K** (`md`) | 804.99 | 6.0 ps | 1.9485 | 0.3346 | $2.577 \times 10^{-8}$ | 0.0069 |
| **1000 K** (`md_high_temp`) | 983.66 | 8.0 ps | 1.7797 | 0.3950 | $1.111 \times 10^{-8}$ | 0.0045 |
| **1200 K** (`md_high_temp`) | 1202.17 | 8.0 ps | 1.6534 | 0.4649 | $7.664 \times 10^{-8}$ | 0.1866 |

   > **物理注记**：随温度升高，RDF 首峰持续展宽且笼内振动平台（`max_msd`）严格单调抬升；6–8 ps 短时程下 300–1000 K 仍处于笼内振动平台（$R^2 \approx 0$ 属统计噪声本底），1200 K 才开始出现跨格点空位跳跃的早期信号（真正进入线性 Fick 扩散区通常需 30–100 ps）。

3. **3.3 Toy uMLIP 微调闭环（`outputs/stage3/finetune/`）**：
   - 基于 36 帧训练 / 12 帧留出验证（Cu32 晶格应变 + 热扰动构型，以保守势 EMT 模拟目标理论基准），在 `MACE-MP (small)` 上微调 40 epoch（耗时 **37.8 s**）。
   - 验证集力 RMSE 从 **`168.48 meV/Å`** 降至 **`4.35 meV/Å`**（降幅 **97.42%**，力 $R^2 = \mathbf{0.999969}$），消零点偏置后相对能量 RMSE 从 `8.97 meV/atom` 降至 **`0.27 meV/atom`**。
   - 微调产出的 `cu_emt_ft.model` 经 `build_mace_calculator` 直接接回 ASE：14 步 `BFGS` 收敛（`fmax = 0.0185 eV/Å`），200 步 NVE 漂移仅 `+0.0070 meV/atom/ps`。
4. **3.4 极简 DFT 收敛验证（`outputs/stage3/dft/`，QE 7.6 `pw.x` + PBE PAW）**：
   - 单晶 Si（2 原子原胞）：`ecutwfc` 在 `40 Ry` 处收敛至 $\le 1\text{ meV/atom}$（`+0.9139 meV/atom`），`kpts` 从 $2^3$（`+1277.71 meV/atom`）单步加密至 $10^3$（47 个 IBZ $k$ 点）跨过 `1 meV/atom` 收敛线；单点 DFT 耗时 7.2–11.2 s，与 131 原子 MACE-MP 单步 ~0.029 s 形成直观算力对照。

### 学习笔记：Stage 3（uMLIP 模拟、微调与 DFT）
1. MD 流程：新建 cif 结构/拉取结构 ->  MACE 弛豫到能量基态 -> 对于 MD 模拟进行预处理 -> 进行迭代，每隔一定模拟步数保留帧进行留档 -> 模拟完成后反过来利用各帧的数据算扩散稀疏等参量
2. uMLIP 微调：检查前序帧中条件是否满足，微调时起初力权重更大。--ema 之后可以调大能量权重
3. 流程中最关键的处理：防止跳变发散，如 MACE 中使用多项式包络， MD 模拟前弛豫至能量基态，在模拟过程中除去平动矢量，并对于穿越晶体边界的位置坐标进行修正。
4. 精确性： MACE 的优势：使用正交球贝塞尔基与球谐函数分别作为密度与角度的基，原生具备角度信息并可以模拟多体震动，两次传播即可得到结果（ stage2 的 CGCNN 采用高斯基，物理拟合度更差，且仅能直接反应键长信息，角度由余弦定理隐式给出，无法模拟多体运动），多项式包络在接近边界处衰减更小，且计算速度快。
5. MACE 相比 DFT 的优势：速度极快，可达传统 DFT 的 1000 倍以上， MACE 在 MD 过程中仅仅求出静态能量和力，动态过程仍然由 VelocityVerlet/NoseHooverChainNVT 等 MD 引擎处理， 整体精度接近 DFT， 且权重文件体积极小，进行微调也极其方便，具有极强的工程可拓展性和迁移性。