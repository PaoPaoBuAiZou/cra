# 吸阻控制训练与测试（CRA）

基于历史案例检索、LLM 决策和 LightGBM 反事实预测进行控制经验训练及固定测试集评价。训练入口是 `train.py`，测试入口是 `test.py`，支持终端或 IDE 直接运行，无需安装项目本身。

## 1. 安装依赖

使用 Python 3.12（本机验证版本；其他版本未验证）。在仓库根目录执行：

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 则使用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

加载已有 pickle 模型需要兼容的 LightGBM、scikit-learn 等依赖。如果模型反序列化报版本不兼容，请向模型提供者索取导出环境的依赖版本。仅加载可信来源的模型文件。

## 2. 准备单独分发的数据

**GitHub 不包含 `data/`，仅克隆代码还不能开始训练或测试。** 请向项目维护者取得以下文件，并保留目录结构：

```text
data/
├── ctrl_knowledge.db
├── prediction_models/
│   ├── mean_pred/model.pkl
│   └── std_pred/model.pkl
└── prediction_data/front/
    └── MMDD_分片号_merged.csv（全部所需的预拼接前轨数据）
```

- `ctrl_knowledge.db`：包含历史案例的基准知识库；默认测试还要求其中存在经验版本 1。
- 两个 `model.pkl`：均值、标准差预测模型。这里的训练学习控制经验，不重新训练这两个预测模型。
- 前轨 CSV：与固定数据集对应的预拼接输入，模型使用前轨 1/2 道数据。详细命名、字段与窗口要求见 `configs/predictor.yaml`；无需复制 CSV 中历史来源路径所指向的旧电脑目录。
- `data/cache/`：可不分发。默认 `read_write` 模式在首次运行时重新构建预测特征缓存，初次计算可能较慢。
- `data/ctrl_training.db`：可不分发，首次训练会创建。如果要复现他人训练后的经验测试，则需要单独取得对应训练库并设置版本号。

仓库中的 `datasets/hybrid_training_dataset_binary_v3/` 已包含固定训练 100 条、验证 50 条、测试 50 条输入及 SHA256 清单；这些是运行输入，不是训练过程文件。请勿手工修改 JSONL。

## 3. 配置模型服务

复制 `config.local.example.yaml` 为 `config.local.yaml`，将自己的 API 密钥填入 `llm.api_key`。该文件不会提交到 Git。程序会递归合并本机配置与公共 `config.yaml`，也可在本机配置中覆盖模型、服务地址和知识库路径。

也可以设置环境变量 `RESISTANCE_LLM_API_KEY`；非空环境变量中的密钥优先。`config.yaml` 中的 `llm.base_url`、`llm.model` 需与你实际使用的服务匹配。训练和测试都会请求模型服务并产生相应费用。

## 4. 训练与测试

```bash
python checks.py  # 数据库隔离、只读保护及入口导入检查，不请求模型服务
python train.py  # 新建独立训练库并训练
python test.py   # 默认测试基准库的经验版本 1
```

也可在 IDE 中打开对应脚本直接运行；工作目录会自动定位到项目根目录。脚本不接收命令行参数。

首次训练从 `knowledge.baseline` 复制历史案例到 `knowledge.training`，建立空经验基线，不复制基准库中的已有经验。默认 `train.resume: false`，已有训练库时拒绝覆盖；续训时在本机配置中设为 `true`，重新开始则使用新的训练库路径。

**训练结束后，`test.py` 不会自动改为测试新训练库。** 测试训练结果时，在 `config.local.yaml` 中指定实际训练库和已冻结的经验版本，例如：

```yaml
test:
  knowledge_base: data/ctrl_training.db
  version: 2  # 示例；必须替换为该库中实际存在、要评价的版本号
```

测试读取完整固定测试集，以只读方式打开知识库，不初始化或修改经验版本。每次运行的报告和明细写入 `outputs/runs/<train或test>_<时间>_<标识>/`。

## 配置与目录

| 路径 | 用途 | 提交 Git |
|---|---|---|
| `src/`、根目录 Python 脚本 | 源码和运行入口 | 是 |
| `config.yaml`、`configs/` | 公共运行配置、检索、训练、预测参数 | 是 |
| `config.local.example.yaml` | 不含密钥的本机配置示例 | 是 |
| `datasets/` | 固定训练、验证、测试输入 | 是 |
| `docs/`、`字段说明.xlsx` | 项目资料、字段说明 | 是 |
| `data/` | 大型数据、模型、知识库及缓存 | 否 |
| `outputs/` | 运行报告及历史过程文件 | 否 |
| `config.local.yaml`、`.env*` | 本机配置及凭据 | 否 |
| `.venv/`、`__pycache__/` | 本机环境和 Python 缓存 | 否 |

`configs/training.yaml` 的默认并发为 32 个任务、每任务 3 个候选；服务限流或机器资源不足时，可先将 `task_max_workers` 改为 1。`configs/predictor.yaml` 当前启用 `invert_action_mean_change` 临时方向校正，复现实验时请保留并记录该设置。

## 结果解释与验证范围

当前固定数据集属于已有数据重划分后的回看评估，不能将其指标称为从未见过数据上的独立泛化结果。经验来源元数据曾被清理，但不代表已有经验由纯训练生成；历史细节见 `docs/历史案例说明.md`（其中旧目录和脚本为历史记录）。

`checks.py` 依赖单独分发的基准库，不需要模型服务；检查通过仅说明数据库隔离与入口保护有效，不代表完整训练或预测效果已验证。
