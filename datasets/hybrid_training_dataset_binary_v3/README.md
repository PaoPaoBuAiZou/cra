# 固定数据集 binary_easy_resplit_v3

本目录保留运行所需的固定输入：训练 100 条、验证 50 条、测试 50 条，以及 SHA256 校验清单。
三个 JSONL 从原 outputs/hybrid_training_dataset_binary_v3 原样复制，内容和校验值未变。
manifest 的 partitions 路径已更新；source_hashes 和 prediction_readiness 保留历史构建及验收记录，不代表本机缓存已就绪。
历史构建脚本、旧数据集与过程审计文件不随本次代码发布；此仓库支持使用固定输入运行，不提供从原始生产文件重新划分数据的完整流程。

候选之前已参与特征、预测奖励和案例分析。本版是已有数据的重划分回看评估，不能把指标称为从未见过数据上的独立泛化结果。
