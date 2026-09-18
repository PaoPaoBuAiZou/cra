"""直接运行入口的公共装配逻辑；导入本模块不会训练或调用外部服务。"""

from datetime import datetime
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parent


def load_settings() -> dict:
    """读取公共配置，再递归覆盖不提交的本机配置。"""
    import yaml

    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    local_path = ROOT / "config.local.yaml"
    if local_path.is_file():
        overrides = yaml.safe_load(local_path.read_text(encoding="utf-8")) or {}
        if not isinstance(overrides, dict):
            raise ValueError("config.local.yaml 顶层必须是配置映射")

        def merge(target, source):
            for key, value in source.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = value

        merge(settings, overrides)
    return settings


def run(mode: str) -> dict:
    if mode not in {"train", "test"}:
        raise ValueError("运行类型必须是 train 或 test")
    previous_directory = Path.cwd()
    source = str(ROOT / "src")
    inserted = source not in sys.path
    if inserted:
        sys.path.insert(0, source)
    try:
        os.chdir(ROOT)
        with ExitStack() as resources:
            return _run(mode, resources)
    finally:
        os.chdir(previous_directory)
        if inserted:
            sys.path.remove(source)


def _run(mode: str, resources: ExitStack) -> dict:
    try:
        import yaml
        from resistance_control.hybrid_training_free import HybridPredictiveTrainingFreeLoop, load_hybrid_training_free_config
        from resistance_control.knowledge_workflow import ReadOnlyKnowledgeBase, prepare_training_database, require_version
        from resistance_control.predictor import load_predictor
        from resistance_control.rag_config import load_rag_config
        from resistance_control.training_free import build_training_clients
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"当前 Python 环境缺少依赖 {error.name}。请在 IDE 中选择具备 requirements 文件所列依赖的解释器；项目本身不需要安装。"
        ) from error

    settings = load_settings()
    rag = load_rag_config(settings["configs"]["rag"], llm=settings["llm"])
    training = load_hybrid_training_free_config(settings["configs"]["training"], action_grid=rag["strategy"]["preset_action_grid"])
    predictor_path = Path(settings["configs"]["predictor"])
    predictor_config = yaml.safe_load(predictor_path.read_text(encoding="utf-8"))
    missing = [str(path) for path in predictor_config["predictor"]["models"].values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("缺少预测模型，请修改预测配置中的模型路径：\n" + "\n".join(missing))

    # 在创建训练库和运行目录前验证模型及服务配置；此处不发送请求。
    predictor = resources.enter_context(closing(load_predictor(predictor_path)))
    clients = build_training_clients(rag, training)
    if mode == "train":
        resume = settings["train"]["resume"]
        if not isinstance(resume, bool):
            raise ValueError("train.resume 必须是布尔值 true 或 false")
        kb = prepare_training_database(
            Path(settings["knowledge"]["baseline"]), Path(settings["knowledge"]["training"]), resume=resume
        )
    else:
        kb = ReadOnlyKnowledgeBase(settings["test"].get("knowledge_base") or settings["knowledge"]["baseline"])
        version = settings["test"]["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("test.version 必须是正整数版本号")
        require_version(kb, version)
        training["dataset"]["max_test_per_kind"] = None

    rag["knowledge_base"] = {"path": str(kb.path)}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    output = Path(settings["output_directory"]) / f"{mode}_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    training["output"]["directory"] = str(output / "details")
    loop = HybridPredictiveTrainingFreeLoop(rag, training, kb, predictor, *clients)
    print("开始训练（独立工作库）" if mode == "train" else f"开始测试经验版本 {version}（只读）", flush=True)
    report = loop.run() if mode == "train" else loop.evaluate_test(version)
    report.update({
        "knowledge_base_path": str(kb.path),
        "predictor_config": str(predictor_path),
        "detail_output_directory": training["output"]["directory"],
        "learning_route": "hybrid_predictive",
        "predictor_used": True,
        "predictor_backend_class": type(predictor).__name__,
        "reward_routing": training["reward_routing"],
        "admission_policy": training["admission"],
    })
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"运行完成：{report['status']}\n报告：{report_path.resolve()}")
    return report
