from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from utils import (
    PROJECT_ROOT,
    attempt_paths,
    configured_data_yaml,
    create_attempt_directories,
    ensure_within,
    import_yolo,
    load_attempt_config,
    mapped_ultralytics_labels,
    remove_tree_within,
    validate_dataset,
)


def _model_reference(value: Any, output_root: Path) -> str:
    model = str(value)
    candidate = Path(model)
    if candidate.is_absolute():
        return str(ensure_within(candidate, PROJECT_ROOT))
    local = PROJECT_ROOT / candidate
    if local.exists() or candidate.parent != Path("."):
        return str(ensure_within(local, PROJECT_ROOT))
    if candidate.suffix.lower() == ".pt":
        return str(output_root / candidate.name)
    return model


def train_from_config(config_path: str | Path, *, overwrite: bool = True) -> Path:
    _, cfg = load_attempt_config(config_path)
    attempt = str(cfg["attempt_name"])
    paths = attempt_paths(attempt)
    data_yaml = configured_data_yaml(cfg, paths)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"attempt 数据配置不存在：{data_yaml}")

    reports = validate_dataset(paths["data"], ("train", "valid"), require_images=True)

    reset_keys = ("training", "weights")
    existing = [path for key in reset_keys if paths[key].exists() for path in paths[key].rglob("*") if path.is_file()]
    if existing and not overwrite:
        raise FileExistsError(f"已有训练或下游结果，当前已启用 --no-overwrite：{existing[0]}")
    if overwrite:
        for key in reset_keys:
            remove_tree_within(paths[key], paths["output"])
    create_attempt_directories(attempt)

    YOLO = import_yolo()
    model = YOLO(_model_reference(cfg["model"], paths["output"]))
    with mapped_ultralytics_labels(reports):
        model.train(
            data=str(data_yaml),
            epochs=int(cfg["epochs"]),
            imgsz=int(cfg["imgsz"]),
            batch=int(cfg["batch"]),
            device=cfg["device"],
            seed=int(cfg["seed"]),
            workers=int(cfg["workers"]),
            pretrained=bool(cfg.get("pretrained", True)),
            patience=int(cfg.get("patience", 100)),
            deterministic=bool(cfg.get("deterministic", True)),
            project=str(paths["output"]),
            name="training",
            exist_ok=True,
            save=True,
        )

    source_weights = paths["training"] / "weights"
    for name in ("best.pt", "last.pt"):
        source = source_weights / name
        if not source.is_file():
            raise FileNotFoundError(f"训练结束但未找到权重：{source}")
        shutil.copy2(source, paths["weights"] / name)
    results_csv = paths["training"] / "results.csv"
    if not results_csv.is_file():
        raise FileNotFoundError(f"训练结束但未找到 results.csv：{results_csv}")
    return results_csv


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one final YOLOv8n configuration.")
    parser.add_argument("--config", default="yolo/configs/train_k5_i1.yaml", help="Project-relative training configuration.")
    parser.add_argument("--no-overwrite", action="store_true", help="禁止覆盖已有训练及下游结果；默认覆盖。")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    print(f"训练结果：{train_from_config(args.config, overwrite=not args.no_overwrite)}")


if __name__ == "__main__":
    main()
