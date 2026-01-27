import argparse
import copy
import subprocess
from pathlib import Path
from typing import List

import yaml


def build_config_for_size(base_cfg: dict, size: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("model", {})
    cfg["model"]["family"] = "llada"
    cfg["model"]["size"] = size

    cfg.setdefault("experiment", {})
    run_name = cfg["experiment"].get("name", "llada")
    cfg["experiment"]["name"] = f"{run_name}-{size}"
    cfg["experiment"]["output_dir"] = str(Path("outputs") / f"{run_name}_{size}")

    return cfg


def save_config(cfg: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def run_training(config_path: Path):
    cmd = ["python", "src/train.py", "--config", str(config_path)]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def parse_sizes(raw: List[str]) -> List[str]:
    if not raw:
        return ["tiny", "small", "medium"]
    return raw


def main():
    parser = argparse.ArgumentParser(
        description="Запуск обучения LLaDA для списка размеров (tiny/small/medium)."
    )
    parser.add_argument(
        "--base-config",
        default="configs/train_llada_tiny.yaml",
        help="Базовый YAML-конфиг. Поля model.size/name/output_dir будут переопределены.",
    )
    parser.add_argument(
        "--sizes",
        nargs="*",
        default=["tiny", "small", "medium"],
        help="Список размеров для обучения.",
    )
    parser.add_argument(
        "--generated-dir",
        default="configs/_generated",
        help="Каталог для сгенерированных конфигов.",
    )
    args = parser.parse_args()

    base_path = Path(args.base_config)
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    base_cfg = yaml.safe_load(base_path.read_text())
    sizes = parse_sizes(args.sizes)

    generated_root = Path(args.generated_dir)
    for size in sizes:
        cfg = build_config_for_size(base_cfg, size)
        out_cfg = generated_root / f"{base_path.stem}_{size}.yaml"
        save_config(cfg, out_cfg)
        run_training(out_cfg)


if __name__ == "__main__":
    main()

