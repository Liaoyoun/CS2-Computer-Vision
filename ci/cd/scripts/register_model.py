"""staging 流程：把 repo 裡 best/ 的模型註冊到 MLflow，並打包成一個 zip 供下載。

由 Jenkinsfile.staging 在 repo 根目錄執行，也可以在本機直接執行：

    python ci/cd/scripts/register_model.py --name cs2-detector

同一份 best.onnx 只會註冊一次：推送只改了程式碼時，沿用既有的模型版本，不會多出重複的版本。
"""

import argparse
import ast
import hashlib
import json
import os
import zipfile
from pathlib import Path

LFS_POINTER_PREFIX = b"version https://git-lfs"
RESULT_FILE = Path("register_result.json")
DESCRIPTION_FILE = Path("register_description.txt")


def build_parser():
    parser = argparse.ArgumentParser(description="註冊 best/ 的模型到 MLflow 並打包")
    parser.add_argument("--name", default="cs2-detector", help="MLflow 上註冊的模型名稱")
    parser.add_argument("--experiment", default="cs2-staging")
    parser.add_argument("--model-dir", default="best", help="best.onnx、best.pt、info.json 所在處")
    parser.add_argument("--data-yaml", default="dataset/data.yaml", help="ONNX 沒有類別名稱時才讀")
    parser.add_argument("--val-dir", default="detect/val", help="驗證圖表，上傳到 MLflow 方便檢視")
    parser.add_argument("--out", default="dist", help="打包好的 zip 放在這裡")
    return parser


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_real_file(path):
    """Git LFS 沒拉下來時，檔案只是一行文字指標。這時候要停下來，不能把指標當模型註冊。"""
    if not path.is_file():
        raise SystemExit(f"找不到 {path}")
    with open(path, "rb") as file:
        if file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            raise SystemExit(f"{path} 是 Git LFS 指標，不是模型檔；checkout 時要執行 git lfs pull")


def metrics_from_info(info):
    """把 run.py 寫的 info.json 換成和 train.py 相同的指標名稱，部署流程的對照表才讀得到。"""
    metrics = {}
    for key, value in info.items():
        if not isinstance(value, (int, float)):
            continue
        if key == "mAP50-95":
            metrics["mAP50_95"] = float(value)
        elif key.endswith("Map50-95"):
            metrics[f"mAP50_95/{key.removesuffix('Map50-95')}"] = float(value)
        else:
            metrics[key] = float(value)
    return metrics


def read_class_names(onnx_model, data_yaml):
    """優先用 Ultralytics 匯出時寫進 ONNX 的類別名稱；dataset/ 不在版控裡，data.yaml 只當備援。"""
    metadata = {prop.key: prop.value for prop in onnx_model.metadata_props}
    if "names" in metadata:
        names = ast.literal_eval(metadata["names"])
    elif data_yaml.is_file():
        import yaml  # MLflow 已經依賴 PyYAML；放在這裡，CI 測試其他函式時不必安裝

        names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    else:
        raise SystemExit(f"best.onnx 裡沒有類別名稱，也找不到 {data_yaml}")
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(class_id): str(name) for class_id, name in names.items()}


def find_registered_version(client, name, onnx_sha):
    """回傳已經註冊過、模型檔內容完全相同的版本；沒有就回傳 None。"""
    for version in client.search_model_versions(f"name='{name}'"):
        if version.tags.get("onnx_sha256") == onnx_sha:
            return version
    return None


def build_package(out_dir, name, version, model_dir, class_names, meta):
    """打包成 <名稱>-v<版本>.zip：模型、指標、類別名稱與來源資訊，解壓縮就能用。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    package = out_dir / f"{name}-v{version}.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_name in ("best.onnx", "best.pt", "info.json"):
            archive.write(model_dir / file_name, file_name)
        archive.writestr("classes.json", json.dumps(class_names, ensure_ascii=False, indent=2))
        archive.writestr("source.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return package


def main():
    args = build_parser().parse_args()

    # 這些套件只有實際註冊時才需要，CI 測試 metrics_from_info 時不必安裝。
    import mlflow
    import mlflow.onnx
    import onnx
    from mlflow import MlflowClient

    model_dir = Path(args.model_dir)
    onnx_path = model_dir / "best.onnx"
    for path in (onnx_path, model_dir / "best.pt"):
        ensure_real_file(path)

    info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
    metrics = metrics_from_info(info)
    onnx_model = onnx.load(str(onnx_path))
    class_names = read_class_names(onnx_model, Path(args.data_yaml))
    onnx_sha = sha256_of(onnx_path)
    git_commit = os.environ.get("GIT_COMMIT", "local")
    branch = os.environ.get("BRANCH_NAME", "local")

    client = MlflowClient()
    existing = find_registered_version(client, args.name, onnx_sha)

    if existing:
        version, run_id = existing.version, existing.run_id
        print(f"best.onnx 沒有變動，沿用已註冊的 {args.name} v{version}")
    else:
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=f"{branch}-{git_commit[:7]}") as run:
            run_id = run.info.run_id
            mlflow.set_tags({"git_commit": git_commit, "branch": branch})
            mlflow.log_params({"source_run": info.get("run", "unknown"), "onnx_sha256": onnx_sha})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(model_dir / "info.json"))
            val_dir = Path(args.val_dir)
            if val_dir.is_dir():
                mlflow.log_artifacts(str(val_dir), artifact_path="validation")

            # 存成單一個 model.onnx（不拆外部權重檔），部署流程下載後直接就能載入。
            model_info = mlflow.onnx.log_model(
                onnx_model,
                name="model",
                registered_model_name=args.name,
                save_as_external_data=False,
            )
            version = str(model_info.registered_model_version)
            client.set_model_version_tag(args.name, version, "onnx_sha256", onnx_sha)
            client.set_model_version_tag(args.name, version, "git_commit", git_commit)

    meta = {
        "model_name": args.name,
        "model_version": str(version),
        "mlflow_run_id": run_id,
        "git_commit": git_commit,
        "branch": branch,
        "onnx_sha256": onnx_sha,
    }
    package = build_package(Path(args.out), args.name, version, model_dir, class_names, meta)
    if not existing:
        # 同一個 zip 也放進 MLflow 的 Run，不經過 Jenkins 也能從 MLflow 介面下載。
        client.log_artifact(run_id, str(package), artifact_path="package")

    summary = {
        **meta,
        "package": package.name,
        "newly_registered": not existing,
        "metrics": {key: value for key, value in metrics.items() if "/" not in key},
    }
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Jenkins 把這一行當成 build 說明，不必另外裝解析 JSON 的外掛。
    note = "新註冊" if not existing else "模型未變動，沿用"
    description = f"{args.name} v{version}（{note}），mAP50 {metrics.get('mAP50', 0):.4f}"
    DESCRIPTION_FILE.write_text(description, encoding="utf-8")
    print(f"模型版本：{args.name} v{version}")
    print(f"打包檔：{package}")


if __name__ == "__main__":
    main()
