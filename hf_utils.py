import os
from huggingface_hub import hf_hub_download


def _local_files_only():
    """是否仅使用本地缓存文件。默认允许联网下载；设置环境变量
    HF_HUB_OFFLINE=1 可强制离线模式（适用于无外网环境）。"""
    return os.getenv("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes")


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename=None):
    os.makedirs("./checkpoints", exist_ok=True)
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=model_filename,
        cache_dir="./checkpoints",
        local_files_only=_local_files_only(),
    )
    if config_filename is None:
        return model_path
    config_path = hf_hub_download(
        repo_id=repo_id,
        filename=config_filename,
        cache_dir="./checkpoints",
        local_files_only=_local_files_only(),
    )

    return model_path, config_path
