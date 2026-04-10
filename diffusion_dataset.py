import argparse
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm


def process_complex_to_1d(signal: np.ndarray, target_len: int = 8704) -> torch.Tensor:
    """
    將複數序列轉成 shape = (2, target_len) 的 float32 tensor
    channel 0 = real
    channel 1 = imag

    規則：
    - 長度不足：補 0
    - 長度過長：截斷
    """
    signal = np.asarray(signal)

    if signal.ndim != 1:
        signal = signal.reshape(-1)

    if len(signal) < target_len:
        pad_size = target_len - len(signal)
        signal = np.pad(signal, (0, pad_size), mode="constant")
    elif len(signal) > target_len:
        signal = signal[:target_len]

    real_part = np.real(signal).astype(np.float32)
    imag_part = np.imag(signal).astype(np.float32)

    return torch.from_numpy(np.stack([real_part, imag_part], axis=0))


def load_required_arrays(project_root: Path) -> Dict[str, np.ndarray]:
    """
    從 run_sdd_final.py 跑完後產生的固定路徑讀取資料
    """
    path_target = project_root / "bridge_tx_remote" / "x_tx.npy"
    path_cond = project_root / "bridge_tx" / "x_tx.npy"
    path_noisy = project_root / "bridge" / "y_adc.npy"

    missing = [str(p) for p in [path_target, path_cond, path_noisy] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"找不到必要輸出檔案: {missing}")

    return {
        "target": np.load(path_target),
        "cond": np.load(path_cond),
        "noisy": np.load(path_noisy),
    }


def build_command(
    project_root: Path,
    local_img: Path,
    remote_img: Path,
    backend: str,
    rsi_scale: float,
    no_digital_sic: bool,
    no_normalize: bool,
    aux_disable_iqpa: Optional[str],
) -> List[str]:
    """
    組出 subprocess command，不使用 shell=True
    """
    cmd = [
        "python",
        str(project_root / "run_sdd_final.py"),
        "--local",
        str(local_img),
        "--remote",
        str(remote_img),
        "--backend",
        backend,
        "--rsi-scale",
        str(rsi_scale),
    ]

    if no_digital_sic:
        cmd.append("--no-digital-sic")

    if no_normalize:
        cmd.append("--no-normalize")

    if aux_disable_iqpa is not None:
        if aux_disable_iqpa not in ("True", "False"):
            raise ValueError("aux_disable_iqpa 只能是 'True'、'False' 或 None")
        cmd.extend(["--aux-disable-iqpa", aux_disable_iqpa])

    return cmd


def run_one_pair(
    project_root: Path,
    local_img: Path,
    remote_img: Path,
    backend: str,
    rsi_scale: float,
    no_digital_sic: bool,
    no_normalize: bool,
    aux_disable_iqpa: Optional[str],
    target_len: int,
    verbose_error: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    單組 local/remote 圖對 -> 跑 run_sdd_final -> 讀取 target/cond/noisy -> tensor 化
    """
    cmd = build_command(
        project_root=project_root,
        local_img=local_img,
        remote_img=remote_img,
        backend=backend,
        rsi_scale=rsi_scale,
        no_digital_sic=no_digital_sic,
        no_normalize=no_normalize,
        aux_disable_iqpa=aux_disable_iqpa,
    )

    result = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        msg = (
            f"[FAILED] {local_img.name} vs {remote_img.name}\n"
            f"Return code: {result.returncode}\n"
        )
        if verbose_error:
            msg += f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}\n"
        else:
            msg += f"STDERR(last 500 chars):\n{result.stderr[-500:]}\n"
        raise RuntimeError(msg)

    arrays = load_required_arrays(project_root)

    # 用 noisy 的 std 做同一筆 sample 的 normalization
    # 避免 target/cond/noisy 尺度不一致
    scale = float(np.std(arrays["noisy"])) + 1e-8

    target = process_complex_to_1d(arrays["target"] / scale, target_len=target_len)
    cond = process_complex_to_1d(arrays["cond"] / scale, target_len=target_len)
    noisy = process_complex_to_1d(arrays["noisy"] / scale, target_len=target_len)

    return {
        "target": target,
        "cond": cond,
        "noisy": noisy,
    }


def get_pairs(pair_root: Path, split: str) -> List[Dict[str, Path]]:
    """
    讀取 data/div2k_robust/{split}/local 和 remote 下的配對
    預期檔名排序後一一對應，例如：
    local_00000.png <-> remote_00000.png
    """
    local_dir = pair_root / split / "local"
    remote_dir = pair_root / split / "remote"

    if not local_dir.exists():
        raise FileNotFoundError(f"找不到資料夾: {local_dir}")
    if not remote_dir.exists():
        raise FileNotFoundError(f"找不到資料夾: {remote_dir}")

    local_imgs = sorted(local_dir.glob("*.png"))
    remote_imgs = sorted(remote_dir.glob("*.png"))

    if len(local_imgs) == 0 or len(remote_imgs) == 0:
        raise RuntimeError(f"{split} split 沒有找到 png 圖片")

    if len(local_imgs) != len(remote_imgs):
        raise RuntimeError(
            f"{split} split local/remote 數量不一致: "
            f"{len(local_imgs)} vs {len(remote_imgs)}"
        )

    pairs = []
    for local_img, remote_img in zip(local_imgs, remote_imgs):
        pairs.append({"local": local_img, "remote": remote_img})

    return pairs


def generate_split_dataset(
    project_root: Path,
    pair_root: Path,
    split: str,
    output_path: Path,
    backend: str,
    rsi_scale: float,
    no_digital_sic: bool,
    no_normalize: bool,
    aux_disable_iqpa: Optional[str],
    target_len: int,
    limit: Optional[int],
    verbose_error: bool,
) -> None:
    pairs = get_pairs(pair_root, split)

    if limit is not None:
        pairs = pairs[:limit]

    print(f"\n=== 生成 {split} dataset ===")
    print(f"pair root : {pair_root}")
    print(f"output    : {output_path}")
    print(f"num pairs : {len(pairs)}")
    print(f"rsi_scale : {rsi_scale}")
    print(f"backend   : {backend}")
    print(f"target_len: {target_len}")
    print(f"no_digital_sic: {no_digital_sic}")
    print(f"no_normalize : {no_normalize}")
    print(f"aux_disable_iqpa: {aux_disable_iqpa}")

    dataset = []
    failures = []

    for idx, pair in enumerate(tqdm(pairs, desc=f"{split}")):
        local_img = pair["local"]
        remote_img = pair["remote"]

        try:
            sample = run_one_pair(
                project_root=project_root,
                local_img=local_img,
                remote_img=remote_img,
                backend=backend,
                rsi_scale=rsi_scale,
                no_digital_sic=no_digital_sic,
                no_normalize=no_normalize,
                aux_disable_iqpa=aux_disable_iqpa,
                target_len=target_len,
                verbose_error=verbose_error,
            )

            # 保留一點 metadata，之後 debug 比較方便
            sample["meta"] = {
                "local_img": str(local_img),
                "remote_img": str(remote_img),
                "index": idx,
                "split": split,
            }

            dataset.append(sample)

        except Exception as e:
            failures.append(
                {
                    "index": idx,
                    "local_img": str(local_img),
                    "remote_img": str(remote_img),
                    "error": str(e),
                }
            )
            print(f"\n[WARN] 跳過第 {idx} 筆: {local_img.name} vs {remote_img.name}")
            print(str(e)[:800])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)

    print(f"\n✅ {split} dataset 已儲存: {output_path}")
    print(f"成功: {len(dataset)} / {len(pairs)}")
    print(f"失敗: {len(failures)}")

    if failures:
        fail_log = output_path.with_suffix(".failures.txt")
        with open(fail_log, "w", encoding="utf-8") as f:
            for item in failures:
                f.write(
                    f"[{item['index']}] "
                    f"local={item['local_img']} | "
                    f"remote={item['remote_img']}\n"
                    f"error={item['error']}\n\n"
                )
        print(f"⚠️ 失敗紀錄已寫入: {fail_log}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=str,
        default=".",
        help="SDD 專案根目錄，裡面要有 run_sdd_final.py",
    )
    parser.add_argument(
        "--pair-root",
        type=str,
        default="data/div2k_robust",
        help="prepare_div2k_robust.py 產生的 pair 根目錄",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="輸出 .pt 檔的資料夾",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="要產生哪些 split",
    )
    parser.add_argument(
        "--target-len",
        type=int,
        default=8704,
        help="固定輸出長度",
    )
    parser.add_argument(
        "--rsi-scale",
        type=float,
        default=3150000.0,
        help="run_sdd_final.py 的 RSI scale",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="pytorch",
        help="run_sdd_final.py backend",
    )
    parser.add_argument(
        "--no-digital-sic",
        action="store_true",
        help="若開啟，呼叫 run_sdd_final.py 時加上 --no-digital-sic",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="若開啟，呼叫 run_sdd_final.py 時加上 --no-normalize",
    )
    parser.add_argument(
        "--aux-disable-iqpa",
        type=str,
        default=None,
        choices=["True", "False"],
        help="是否傳給 run_sdd_final.py 的 --aux-disable-iqpa",
    )
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="train split 只取前 N 筆，適合 smoke test",
    )
    parser.add_argument(
        "--limit-val",
        type=int,
        default=None,
        help="val split 只取前 N 筆，適合 smoke test",
    )
    parser.add_argument(
        "--verbose-error",
        action="store_true",
        help="失敗時印完整 stdout/stderr",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    pair_root = Path(args.pair_root).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not (project_root / "run_sdd_final.py").exists():
        raise FileNotFoundError(f"找不到 run_sdd_final.py: {project_root / 'run_sdd_final.py'}")

    split_limits = {
        "train": args.limit_train,
        "val": args.limit_val,
    }

    for split in args.splits:
        output_path = out_dir / f"sdd_diffusion_dataset_{split}.pt"

        generate_split_dataset(
            project_root=project_root,
            pair_root=pair_root,
            split=split,
            output_path=output_path,
            backend=args.backend,
            rsi_scale=args.rsi_scale,
            no_digital_sic=args.no_digital_sic,
            no_normalize=args.no_normalize,
            aux_disable_iqpa=args.aux_disable_iqpa,
            target_len=args.target_len,
            limit=split_limits[split],
            verbose_error=args.verbose_error,
        )


if __name__ == "__main__":
    main()