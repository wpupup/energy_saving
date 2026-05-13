"""
LHS 拉丁超立方采样模块
使用 scipy.stats.qmc.LatinHypercube 生成采样方案
"""
import os
import logging
import numpy as np
import pandas as pd
from scipy.stats import qmc

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    VAR_NAMES, VAR_LOWER, VAR_UPPER, VAR_DEFAULTS,
    DATASET_DIR, WORKSPACE_DIR, ensure_dirs, DEFAULT_N_SAMPLES,
)


def generate_lhs_samples(n_samples: int, seed: int = 42) -> pd.DataFrame:
    """
    生成 LHS 采样方案并加入基准样本

    Args:
        n_samples: 采样数量
        seed: 随机种子

    Returns:
        DataFrame 包含 n_samples + 1 行（首行为基准参数）
    """
    n_vars = len(VAR_NAMES)
    sampler = qmc.LatinHypercube(d=n_vars, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    lower = np.array(VAR_LOWER)
    upper = np.array(VAR_UPPER)
    samples = qmc.scale(unit_samples, lower, upper)

    df = pd.DataFrame(samples, columns=VAR_NAMES)

    baseline = pd.DataFrame([VAR_DEFAULTS], columns=VAR_NAMES)
    df = pd.concat([baseline, df], ignore_index=True)

    df.insert(0, "sample_id", range(len(df)))

    return df


def load_samples(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def run_sampling(n_samples: int = DEFAULT_N_SAMPLES, logger: logging.Logger = None) -> pd.DataFrame:
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("sampling")

    ensure_dirs()

    logger.info("LHS 采样: 生成 %d + 1 (基准) 个样本", n_samples)

    df = generate_lhs_samples(n_samples)

    save_path = os.path.join(DATASET_DIR, "sampling_plan.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    logger.info("已保存 %d 个样本到 %s", len(df), save_path)

    logger.info("决策变量: %s", VAR_NAMES)
    logger.info("范围: %s", list(zip(VAR_LOWER, VAR_UPPER)))
    logger.info("基准参数: %s", dict(VAR_DEFAULTS))

    return df


if __name__ == "__main__":
    run_sampling(500)
