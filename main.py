"""
主入口 - 地热梯级供热系统多目标优化流水线
"""
import os
import sys
import argparse
import time
import logging
from datetime import datetime

# 将项目根目录加入 sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from config import ensure_dirs, DEFAULT_N_SAMPLES, RESULT_DIR


def setup_logger():
    """配置日志：同时输出到控制台和文件，带日期时间"""
    log_dir = os.path.join(PROJECT_DIR, "results")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "pipeline.log")

    # 创建 logger
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # 格式
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 文件 handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


log = None


def main():
    parser = argparse.ArgumentParser(description="地热梯级供热系统多目标优化")
    parser.add_argument("--n_samples", type=int, default=DEFAULT_N_SAMPLES,
                        help=f"采样数量（默认 {DEFAULT_N_SAMPLES}）")
    parser.add_argument("--skip_sim", action="store_true",
                        help="跳过 TRNSYS 仿真（使用已有数据）")
    parser.add_argument("--skip_train", action="store_true",
                        help="跳过模型训练（使用已有模型）")
    parser.add_argument("--steps", type=str, default="1-7",
                        help="执行的步骤范围，如 '1-7' 或 '5-7'")
    parser.add_argument("--timeout", type=int, default=600,
                        help="单次 TRNSYS 仿真超时时间（秒）")

    args = parser.parse_args()

    # 解析步骤范围
    if "-" in args.steps:
        start, end = map(int, args.steps.split("-"))
        steps = list(range(start, end + 1))
    else:
        steps = [int(args.steps)]

    global log
    log = setup_logger()

    ensure_dirs()

    log.info("=" * 60)
    log.info("地热梯级供热系统多目标优化流水线 启动")
    log.info("采样数量: %d, 执行步骤: %s, 超时: %ds", args.n_samples, args.steps, args.timeout)
    log.info("=" * 60)

    total_start = time.time()

    # ========== Step 1: LHS 采样 ==========
    if 1 in steps:
        log.info("[Step 1/7] LHS 拉丁超立方采样 开始")
        t0 = time.time()
        from src.sampling import run_sampling
        run_sampling(args.n_samples, logger=log)
        log.info("[Step 1/7] LHS 采样完成, 耗时 %.1fs", time.time() - t0)

    # ========== Step 2: DCK 修改 ==========
    if 2 in steps:
        log.info("[Step 2/7] DCK 文件批量修改 开始")
        t0 = time.time()
        from src.dck_modifier import run_dck_modification
        run_dck_modification(logger=log)
        log.info("[Step 2/7] DCK 修改完成, 耗时 %.1fs", time.time() - t0)

    # ========== Step 3: TRNSYS 仿真 ==========
    if 3 in steps and not args.skip_sim:
        log.info("[Step 3/7] TRNSYS 批量仿真 开始 (超时=%ds)", args.timeout)
        t0 = time.time()
        from src.runner import run_batch

        dck_files = []
        runs_dir = os.path.join(PROJECT_DIR, "sampling_runs")
        for root, dirs, files in os.walk(runs_dir):
            for f in sorted(files):
                if f.endswith(".dck"):
                    dck_files.append(os.path.join(root, f))
        dck_files.sort()

        if dck_files:
            run_batch(dck_files, timeout=args.timeout, logger=log)
        else:
            log.warning("[Step 3/7] 未找到 DCK 文件，跳过仿真")
        log.info("[Step 3/7] TRNSYS 仿真完成, 耗时 %.1fs", time.time() - t0)

    # ========== Step 4: 数据采集 ==========
    if 4 in steps:
        log.info("[Step 4/7] 仿真结果数据采集 开始")
        t0 = time.time()
        from src.data_reader import build_dataset
        build_dataset(logger=log)
        log.info("[Step 4/7] 数据采集完成, 耗时 %.1fs", time.time() - t0)

    # ========== Step 5: 代理模型训练 ==========
    if 5 in steps and not args.skip_train:
        log.info("[Step 5/7] 神经网络代理模型训练 开始")
        t0 = time.time()
        from src.surrogate_model import run_training
        run_training(logger=log)
        log.info("[Step 5/7] 代理模型训练完成, 耗时 %.1fs", time.time() - t0)

    # ========== Step 6 & 7: 优化 + TOPSIS ==========
    if 6 in steps or 7 in steps:
        log.info("[Step 6/7] NSGA-III 多目标优化 + 熵权 TOPSIS 开始")
        t0 = time.time()
        from src.optimizer import run_optimization
        run_optimization(logger=log)
        log.info("[Step 6-7/7] 优化与决策完成, 耗时 %.1fs", time.time() - t0)

    total_time = time.time() - total_start
    log.info("=" * 60)
    log.info("全部完成! 总耗时: %.1f 秒 (%.1f 分钟)", total_time, total_time / 60)
    log.info("日志文件: %s", os.path.join(RESULT_DIR, "pipeline.log"))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
