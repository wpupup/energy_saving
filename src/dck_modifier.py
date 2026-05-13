"""
DCK 文件修改器
根据采样参数修改 TRNSYS DCK 文件
"""
import os
import re
import shutil
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DCK_TEMPLATE, AUX_FILES, WORKSPACE_DIR, VAR_NAMES, DATASET_DIR,
    OUTPUT_FILES, ensure_dirs,
)


def modify_dck(template_path: str, params: dict, output_path: str, run_dir: str):
    """
    读取模板 DCK，替换参数和路径，写入新文件

    Args:
        template_path: 模板 DCK 路径
        params: 决策变量字典 {name: value}
        output_path: 输出 DCK 路径
        run_dir: 运行目录绝对路径（用于替换 ASSIGN 路径）
    """
    with open(template_path, "rb") as f:
        raw = f.read()

    # 检测行尾
    if b"\r\n" in raw:
        line_end = b"\r\n"
    else:
        line_end = b"\n"

    content = raw.decode("gbk", errors="replace")
    lines = content.split(line_end.decode())

    new_lines = []
    for line in lines:
        modified = _modify_line(line, params, run_dir)
        new_lines.append(modified)

    new_content = line_end.decode().join(new_lines)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="gbk", newline="") as f:
        f.write(new_content)


def _modify_line(line: str, params: dict, run_dir: str) -> str:
    """对单行进行参数替换"""

    # 1. 替换 rejin_t = XX.XXXX
    if "rejin_t" in line and "=" in line and not line.strip().startswith("*"):
        if re.match(r"\s*rejin_t\s*=", line):
            line = f"rejin_t = {params['rejin_t']:.4f}"

    # 2. 替换换热器冷水侧设定温度（Unit14, Unit19, Unit20 的 INITIAL INPUT VALUES）
    # 格式: "74.8 64100 10.0 0.0 40.6112 0"  (第5个值是设定温度)
    hx_units = {
        14: "hx1_cold_set_t",
        19: "hx2_cold_set_t",
        20: "hx3_cold_set_t",
    }

    # 3. 替换热泵启动温度阈值（Unit15, Unit16 的 INITIAL INPUT VALUES）
    # 格式: "0 0 133540 30.1828 1 7 40"  (第4个值是温度阈值)
    hp_units = {
        15: "gshp1_t_l",
        16: "gshp2_t_l",
    }

    # 4. 替换锅炉设定温度（Unit51 的 INITIAL INPUT VALUES）
    # 格式: "10.0 0.0 1 54.0582 0.92 0.95"  (第4个值是设定温度)

    # 5. 替换 ASSIGN 路径
    if line.strip().startswith("ASSIGN"):
        # 替换路径为当前 run 目录
        for fname in list(OUTPUT_FILES.values()) + ["case6.PTI", "heatingload.txt"]:
            if fname in line:
                new_path = os.path.join(run_dir, fname).replace("\\", "/")
                line = re.sub(
                    r'ASSIGN\s+"[^"]*"',
                    f'ASSIGN "{new_path}"',
                    line,
                )
                line = re.sub(
                    r"ASSIGN\s+\S+",
                    f'ASSIGN "{new_path}"',
                    line,
                )
                break
        return line

    return line


def modify_dck_v2(template_path: str, params: dict, output_path: str, run_dir: str):
    """
    基于行状态追踪的 DCK 修改器（更可靠）
    """
    with open(template_path, "rb") as f:
        raw = f.read()

    if b"\r\n" in raw:
        line_end = "\r\n"
    else:
        line_end = "\n"

    content = raw.decode("gbk", errors="replace")
    lines = content.split(line_end)

    new_lines = []
    current_unit = None
    in_initial_values = False
    initial_values_line_idx = 0

    i = 0
    while i < len(lines):
        line = lines[i]

        # 替换 LIST 为 NOLIST（禁止弹出 trace listing 窗口）
        if re.match(r"^\s*LIST\s", line):
            line = re.sub(r"^(\s*)LIST(\s)", r"\1NOLIST\2", line)

        # 检测 UNIT 声明
        unit_match = re.match(r"UNIT\s+(\d+)\s+TYPE", line)
        if unit_match:
            current_unit = int(unit_match.group(1))
            in_initial_values = False

        # 检测 INITIAL INPUT VALUES 标记行
        if "*** INITIAL INPUT VALUES" in line:
            in_initial_values = True
            new_lines.append(line)
            i += 1
            if i < len(lines):
                next_line = lines[i]
                next_line = _replace_initial_values(next_line, current_unit, params)
                new_lines.append(next_line)
            i += 1
            continue

        # 替换 rejin_t
        if re.match(r"^\s*rejin_t\s*=\s*", line) and not line.strip().startswith("*"):
            line = f"rejin_t = {params['rejin_t']:.4f}"

        # 替换 ASSIGN 路径
        if line.strip().startswith("ASSIGN"):
            line = _replace_assign_path(line, run_dir)

        new_lines.append(line)
        i += 1

    new_content = line_end.join(new_lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="gbk", newline="") as f:
        f.write(new_content)


def _replace_initial_values(line: str, unit: int, params: dict) -> str:
    """替换 INITIAL INPUT VALUES 后面那行的指定位置值"""
    if unit is None:
        return line

    hx_units = {14: "hx1_cold_set_t", 19: "hx2_cold_set_t", 20: "hx3_cold_set_t"}
    hp_units = {15: "gshp1_t_l", 16: "gshp2_t_l"}
    boiler_unit = 51

    values = line.split()

    if unit in hx_units:
        # 第5个值（index=4）是冷水侧设定温度
        param_name = hx_units[unit]
        if param_name in params and len(values) > 4:
            values[4] = f"{params[param_name]:.4f}"

    elif unit in hp_units:
        # 第4个值（index=3）是热泵启动温度阈值
        param_name = hp_units[unit]
        if param_name in params and len(values) > 3:
            values[3] = f"{params[param_name]:.4f}"

    elif unit == boiler_unit:
        # 第4个值（index=3）是锅炉设定温度
        if "boiler_set_t" in params and len(values) > 3:
            values[3] = f"{params['boiler_set_t']:.4f}"

    return " ".join(values)


def _replace_assign_path(line: str, run_dir: str) -> str:
    """替换 ASSIGN 行中的文件路径"""
    run_dir_norm = run_dir.replace("\\", "/")

    # 匹配 ASSIGN "path" 或 ASSIGN path
    def replacer(m):
        fname = os.path.basename(m.group(1))
        new_path = f"{run_dir_norm}/{fname}"
        return f'ASSIGN "{new_path}"'

    line = re.sub(r'ASSIGN\s+"([^"]*)"', replacer, line)
    return line


def copy_aux_files(run_dir: str):
    """复制辅助文件到运行目录"""
    os.makedirs(run_dir, exist_ok=True)
    for src in AUX_FILES:
        if os.path.exists(src):
            dst = os.path.join(run_dir, os.path.basename(src))
            if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                shutil.copy2(src, dst)


def run_dck_modification(logger=None):
    """执行 DCK 文件批量修改"""
    import logging
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("dck")

    ensure_dirs()

    sampling_path = os.path.join(DATASET_DIR, "sampling_plan.csv")
    if not os.path.exists(sampling_path):
        logger.error("[DCK修改] 未找到采样方案文件，请先运行采样")
        return []

    df = pd.read_csv(sampling_path, encoding="utf-8-sig")
    logger.info("DCK 文件修改: %d 个样本", len(df))

    dck_paths = []

    for _, row in df.iterrows():
        sample_id = int(row["sample_id"])
        params = {v: row[v] for v in VAR_NAMES}

        run_dir = os.path.join(WORKSPACE_DIR, f"run_{sample_id:04d}")
        dck_name = f"case6_s{sample_id:04d}.dck"
        dck_path = os.path.join(run_dir, dck_name)

        copy_aux_files(run_dir)

        modify_dck_v2(DCK_TEMPLATE, params, dck_path, run_dir)
        dck_paths.append(dck_path)

        if (sample_id + 1) % 100 == 0 or sample_id == len(df) - 1:
            logger.info("  已处理 %d/%d", sample_id + 1, len(df))

    logger.info("DCK 修改完成: 共生成 %d 个 DCK 文件", len(dck_paths))
    return dck_paths


if __name__ == "__main__":
    run_dck_modification()
