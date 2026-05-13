"""
仿真结果读取与数据集构建
解析 TRNSYS 输出的 xls 文件（gbk 编码的 tab 分隔文本）
"""
import os
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    WORKSPACE_DIR, DATASET_DIR, VAR_NAMES, OUTPUT_FILES,
    SURROGATE_OUTPUTS, ECONOMIC, ensure_dirs,
)


def read_trnsys_xls(filepath: str) -> pd.DataFrame:
    """
    读取 TRNSYS 输出的 xls 文件（实际是 tab 分隔文本，gbk 编码）

    Returns:
        DataFrame，成功返回数据，失败返回空 DataFrame
    """
    if not os.path.exists(filepath):
        return pd.DataFrame()

    try:
        with open(filepath, "r", encoding="gbk", errors="replace") as f:
            lines = f.readlines()

        # 找到数据开始的行（含 "Period" 或 "TIME" 或 "time" 或 "Month"）
        header_idx = -1
        for i, line in enumerate(lines):
            stripped = line.strip().lower()
            if any(kw in stripped for kw in ["period", "time", "month"]):
                header_idx = i
                break

        if header_idx < 0:
            return pd.DataFrame()

        # 解析表头（仅用于列数参考）
        headers = lines[header_idx].strip().split("\t")
        n_cols = len(headers)

        # 解析数据行
        data_rows = []
        for line in lines[header_idx + 1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                row = []
                for v in parts:
                    try:
                        row.append(float(v))
                    except (ValueError, TypeError):
                        row.append(v)
                data_rows.append(row)

        if not data_rows:
            return pd.DataFrame()

        # 确保列数一致
        for row in data_rows:
            while len(row) < n_cols:
                row.append(np.nan)

        # 使用数字列名避免中文编码问题
        col_names = [f"col_{i}" for i in range(n_cols)]
        df = pd.DataFrame(data_rows, columns=col_names[:max(len(r) for r in data_rows)])

        # 尝试将所有列转为 numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except Exception as e:
        print(f"    读取 {os.path.basename(filepath)} 失败: {e}")
        return pd.DataFrame()


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def extract_kpi(run_dir: str) -> dict:
    """
    从一个 run 目录的所有输出文件中提取关键性能指标

    Returns:
        dict: {output_name: value}
    """
    kpi = {}

    # 1. 从 hourly_cost.xls 读取费用和碳排放
    cost_file = os.path.join(run_dir, OUTPUT_FILES["hourly_cost"])
    cost_df = read_trnsys_xls(cost_file)

    if not cost_df.empty:
        # 逐时费用文件：找包含 sum/累计 的列，或者直接求和
        numeric_cols = cost_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 10:
            # 按 dataset_latest.csv 的列名推断
            # 列序: dianfei(电费), ranqifei(燃气费), dire_feiyong(地热费用), 
            #        system_feiyong(系统费用), co2paifang(CO2排放)
            col_list = list(numeric_cols)
            # 最后几列通常是累计值
            kpi["dianfei_sum"] = cost_df[col_list[6]].sum() if len(col_list) > 6 else 0
            kpi["ranqifei_sum"] = cost_df[col_list[7]].sum() if len(col_list) > 7 else 0
            kpi["dire_feiyong_sum"] = cost_df[col_list[8]].sum() if len(col_list) > 8 else 0
            kpi["system_feiyong_sum"] = cost_df[col_list[9]].sum() if len(col_list) > 9 else 0
            kpi["co2paifang_sum"] = cost_df[col_list[10]].sum() if len(col_list) > 10 else 0

    # 2. 从 heatpump_cop.xls 读取 COP
    cop_file = os.path.join(run_dir, OUTPUT_FILES["heatpump_cop"])
    cop_df = read_trnsys_xls(cop_file)
    if not cop_df.empty:
        numeric_cols = cop_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 2:
            # 两个热泵的 COP
            cop_values = cop_df[numeric_cols].values.flatten()
            cop_valid = cop_values[cop_values > 0]
            kpi["avg_cop"] = np.mean(cop_valid) if len(cop_valid) > 0 else 0

    # 3. 从 temperature.xls 读取回灌温度
    temp_file = os.path.join(run_dir, OUTPUT_FILES["temperature"])
    temp_df = read_trnsys_xls(temp_file)
    if not temp_df.empty:
        numeric_cols = temp_df.select_dtypes(include=[np.number]).columns
        # 回灌温度通常在某一列
        if len(numeric_cols) >= 1:
            # 使用第一列之后的数据
            for col in numeric_cols:
                vals = temp_df[col].dropna().values
                if len(vals) > 0 and np.mean(vals) > 0 and np.mean(vals) < 100:
                    kpi[f"temp_col_{col}"] = np.mean(vals)

    # 4. 从 gas.xls 读取天然气消耗
    gas_file = os.path.join(run_dir, OUTPUT_FILES["gas"])
    gas_df = read_trnsys_xls(gas_file)
    if not gas_df.empty:
        numeric_cols = gas_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 1:
            kpi["ranqi_m3_sum"] = gas_df[numeric_cols[0]].sum()

    return kpi


def extract_kpi_v2(run_dir: str, sample_id: int) -> dict:
    """
    从一个 run 目录的所有输出文件中提取关键性能指标
    基于列数和行数来识别文件类型（不依赖文件名）
    """
    kpi = {"sample_id": sample_id}

    # 收集所有 xls 文件及其元信息
    file_info = []
    for f in os.listdir(run_dir):
        if f.endswith(".xls") or f.endswith(".XLS"):
            fpath = os.path.join(run_dir, f)
            size = os.path.getsize(fpath)
            if size < 100:
                continue
            df = read_trnsys_xls(fpath)
            if not df.empty:
                file_info.append({
                    "name": f,
                    "size": size,
                    "ncols": df.shape[1],
                    "nrows": df.shape[0],
                    "df": df,
                })

    # 按类型处理
    for info in file_info:
        ncols = info["ncols"]
        nrows = info["nrows"]
        df = info["df"]

        # 9列, ~2904行 → hourly_heatcap
        if ncols == 9 and nrows > 1000:
            _extract_hourly_heatcap(df, kpi)

        # 3列, ~2904行 → heatpump_cop
        elif ncols == 3 and nrows > 1000:
            _extract_cop(df, kpi)

        # 2列, ~2904行 → gas
        elif ncols == 2 and nrows > 1000:
            _extract_gas(df, kpi)

    # 区分两个 12 列文件: hourly_elec 和 temperature
    candidates_12col = [info for info in file_info
                        if info["ncols"] == 12 and info["nrows"] > 1000]

    if len(candidates_12col) >= 2:
        # 判断哪个是 elec：elec 的 col_7 (dianfei) 值较大
        for info in candidates_12col:
            df = info["df"]
            col7_mean = df["col_7"].mean() if "col_7" in df.columns else 0
            if col7_mean > 50:
                # dianfei mean 通常在 200~600 之间
                _extract_hourly_elec(df, kpi)
            else:
                _extract_temperature(df, kpi)
    elif len(candidates_12col) == 1:
        df = candidates_12col[0]["df"]
        col7_mean = df["col_7"].mean() if "col_7" in df.columns else 0
        if col7_mean > 50:
            _extract_hourly_elec(df, kpi)
        else:
            _extract_temperature(df, kpi)

    # 汇总指标
    if "system_feiyong_sum" in kpi:
        kpi["total_cost"] = kpi["system_feiyong_sum"]
    if "co2paifang_sum" in kpi:
        kpi["total_co2"] = kpi["co2paifang_sum"]
    if "total_p_sum" in kpi:
        kpi["total_electricity"] = kpi["total_p_sum"]
    if "ranqi_m3_sum" in kpi:
        kpi["total_gas"] = kpi["ranqi_m3_sum"]

    # system_cop = 总制热量 / 总耗电量
    if "heating_met1_sum" in kpi and "total_p_sum" in kpi:
        if kpi["total_p_sum"] > 0:
            kpi["system_cop"] = kpi["heating_met1_sum"] / kpi["total_p_sum"]
    elif "avg_cop" in kpi:
        kpi["system_cop"] = kpi["avg_cop"]

    return kpi


def _extract_hourly_elec(df, kpi):
    """从逐时耗电文件提取数据 (12列)"""
    col_map = {
        1: "gshp_p11", 2: "gshp_p22", 3: "fhc_pump_p",
        4: "zfq_pump_p", 5: "yuance_pump", 6: "total_p",
        7: "dianfei", 8: "ranqifei", 9: "dire_feiyong",
        10: "system_feiyong", 11: "co2paifang",
    }
    for idx, name in col_map.items():
        col = f"col_{idx}"
        if col in df.columns:
            vals = df[col].dropna()
            kpi[f"{name}_sum"] = vals.sum()
            kpi[f"{name}_mean"] = vals.mean()
            kpi[f"{name}_max"] = vals.max()


def _extract_hourly_heatcap(df, kpi):
    """从逐时制热文件提取数据 (9列)"""
    heatcap_map = {
        1: "gshp_cap11", 2: "gshp_cap22",
        3: "hx_q111", 4: "hx_q222", 5: "hx_q333",
        6: "guolu_h1", 7: "heating_met1", 8: "loss",
    }
    for idx, name in heatcap_map.items():
        col = f"col_{idx}"
        if col in df.columns:
            vals = df[col].dropna()
            kpi[f"{name}_sum"] = vals.sum()
            kpi[f"{name}_mean"] = vals.mean()
            kpi[f"{name}_max"] = vals.max()


def _extract_cop(df, kpi):
    """从 COP 文件提取数据 (3列)"""
    if "col_1" in df.columns and "col_2" in df.columns:
        cop1 = df["col_1"].dropna().values
        cop2 = df["col_2"].dropna().values
        cop1 = cop1[cop1 > 0]
        cop2 = cop2[cop2 > 0]
        if len(cop1) > 0 and len(cop2) > 0:
            kpi["avg_cop"] = (np.mean(cop1) + np.mean(cop2)) / 2


def _extract_gas(df, kpi):
    """从天然气文件提取数据 (2列)"""
    if "col_1" in df.columns:
        kpi["ranqi_m3_sum"] = df["col_1"].sum()
        kpi["ranqi_m3_mean"] = df["col_1"].mean()


def _extract_temperature(df, kpi):
    """从温度文件提取回灌温度 (12列, col_2=回灌温度)"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) >= 3:
        rejin_col = numeric_cols[2]
        vals = df[rejin_col].dropna().values
        vals = vals[(vals > 0) & (vals < 100)]
        if len(vals) > 0:
            kpi["rejin_temp_mean"] = np.mean(vals)
            kpi["rejin_temp_min"] = np.min(vals)


def build_dataset(logger=None) -> pd.DataFrame:
    """扫描所有 run 目录，构建完整数据集"""
    import logging
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("data_reader")

    ensure_dirs()

    sampling_path = os.path.join(DATASET_DIR, "sampling_plan.csv")
    if not os.path.exists(sampling_path):
        logger.error("未找到采样方案文件")
        return pd.DataFrame()

    samples_df = pd.read_csv(sampling_path, encoding="utf-8-sig")
    logger.info("数据采集: %d 个样本待处理", len(samples_df))

    all_records = []
    success_count = 0
    fail_count = 0

    for _, row in samples_df.iterrows():
        sample_id = int(row["sample_id"])
        run_dir = os.path.join(WORKSPACE_DIR, f"run_{sample_id:04d}")

        # 检查是否有 xls 输出文件
        xls_files = [f for f in os.listdir(run_dir) if f.endswith(".xls")] if os.path.exists(run_dir) else []
        if not xls_files:
            continue

        kpi = extract_kpi_v2(run_dir, sample_id)

        if "total_cost" not in kpi:
            fail_count += 1
            continue

        record = {"sample_id": sample_id}
        for v in VAR_NAMES:
            record[v] = row[v]
        record.update(kpi)
        record["status"] = "success"

        all_records.append(record)
        success_count += 1

        if (success_count + fail_count) % 50 == 0:
            logger.info("  已处理 %d/%d (成功=%d)", success_count + fail_count, len(samples_df), success_count)

    if not all_records:
        logger.error("没有成功提取到任何数据")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)

    save_path = os.path.join(DATASET_DIR, "full_dataset.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    logger.info("数据采集完成: 成功=%d, 失败=%d, 共 %d/%d", success_count, fail_count, success_count, len(samples_df))
    logger.info("数据集形状: %s, 保存到 %s", df.shape, save_path)

    return df


if __name__ == "__main__":
    build_dataset()
