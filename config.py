"""
全局配置文件
TRNSYS 路径、决策变量、优化参数等
"""
import os

# ============================================================
# 项目根目录
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# TRNSYS 路径配置
# ============================================================
TRNSYS_EXE = r"D:\Program Files\TRNSYS18\Exe\TrnEXE64.exe"
TRNSYS_EXE_DIR = os.path.dirname(TRNSYS_EXE)

CASE_DIR = os.path.join(PROJECT_DIR, "case6")
DCK_TEMPLATE = os.path.join(CASE_DIR, "case6.dck")

AUX_FILES = [
    os.path.join(CASE_DIR, "case6.PTI"),
    os.path.join(CASE_DIR, "heatingload.txt"),
    os.path.join(CASE_DIR, "CHN_TIANJIN_TIANJIN_CSWD.epw"),
]

# ============================================================
# 输出目录
# ============================================================
WORKSPACE_DIR = os.path.join(PROJECT_DIR, "sampling_runs")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")


def ensure_dirs():
    for d in [WORKSPACE_DIR, DATASET_DIR, MODEL_DIR, RESULT_DIR]:
        os.makedirs(d, exist_ok=True)


# ============================================================
# 决策变量（7 个）
# rejin_t:       回灌温度(地热井出水温度)
# hx1_cold_set_t: 一级板换冷侧设定温度
# hx2_cold_set_t: 二级板换冷侧设定温度
# hx3_cold_set_t: 三级板换冷侧设定温度
# boiler_set_t:   燃气锅炉供水设定温度
# gshp1_t_l:      一级热泵启动温度阈值
# gshp2_t_l:      二级热泵启动温度阈值
# ============================================================
VAR_NAMES = [
    "rejin_t", "hx1_cold_set_t", "hx2_cold_set_t", "hx3_cold_set_t",
    "boiler_set_t", "gshp1_t_l", "gshp2_t_l",
]

VAR_BOUNDS = {
    "rejin_t":          (30.0, 80.0),
    "hx1_cold_set_t":   (20.0, 50.0),
    "hx2_cold_set_t":   (15.0, 40.0),
    "hx3_cold_set_t":   (10.0, 30.0),
    "boiler_set_t":     (35.0, 70.0),
    "gshp1_t_l":        (20.0, 40.0),
    "gshp2_t_l":        (20.0, 40.0),
}

VAR_DEFAULTS = {
    "rejin_t":          62.8255,
    "hx1_cold_set_t":   40.6112,
    "hx2_cold_set_t":   31.4140,
    "hx3_cold_set_t":   22.4211,
    "boiler_set_t":     54.0582,
    "gshp1_t_l":        30.1828,
    "gshp2_t_l":        31.7915,
}

VAR_LOWER = [VAR_BOUNDS[v][0] for v in VAR_NAMES]
VAR_UPPER = [VAR_BOUNDS[v][1] for v in VAR_NAMES]

# ============================================================
# TRNSYS 输出文件映射
# ============================================================
OUTPUT_FILES = {
    "temperature":      "output_temperature.xls",
    "heatpump_cop":     "output_heatpump_cop.xls",
    "pump_head_freq":   "output_pump_head_freq.xls",
    "hourly_cost":      "output_hourly_cost.xls",
    "hourly_heat":      "output_hourly_heat.xls",
    "temp_diff":        "output_temp_diff.xls",
    "daily_cost":       "output_daily_cost.xls",
    "hourly_elec":      "output_hourly_elec.xls",
    "daily_heat":       "output_daily_heat.xls",
    "gas":              "output_gas.xls",
    "hourly_heatcap":   "output_hourly_heatcap.xls",
}

# ============================================================
# 代理模型输入 / 输出
# 输出: 5个优化目标相关的KPI
# ============================================================
SURROGATE_INPUTS = VAR_NAMES.copy()

SURROGATE_OUTPUTS = [
    "total_cost",           # 系统日运行费用 = 电费 + 天然气费 + 地热费用
    "total_co2",            # 运行碳排放 = 电力碳排放 + 天然气碳排放
    "total_electricity",    # 总耗电量 (kJ)
    "system_cop",           # 系统运行能效 (COP) = 总供热量/总耗电量
    "rejin_temp_mean",      # 平均回灌温度(越低表示地热水利用率越高)
]

# ============================================================
# 代理模型训练参数
# ============================================================
SURROGATE_MODEL = {
    "hidden_layers": [256, 128, 64, 32],
    "learning_rate": 0.0005,
    "epochs": 1000,
    "batch_size": 32,
    "early_stopping_patience": 50,
    "train_ratio": 0.80,
    "val_ratio": 0.10,
    "test_ratio": 0.10,
    "n_ensemble": 5,
}

# ============================================================
# NSGA-III 优化参数
# ============================================================
OPTIMIZATION = {
    "algorithm": "NSGA3",
    "pop_size": 200,
    "n_max_gen": 300,
    "n_partitions": 6,
    "seed": 42,
    "verbose": True,
}

# ============================================================
# 经济参数
# 系统运行费用 = 运行能耗 x 峰谷电价 + 热源费用 + 天然气费用
# ============================================================
ECONOMIC = {
    # 峰谷电价 (元/kWh)
    "electricity_price_peak": 1.2,       # 峰时电价 (8:00-11:00, 18:00-23:00)
    "electricity_price_flat": 0.75,      # 平时电价 (7:00-8:00, 11:00-18:00)
    "electricity_price_valley": 0.35,    # 谷时电价 (23:00-7:00)
    "electricity_price": 0.75,           # 平均电价(兼容)
    # 天然气价格
    "gas_price": 3.5,                    # 元/m3
    # 地热资源费
    "geothermal_price": 0.0,             # 地热资源单价(元/kJ)
    # 碳排放因子
    "co2_factor_elec": 0.5810,           # kgCO2/kWh 电网排放因子
    "co2_factor_gas": 2.1622,            # kgCO2/m3 天然气排放因子
}

# 峰谷时段定义 (小时, 1-24)
PEAK_HOURS = list(range(8, 11)) + list(range(18, 23))    # 峰时
FLAT_HOURS = [7] + list(range(11, 18))                    # 平时
VALLEY_HOURS = list(range(23, 25)) + list(range(1, 7))    # 谷时

# ============================================================
# 优化目标（1 = 最小化, -1 = 最大化）
# 1. 系统日运行费用最低
# 2. 系统运行能效最高 (COP最大)
# 3. 一次能源利用效率最高 (回灌温度最低)
# 4. 运行碳排放最低
# ============================================================
OBJECTIVES = {
    "total_cost":      1,      # 最小化: 系统运行费用最低
    "system_cop":     -1,      # 最大化: 系统运行能效最高
    "total_co2":       1,      # 最小化: 运行碳排放最低
    "rejin_temp_mean": 1,      # 最小化: 回灌温度最低 = 地热水利用率最高
}

TOPSIS_WEIGHTS = {
    "total_cost":      0.30,
    "system_cop":      0.25,
    "total_co2":       0.25,
    "rejin_temp_mean": 0.20,
}

# ============================================================
# 优化约束条件
# ============================================================
CONSTRAINTS = {
    # 热负荷平衡: 系统供热量 >= 热负荷 x (1 + 热网损失率)
    "heat_balance_loss_rate": 0.05,     # 热网损失率 5%

    # 设备运行约束 (TRNSYS模型中已内嵌)
    "heatpump_max_cap": 4138055,        # 热泵最大制热量 (kJ/h) ~额定
    "boiler_max_cap": 4138055,          # 锅炉最大制热量 (kJ/h)
    "heatpump_cop_min": 2.5,            # 热泵最低COP
    "heatpump_cop_max": 8.0,            # 热泵最高COP

    # 供热顺序约束: 地热(基础负荷) → 燃气锅炉(调峰负荷)
    # 通过 TRNSYS 控制器中的 gshp_kz1, gshp_kz2, guolu_kz 实现
    # 即: 当热负荷 < 某阈值时只用板换, >阈值启动热泵, 再大启动锅炉

    # 地热井取热功率约束 (kJ/h)
    "geothermal_max_extraction": 50270,  # 地热井最大取热流量 (kg/h)

    # 换热器约束
    "hx_effectiveness_min": 0.6,        # 换热器最低效率
    "hx_effectiveness_max": 0.95,       # 换热器最高效率
}

# ============================================================
# 供热顺序定义
# 供热顺序: 中深层地热系统(基础负荷) → 燃气锅炉系统(调峰负荷)
# 具体分级: 一级板换 → 一级热泵 → 二级板换 → 二级热泵 → 三级板换 → 燃气锅炉
# ============================================================
HEAT_SOURCE_ORDER = [
    {"name": "一级板换(地热直接利用)", "key": "hx_q111", "type": "geothermal"},
    {"name": "一级热泵(地热提升)", "key": "gshp_cap11", "type": "geothermal"},
    {"name": "二级板换(地热直接利用)", "key": "hx_q222", "type": "geothermal"},
    {"name": "二级热泵(地热提升)", "key": "gshp_cap22", "type": "geothermal"},
    {"name": "三级板换(地热直接利用)", "key": "hx_q333", "type": "geothermal"},
    {"name": "燃气锅炉(调峰)", "key": "guolu_h1", "type": "boiler"},
]

DEFAULT_N_SAMPLES = 500
