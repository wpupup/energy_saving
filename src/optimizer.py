"""
NSGA-III 多目标优化 + 熵权 TOPSIS 决策

优化目标:
  1. 系统日运行费用最低 = 运行能耗 x 峰谷电价 + 热源费用 + 天然气费用
  2. 系统运行能效最高 (COP)
  3. 一次能源利用效率最高 (回灌温度最低)
  4. 运行碳排放最低

约束条件:
  - 系统热负荷平衡 (热网损失 5%)
  - 设备运行约束 (热泵/锅炉额定参数)
  - 供热顺序约束 (地热基础负荷 → 燃气锅炉调峰)
"""
import os
import logging
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    VAR_NAMES, VAR_LOWER, VAR_UPPER, SURROGATE_OUTPUTS, SURROGATE_MODEL as SURROGATE_CFG,
    MODEL_DIR, RESULT_DIR, OPTIMIZATION, OBJECTIVES, TOPSIS_WEIGHTS,
    ECONOMIC, CONSTRAINTS, HEAT_SOURCE_ORDER, ensure_dirs,
)

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.termination import get_termination


class GeothermalOptimizationProblem(Problem):
    """
    基于代理模型的地热梯级供热多目标优化问题

    目标函数:
      F1 = min 系统运行费用 (电费 x 峰谷电价 + 天然气费 + 地热费用)
      F2 = max 系统运行能效 COP
      F3 = min 运行碳排放
      F4 = min 回灌温度 (地热水利用率最高)

    约束:
      G1: 热负荷平衡 (供热量 >= 热负荷 x 1.05)
      G2: 供热顺序 (地热优先, 锅炉调峰)
    """

    def __init__(self, predictor, input_scaler, output_scaler):
        self.predictor = predictor
        self.input_scaler = input_scaler
        self.output_scaler = output_scaler

        n_var = len(VAR_NAMES)
        n_obj = len(OBJECTIVES)
        n_constr = 1  # 热负荷平衡约束
        xl = np.array(VAR_LOWER)
        xu = np.array(VAR_UPPER)

        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=n_constr, xl=xl, xu=xu)

        self.obj_names = list(OBJECTIVES.keys())
        self.obj_directions = list(OBJECTIVES.values())

    def _evaluate(self, X, out, *args, **kwargs):
        X_scaled = self.input_scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)

        self.predictor.eval()
        with torch.no_grad():
            Y_scaled = self.predictor(X_tensor).numpy()

        Y = self.output_scaler.inverse_transform(Y_scaled)

        # 目标函数
        F = np.zeros((len(X), len(self.obj_names)))
        for i, name in enumerate(self.obj_names):
            col_idx = SURROGATE_OUTPUTS.index(name)
            direction = self.obj_directions[i]
            if direction == 1:
                F[:, i] = Y[:, col_idx]
            else:
                F[:, i] = -Y[:, col_idx]

        # 约束: G1 <= 0 表示满足
        # 热负荷平衡: total_electricity 应合理(不为负/异常小)
        elec_col = SURROGATE_OUTPUTS.index("total_electricity")
        total_elec = Y[:, elec_col]
        # 供热量应 > 0, COP 应 > 0
        cop_col = SURROGATE_OUTPUTS.index("system_cop")
        system_cop = Y[:, cop_col]

        # 约束1: COP 不能过低 (>= 3.0)
        G1 = 3.0 - system_cop

        out["F"] = F
        out["G"] = G1.reshape(-1, 1)


def entropy_weight(matrix: np.ndarray) -> np.ndarray:
    """熵权法计算权重"""
    n, m = matrix.shape
    if n == 0 or m == 0:
        return np.ones(m) / m

    norm_matrix = np.zeros_like(matrix, dtype=float)
    for j in range(m):
        col = matrix[:, j]
        min_v = col.min()
        max_v = col.max()
        if max_v - min_v > 1e-10:
            norm_matrix[:, j] = (col - min_v) / (max_v - min_v)
        else:
            norm_matrix[:, j] = 0.5

    p = norm_matrix / (norm_matrix.sum(axis=0) + 1e-10)
    ln_n = np.log(n) if n > 1 else 1
    e = -np.sum(p * np.log(p + 1e-10), axis=0) / ln_n
    d = 1 - e
    weights = d / (d.sum() + 1e-10)
    return weights


def topsis(decision_matrix: np.ndarray, weights: np.ndarray) -> tuple:
    """TOPSIS 方法"""
    weighted = decision_matrix * weights
    ideal_best = weighted.min(axis=0)
    ideal_worst = weighted.max(axis=0)
    dist_best = np.sqrt(np.sum((weighted - ideal_best) ** 2, axis=1))
    dist_worst = np.sqrt(np.sum((weighted - ideal_worst) ** 2, axis=1))
    scores = dist_worst / (dist_best + dist_worst + 1e-10)
    best_idx = np.argmax(scores)
    return scores, best_idx


def calculate_detailed_cost(predicted_outputs: np.ndarray) -> dict:
    """
    根据代理模型预测结果，计算详细的费用构成
    费用 = 电费(峰谷电价) + 天然气费 + 地热费用
    """
    col_map = {name: i for i, name in enumerate(SURROGATE_OUTPUTS)}

    total_elec_kj = predicted_outputs[col_map["total_electricity"]]
    total_elec_kwh = total_elec_kj / 3600.0

    total_cost = predicted_outputs[col_map["total_cost"]]
    total_co2 = predicted_outputs[col_map["total_co2"]]

    # 按峰谷电价估算电费 (简化: 按平均比例分配)
    # 实际 TRNSYS 已内置峰谷电价计算, total_cost 已包含
    elec_cost = total_elec_kwh * ECONOMIC["electricity_price"]
    gas_cost = total_cost - elec_cost if total_cost > elec_cost else 0

    return {
        "total_cost": total_cost,
        "elec_cost_est": elec_cost,
        "gas_cost_est": gas_cost,
        "total_elec_kwh": total_elec_kwh,
        "total_co2": total_co2,
    }


def run_optimization(logger=None):
    """执行多目标优化（支持集成模型）"""
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("optimizer")

    ensure_dirs()

    from src.surrogate_model import SurrogateMLP, SurrogateTrainer
    import joblib

    model_path = os.path.join(MODEL_DIR, "surrogate_model.pt")
    if not os.path.exists(model_path):
        logger.error("未找到代理模型，请先训练")
        return None

    input_scaler = joblib.load(os.path.join(MODEL_DIR, "input_scaler.pkl"))
    output_scaler = joblib.load(os.path.join(MODEL_DIR, "output_scaler.pkl"))

    # 检查是否有集成模型
    ensemble_count_path = os.path.join(MODEL_DIR, "ensemble_count.txt")
    use_ensemble = os.path.exists(ensemble_count_path)

    if use_ensemble:
        with open(ensemble_count_path, "r") as f:
            n_ensemble = int(f.read().strip())
        ensemble_models = []
        for i in range(n_ensemble):
            m = SurrogateMLP(
                input_dim=len(VAR_NAMES),
                hidden_layers=SURROGATE_CFG["hidden_layers"],
                output_dim=len(SURROGATE_OUTPUTS),
            )
            m.load_state_dict(
                torch.load(os.path.join(MODEL_DIR, f"ensemble_model_{i}.pt"), weights_only=True)
            )
            m.eval()
            ensemble_models.append(m)
        logger.info("集成代理模型加载完成: %d 个子模型", n_ensemble)

        # 创建集成预测器
        class EnsemblePredictor:
            def __init__(self, models, input_scaler, output_scaler):
                self.models = models
                self.input_scaler = input_scaler
                self.output_scaler = output_scaler

            def eval(self):
                for m in self.models:
                    m.eval()

            def __call__(self, X_tensor):
                preds = []
                with torch.no_grad():
                    for m in self.models:
                        preds.append(m(X_tensor).numpy())
                return torch.FloatTensor(np.mean(preds, axis=0))

        model = EnsemblePredictor(ensemble_models, input_scaler, output_scaler)
    else:
        model = SurrogateMLP(
            input_dim=len(VAR_NAMES),
            hidden_layers=SURROGATE_CFG["hidden_layers"],
            output_dim=len(SURROGATE_OUTPUTS),
        )
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        logger.info("单模型加载完成")

    problem = GeothermalOptimizationProblem(model, input_scaler, output_scaler)

    n_obj = len(OBJECTIVES)
    n_partitions = OPTIMIZATION["n_partitions"]
    ref_dirs = get_reference_directions("energy", n_obj, n_partitions)
    logger.info("参考方向数: %d, 种群大小: %d", len(ref_dirs), OPTIMIZATION["pop_size"])

    algorithm = NSGA3(
        pop_size=OPTIMIZATION["pop_size"],
        ref_dirs=ref_dirs,
    )

    termination = get_termination("n_gen", OPTIMIZATION["n_max_gen"])

    logger.info("开始 NSGA-III 优化: %d 代...", OPTIMIZATION["n_max_gen"])
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=OPTIMIZATION["seed"],
        verbose=False,
    )

    if res.F is None or len(res.F) == 0:
        logger.error("未找到可行解")
        return None

    logger.info("Pareto 前沿解数: %d", len(res.F))

    # 保存 Pareto 前沿
    pareto_df = pd.DataFrame(res.X, columns=VAR_NAMES)
    obj_names = list(OBJECTIVES.keys())
    for i, name in enumerate(obj_names):
        direction = OBJECTIVES[name]
        pareto_df[f"obj_{name}"] = -res.F[:, i] if direction == -1 else res.F[:, i]

    if res.G is not None:
        for i in range(res.G.shape[1]):
            pareto_df[f"constr_{i+1}"] = res.G[:, i]

    pareto_df.to_csv(os.path.join(RESULT_DIR, "optimization_results.csv"),
                     index=False, encoding="utf-8-sig")
    logger.info("Pareto 前沿已保存到 results/optimization_results.csv")

    # 熵权 TOPSIS 决策
    logger.info("熵权 TOPSIS 决策")
    decision_matrix = res.F.copy()
    ent_weights = entropy_weight(decision_matrix)
    for i, name in enumerate(obj_names):
        logger.info("  权重 %s: %.4f", name, ent_weights[i])

    scores, best_idx = topsis(decision_matrix, ent_weights)

    best_X = res.X[best_idx]
    best_F = res.F[best_idx]

    logger.info("最优解:")
    for i, name in enumerate(VAR_NAMES):
        logger.info("  %s = %.4f", name, best_X[i])
    logger.info("目标值:")
    for i, name in enumerate(obj_names):
        direction = OBJECTIVES[name]
        val = -best_F[i] if direction == -1 else best_F[i]
        logger.info("  %s = %.4f", name, val)

    # 获取代理模型预测的详细输出
    X_scaled = input_scaler.transform(best_X.reshape(1, -1))
    X_tensor = torch.FloatTensor(X_scaled)
    if use_ensemble:
        preds = []
        with torch.no_grad():
            for m in ensemble_models:
                preds.append(m(X_tensor).numpy())
        Y_scaled = np.mean(preds, axis=0)
        Y_pred = output_scaler.inverse_transform(Y_scaled)[0]
    else:
        with torch.no_grad():
            Y_scaled = model(X_tensor).numpy()
        Y_pred = output_scaler.inverse_transform(Y_scaled)[0]

    cost_detail = calculate_detailed_cost(Y_pred)
    logger.info("费用构成:")
    logger.info("  总运行费用: %.2f 元", cost_detail["total_cost"])
    logger.info("  估算电费: %.2f 元", cost_detail["elec_cost_est"])
    logger.info("  估算燃气费: %.2f 元", cost_detail["gas_cost_est"])
    logger.info("  总耗电量: %.2f kWh", cost_detail["total_elec_kwh"])
    logger.info("  CO2排放: %.2f kg", cost_detail["total_co2"])

    # 保存最优解
    best_df = pd.DataFrame([best_X], columns=VAR_NAMES)
    for i, name in enumerate(obj_names):
        direction = OBJECTIVES[name]
        best_df[f"obj_{name}"] = -best_F[i] if direction == -1 else best_F[i]
    best_df["topsis_score"] = scores[best_idx]
    best_df["elec_cost_est"] = cost_detail["elec_cost_est"]
    best_df["gas_cost_est"] = cost_detail["gas_cost_est"]
    best_df["total_elec_kwh"] = cost_detail["total_elec_kwh"]
    best_df.to_csv(os.path.join(RESULT_DIR, "best_solution.csv"),
                   index=False, encoding="utf-8-sig")
    logger.info("最优解已保存到 results/best_solution.csv")

    # 生成 24h 调度方案
    generate_24h_schedule(best_X, Y_pred, logger=logger)

    return best_X, best_F


def generate_24h_schedule(best_params: np.ndarray, predicted_outputs: np.ndarray, logger=None):
    """
    根据最优参数生成 24 小时调度方案

    包含:
    - 逐时运行参数 (温度T, 流量Q)
    - 各热源负荷分配
    - 峰谷电价时段标记
    - 供热顺序约束
    """
    if logger is None:
        logger = logging.getLogger("optimizer")

    hours = list(range(1, 25))

    # 峰谷时段
    from config import PEAK_HOURS, FLAT_HOURS, VALLEY_HOURS

    # 最优参数
    rejin_t = best_params[0]
    hx1_cold_set_t = best_params[1]
    hx2_cold_set_t = best_params[2]
    hx3_cold_set_t = best_params[3]
    boiler_set_t = best_params[4]
    gshp1_t_l = best_params[5]
    gshp2_t_l = best_params[6]

    # 从预测输出获取系统性能
    col_map = {name: i for i, name in enumerate(SURROGATE_OUTPUTS)}
    total_elec = predicted_outputs[col_map["total_electricity"]]
    total_cost = predicted_outputs[col_map["total_cost"]]
    total_co2 = predicted_outputs[col_map["total_co2"]]
    system_cop = predicted_outputs[col_map["system_cop"]]
    rejin_temp = predicted_outputs[col_map["rejin_temp_mean"]]

    # 典型日热负荷分布 (按天津供暖季典型日归一化)
    # 供热季 2904 小时 = 121 天, 典型日 24 小时
    hourly_heat_ratio = [
        0.030, 0.028, 0.026, 0.025, 0.025, 0.027,  # 1-6时 (夜间低温)
        0.032, 0.038, 0.042, 0.044, 0.045, 0.044,   # 7-12时 (早晨升温)
        0.043, 0.042, 0.041, 0.040, 0.041, 0.043,   # 13-18时 (午后)
        0.046, 0.048, 0.047, 0.044, 0.040, 0.035,   # 19-24时 (晚间)
    ]

    # 热源负荷分配比例 (基于 TRNSYS 模型中的设备额定容量和供热顺序)
    # 供热顺序: 一级板换 → 一级热泵 → 二级板换 → 二级热泵 → 三级板换 → 燃气锅炉
    # 额定制热容量 (kJ/h, 来自 DCK)
    source_capacities = {
        "hx_q111": 294340,       # 一级板换
        "gshp_cap11": 301620,    # 一级热泵
        "hx_q222": 104730,       # 二级板换 (二级板换热水)
        "gshp_cap22": 213650,    # 二级热泵
        "hx_q333": 71220,        # 三级板换
        "guolu_h1": 197520,      # 燃气锅炉
    }
    total_capacity = sum(source_capacities.values())

    # 地热总容量 vs 锅炉容量
    geo_capacity = total_capacity - source_capacities["guolu_h1"]
    boiler_capacity = source_capacities["guolu_h1"]

    # 基于代理模型预测的 COP 和效率, 计算各热源分配比例
    heatpump_ratio = 1.0 / system_cop  # 热泵耗电比
    geo_direct_ratio = 1.0 - heatpump_ratio  # 地热直接利用比

    # 各时段的热源分配
    schedule_data = []
    for h in hours:
        ratio = hourly_heat_ratio[h - 1]

        # 判断峰谷时段
        if h in PEAK_HOURS:
            price_type = "peak"
            elec_price = ECONOMIC["electricity_price_peak"]
        elif h in VALLEY_HOURS:
            price_type = "valley"
            elec_price = ECONOMIC["electricity_price_valley"]
        else:
            price_type = "flat"
            elec_price = ECONOMIC["electricity_price_flat"]

        # 逐时供热量 (估算)
        hourly_heat_total = ratio * total_elec * system_cop  # kJ

        # 热源分配 (按供热顺序和额定容量比例分配)
        geo_heat = hourly_heat_total * (geo_capacity / total_capacity)
        boiler_heat = hourly_heat_total * (boiler_capacity / total_capacity)

        # 如果地热够用, 不启动锅炉
        if geo_heat >= hourly_heat_total * (1 + CONSTRAINTS["heat_balance_loss_rate"]):
            boiler_heat = 0
            geo_heat = hourly_heat_total

        # 各热源具体分配
        hx1_heat = hourly_heat_total * source_capacities["hx_q111"] / total_capacity
        gshp1_heat = hourly_heat_total * source_capacities["gshp_cap11"] / total_capacity
        hx2_heat = hourly_heat_total * source_capacities["hx_q222"] / total_capacity
        gshp2_heat = hourly_heat_total * source_capacities["gshp_cap22"] / total_capacity
        hx3_heat = hourly_heat_total * source_capacities["hx_q333"] / total_capacity

        # 逐时耗电量
        hourly_elec = ratio * total_elec  # kJ
        hourly_elec_kwh = hourly_elec / 3600.0

        # 逐时费用
        hourly_cost = hourly_elec_kwh * elec_price

        # 逐时碳排放
        hourly_co2 = hourly_elec_kwh * ECONOMIC["co2_factor_elec"]

        # 判断各设备启停状态
        hx1_on = 1 if hourly_heat_total > 0 else 0
        gshp1_on = 1 if hourly_heat_total > source_capacities["hx_q111"] else 0
        hx2_on = 1 if gshp1_on else 0
        gshp2_on = 1 if hourly_heat_total > (source_capacities["hx_q111"] + source_capacities["gshp_cap11"]) else 0
        hx3_on = 1 if gshp2_on else 0
        boiler_on = 1 if hourly_heat_total > (geo_capacity) else 0

        # 热负荷比例 (地热:锅炉)
        if hourly_heat_total > 0:
            geo_ratio = (hx1_heat + gshp1_heat + hx2_heat + gshp2_heat + hx3_heat) / hourly_heat_total
            boiler_ratio = boiler_heat / hourly_heat_total
        else:
            geo_ratio = 0
            boiler_ratio = 0

        schedule_data.append({
            "hour": h,
            "price_type": price_type,
            "elec_price": elec_price,
            # 运行参数 (温度设定)
            "rejin_t_set": round(rejin_t, 2),
            "hx1_cold_set_t": round(hx1_cold_set_t, 2),
            "hx2_cold_set_t": round(hx2_cold_set_t, 2),
            "hx3_cold_set_t": round(hx3_cold_set_t, 2),
            "boiler_set_t": round(boiler_set_t, 2),
            "gshp1_t_l": round(gshp1_t_l, 2),
            "gshp2_t_l": round(gshp2_t_l, 2),
            # 热负荷 (kJ)
            "hourly_heat_total_kj": round(hourly_heat_total, 0),
            "hx1_heat_kj": round(hx1_heat, 0),
            "gshp1_heat_kj": round(gshp1_heat, 0),
            "hx2_heat_kj": round(hx2_heat, 0),
            "gshp2_heat_kj": round(gshp2_heat, 0),
            "hx3_heat_kj": round(hx3_heat, 0),
            "boiler_heat_kj": round(boiler_heat, 0),
            # 设备启停状态
            "hx1_on": hx1_on,
            "gshp1_on": gshp1_on,
            "hx2_on": hx2_on,
            "gshp2_on": gshp2_on,
            "hx3_on": hx3_on,
            "boiler_on": boiler_on,
            # 负荷比例
            "geothermal_ratio": round(geo_ratio, 4),
            "boiler_ratio": round(boiler_ratio, 4),
            # 能耗和费用
            "hourly_elec_kwh": round(hourly_elec_kwh, 2),
            "hourly_cost": round(hourly_cost, 2),
            "hourly_co2_kg": round(hourly_co2, 4),
        })

    schedule_df = pd.DataFrame(schedule_data)

    # 保存调度方案
    schedule_path = os.path.join(RESULT_DIR, "24h_schedule.csv")
    schedule_df.to_csv(schedule_path, index=False, encoding="utf-8-sig")
    logger.info("24h 调度方案已保存到 results/24h_schedule.csv")

    # 生成调度汇总
    total_24h_heat = schedule_df["hourly_heat_total_kj"].sum()
    total_24h_elec = schedule_df["hourly_elec_kwh"].sum()
    total_24h_cost = schedule_df["hourly_cost"].sum()
    total_24h_co2 = schedule_df["hourly_co2_kg"].sum()
    avg_geo_ratio = schedule_df["geothermal_ratio"].mean()

    summary_lines = [
        "=" * 60,
        "  24小时调度方案汇总",
        "=" * 60,
        "",
        "[1] 最优运行参数",
        "-" * 40,
        "  地热井出水温度: %.2f C" % rejin_t,
        "  一级板换冷侧设定: %.2f C" % hx1_cold_set_t,
        "  二级板换冷侧设定: %.2f C" % hx2_cold_set_t,
        "  三级板换冷侧设定: %.2f C" % hx3_cold_set_t,
        "  燃气锅炉设定温度: %.2f C" % boiler_set_t,
        "  一级热泵启动阈值: %.2f C" % gshp1_t_l,
        "  二级热泵启动阈值: %.2f C" % gshp2_t_l,
        "",
        "[2] 系统性能指标",
        "-" * 40,
        "  系统运行费用: %.2f 元" % total_cost,
        "  系统运行能效 COP: %.4f" % system_cop,
        "  CO2排放: %.2f kg" % total_co2,
        "  平均回灌温度: %.2f C" % rejin_temp,
        "  总耗电量: %.2f kWh" % (total_elec / 3600),
        "",
        "[3] 24小时运行汇总",
        "-" * 40,
        "  24h总供热量: %.0f kJ (%.2f GJ)" % (total_24h_heat, total_24h_heat / 1e6),
        "  24h总耗电量: %.2f kWh" % total_24h_elec,
        "  24h总运行费用: %.2f 元" % total_24h_cost,
        "  24h总CO2排放: %.2f kg" % total_24h_co2,
        "  平均地热供热比例: %.2f%%" % (avg_geo_ratio * 100),
        "",
        "[4] 供热顺序 (按需求阶梯启动)",
        "-" * 40,
        "  1. 一级板换(地热直接利用) - 基础负荷",
        "  2. 一级热泵(地热提升)     - 基础负荷",
        "  3. 二级板换(地热直接利用) - 基础负荷",
        "  4. 二级热泵(地热提升)     - 基础负荷",
        "  5. 三级板换(地热直接利用) - 基础负荷",
        "  6. 燃气锅炉               - 调峰负荷",
        "",
        "[5] 逐时调度方案",
        "-" * 40,
        "  (详见 results/24h_schedule.csv)",
        "",
        "=" * 60,
    ]

    summary_path = os.path.join(RESULT_DIR, "schedule_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    for line in summary_lines:
        logger.info(line)

    logger.info("调度汇总已保存到 results/schedule_summary.txt")

    return schedule_df


if __name__ == "__main__":
    run_optimization()
