import json
import numpy as np
import time
import os
import sys
import shutil

# ============================================================
# 0. 路径设置：保证能找到 config / optimizer
# ============================================================
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(PROJECT_ROOT)

CONFIG_FILE = os.path.join(PROJECT_ROOT, "config", "system_parameters.json")
EFF_TABLE_FILE = os.path.join(PROJECT_ROOT, "config", "pump_performance（0.5步长225-375）.txt")

OUTPUT_DIR = os.path.join(CURRENT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEMP_DIR = os.path.join(CURRENT_DIR, "temp_result")
os.makedirs(TEMP_DIR, exist_ok=True)

from config.system_config import SystemConfig
from optimizer import PumpOptimizer


# ============================================================
# 1. 电价平移
# ============================================================
def shift_tariff(cfg, shift_hour):
    price = np.array(cfg.prices)
    shift_hour = shift_hour % 24
    new_price = np.concatenate([price[shift_hour:], price[:shift_hour]])
    cfg.prices = new_price
    cfg.periods = cfg._parse_periods()
    return new_price


# ============================================================
# 2. 读取 JSON 轨迹（含 cost 和 energy）
# ============================================================
def load_trajectory(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    H = data["time_series_data"]["reservoir_level"]   # 24 点
    Q = data["time_series_data"]["total_flow"]        # 24 点
    price = data["time_series_data"]["electricity_price"]

    total_cost = data["summary"]["total_energy_cost"]
    total_energy = data["summary"]["total_energy"]

    return H, Q, price, total_cost, total_energy


# ============================================================
# 3. 单次运行：返回 T_real, H0, flow(24), level(24), price(24), cost, energy
# ============================================================
def run_with_shift(T, mode_id=2):
    cfg = SystemConfig(period_mode="tou", config_file=CONFIG_FILE)
    cfg.eff_table_file = EFF_TABLE_FILE
    cfg.plant_demand = 45.0

    opt = PumpOptimizer(cfg)

    # ⭐ 强制 save_result 输出到 TEMP_DIR
    opt.cfg.output_dir = TEMP_DIR

    shift_tariff(cfg, T)
    best_x, best_cost = opt.run(mode=mode_id)
    T_real = (T + 8) % 24

    if best_x is None:
        return T_real, None, None, None, None, None, None

    H0_star = opt.cfg.H0

    # 保存 JSON（在 TEMP_DIR）
    json_path = opt.save_result(best_x, best_cost, mode_name=f"T{T_real}")

    # 读取 JSON
    H_raw, Q_raw, price, total_cost, total_energy = load_trajectory(json_path)

    return T_real, H0_star, Q_raw, H_raw, price, total_cost, total_energy


# ============================================================
# 4. 扫描多个交班时刻：构造真实时间顺序的 25 点水位
# ============================================================
def scan_selected_shifts(shift_list, n_runs=1):

    data_dict = {}

    for T in shift_list:
        print(f"\n===== 正在计算交班时刻 T = {T} =====")

        best_T_real = None
        best_H0 = None
        best_flow = None
        best_level = None
        best_price = None
        best_cost = None
        best_energy = None

        for _ in range(n_runs):
            T_real, H0_star, Q_raw, H_raw, price, total_cost, total_energy = run_with_shift(T)
            if Q_raw is None:
                continue

            best_T_real = T_real
            best_H0 = H0_star
            best_flow = Q_raw
            best_level = H_raw
            best_price = price
            best_cost = total_cost
            best_energy = total_energy

        if best_T_real is None:
            continue

        print(f"⭐ T_real = {best_T_real}, H0 = {best_H0} m")

        # ============================================================
        # ⭐ 构造真实时间顺序的 25 点水位
        # ============================================================
        level_25 = [best_H0] + [best_level]

        # ⭐ 构造真实时间顺序的 24 点流量
        flow_24 = [best_flow]

        data_dict[best_T_real] = {
            "H0": float(best_H0),
            "flow": flow_24,
            "level": level_25,
            "price": [float(x) for x in best_price],
            "total_cost": float(best_cost),
            "total_energy": float(best_energy),
        }

    # ⭐ 删除 TEMP_DIR（彻底阻止 modeTxx 文件夹出现）
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    return data_dict


# ============================================================
# 5. 写成 shift_data.py
# ============================================================
def write_data_py(data_dict, plant_demand=45.0, filename="shift_data.py"):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ==================== 自动生成的交班时刻优化结果 ====================\n")
        f.write(f"# 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("# ============================================================\n\n")

        # 写电价
        any_key = next(iter(data_dict.keys()))
        price = data_dict[any_key]["price"]
        f.write("price = [\n    " + ", ".join(f"{p:.4f}" for p in price) + "\n]\n\n")
        f.write(f"plant_demand = {plant_demand}\n\n")

        # 写每个 T_real
        for T_real in sorted(data_dict.keys()):
            d = data_dict[T_real]
            var_name = f"data_T{T_real}"
            f.write(f"{var_name} = {{\n")
            f.write(f"    \"T_real\": {T_real},\n")
            f.write(f"    \"H0\": {d['H0']:.6f},\n")

            # ⭐ flow 是嵌套结构：[[...]]
            f.write("    \"flow\": [\n")
            f.write("        [")
            f.write(", ".join(f"{x:.2f}" for x in d["flow"][0]))
            f.write("]\n")
            f.write("    ],\n")

            # ⭐ level 是嵌套结构：[H0, [...]]
            f.write("    \"level\": [\n")
            f.write(f"        {d['level'][0]:.2f},\n")
            f.write("        [")
            f.write(", ".join(f"{x:.2f}" for x in d["level"][1]))
            f.write("]\n")
            f.write("    ],\n")

            f.write(f"    \"total_cost\": {d['total_cost']:.2f},\n")
            f.write(f"    \"total_energy\": {d['total_energy']:.2f}\n")
            f.write("}\n\n")

    print(f"✅ 数据已写入: {path}")


# ============================================================
# 6. 主程序
# ============================================================
if __name__ == "__main__":
    start_time = time.time()

    #SHIFT_LIST = [0, 3, 8, 11, 14, 16]
    SHIFT_LIST = [11]


    data_dict = scan_selected_shifts(SHIFT_LIST, n_runs=1)

    write_data_py(data_dict, plant_demand=45.0, filename="shift_data.py")

    print("程序运行时间：", time.time() - start_time, "秒")
