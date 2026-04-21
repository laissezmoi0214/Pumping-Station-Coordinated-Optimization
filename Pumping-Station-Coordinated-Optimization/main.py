# main.py

from config.system_config import SystemConfig
from optimizer import PumpOptimizer
from plot3 import plot_optimization_results_from_json
import time

import numpy as np

from schedule_utils import expand_to_hourly
from simulator import Simulator

if __name__ == "__main__":

    start_time = time.time()

    #cfg = SystemConfig (period_mode="fixed", period_length=1)
    cfg = SystemConfig(period_mode="tou")
    # cfg.plant_demand = 45.0
    # cfg.W_total = cfg.plant_demand * 86400
    opt = PumpOptimizer(cfg)

    mode_id = 1

    best_x, best_cost = opt.run(mode= mode_id)

    if best_x is not None:
        json_path = opt.save_result(best_x, best_cost, mode_name=f"mode{mode_id}")
        plot_optimization_results_from_json(json_path)

    end_time = time.time()
    run_time = end_time - start_time  # 计算运行时间
    print("程序的运行时间为：", run_time, "秒")

