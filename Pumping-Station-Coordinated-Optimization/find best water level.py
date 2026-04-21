import csv
from config.system_config import SystemConfig
from optimizer import PumpOptimizer
import time

def batch_find_H0(opt, Q_list, wide_range=(52, 57), csv_path="H0_results.csv", n_runs=10):
    """
    opt: PumpOptimizer 实例
    Q_list: 多个目标流量，例如 range(20, 61, 5)
    wide_range: 用于寻找 H0* 的宽水位区间
    csv_path: 输出 CSV 文件路径
    """

    # 创建 CSV 文件并写表头
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["流量", "最优初始水位H0*", "总成本", "总能耗", "吨水费用成本"]
        # 为每次运行增加成本列
        for i in range(1, n_runs + 1):
            header.append(f"运行{i}_成本")
        writer.writerow(header)

    # 遍历所有流量
    for Q_plant in Q_list:

        print(f"\n================= 开始计算流量 Q = {Q_plant} =================")
        # 存储每次运行的结果
        all_runs_results = []
        # 运行 n_runs 次
        for run_id in range(1, n_runs + 1):
            print(f"  → 第 {run_id}/{n_runs} 次运行")
            # 每次运行创建新的 optimizer 实例
            opt_run = PumpOptimizer(SystemConfig(period_mode="tou"))
            # 设置目标流量
            opt.cfg.Q_plant = Q_plant
            opt.cfg.W_total = Q_plant * 3600 * 24
            # 设置宽水位区间
            opt.cfg.H_min, opt.cfg.H_max = wide_range

            # 运行 H0 优化
            best_pop, best_cost = opt.run_pressurized_optH0()

            # 如果无可行解
            if best_pop is None:
                all_runs_results.append((None, None, None, None))
                continue

            # run_pressurized_optH0 会自动更新 cfg.H0
            H0_star = opt.cfg.H0

            # 再模拟一次，提取能耗等指标
            result = opt.sim.simulate(best_pop)
            total_energy = result["energy"].sum()

            total_water = (result["Q_L"].sum() + result["Q_R"].sum()) * 3600 / 1000
            cost_per_ton = best_cost / total_water if total_water > 0 else 0

            all_runs_results.append((H0_star, best_cost, total_energy, cost_per_ton))

        # 找到成本最低的运行
        valid_runs = [(i + 1, res) for i, res in enumerate(all_runs_results)
                          if res[0] is not None]  # 过滤掉无效运行
        if not valid_runs:
            print(f"⚠ 流量 {Q_plant} 的所有运行均无可行解")
            continue

        # 按成本排序，找到最低成本的运行
        valid_runs.sort(key=lambda x: x[1][1])  # 按成本排序
        best_run_id, best_result = valid_runs[0]

        H0_star, best_cost, total_energy, cost_per_ton = best_result

        print(f"⭐ 最优结果来自运行 {best_run_id}: H0* = {H0_star:.2f} m, 成本 = {best_cost:.2f}")

        # 写入 CSV
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            row = [
                Q_plant,
                H0_star,
                best_cost,
                total_energy,
                cost_per_ton
            ]
            # 添加每次运行的成本
            for res in all_runs_results:
                row.append(res[1] if res[1] is not None else None)
            writer.writerow(row)

    print(f"\n🎉 所有流量的 H0* 扫描完成，结果已保存到：{csv_path}")


if __name__ == "__main__":

    start_time = time.time()

    opt = PumpOptimizer(SystemConfig(period_mode="tou"))

    # 流量从 20 到 60，步长 5
    Q_list = range(35, 51, 5)

    batch_find_H0(opt, Q_list,n_runs=10)

    end_time = time.time()
    print("程序运行时间：", end_time - start_time, "秒")
