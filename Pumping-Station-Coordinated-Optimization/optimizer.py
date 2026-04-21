# optimizer.py

import numpy as np
import time
import os
import json
from simulator import Simulator
from optimization.panning_GA import Panning_GA
from schedule_utils import expand_to_hourly, calc_last_period_flow

class PumpOptimizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sim = Simulator(cfg)

    def run_baseline(self):
        Q_half = self.cfg.Q_plant / 2
        pop = np.array([Q_half] * 24 + [Q_half] * 24 + [0.9] * 24 + [0.9] * 24)
        result = self.sim.simulate(pop)
        return pop, result['cost']

    def run_pressurized_optH0(self):
        periods = self.cfg.periods
        n_periods = len(periods)

        # ⭐ 决策变量：H0 + 前 n_periods-1 段流量
        n_dim = 1 + (n_periods - 1)

        # 和 run_pressurized 一致：流量下界从 0 开始
        lb = [53.5] + [0] * (n_periods - 1)
        ub = [54.5] + [self.cfg.Q_range_left[1]] * (n_periods - 1)
        # lb = [self.cfg.H_min] + [0] * (n_periods - 1)
        # ub = [self.cfg.H_max] + [self.cfg.Q_range_left[1]] * (n_periods - 1)

        def build_pop_and_sim(H0, partial_Q):
            """
            完全复用 run_pressurized 的构造逻辑，只是多了一个 H0
            """
            partial_Q = np.array(partial_Q)
            # ⭐ 和 run_pressurized 完全一致的截断
            partial_Q = np.where(partial_Q < self.cfg.Q_range_left[0], 0, partial_Q)

            Q_last = calc_last_period_flow(partial_Q, self.cfg.periods, self.cfg.W_total)
            # ⭐ 和 run_pressurized 一致的可行性判断
            if not (self.cfg.Q_range_left[0] <= Q_last <= self.cfg.Q_range_left[1] or abs(Q_last) < 1e-6):
                return None, None, 1e12  # 用于 objective 的大惩罚

            period_Q = list(partial_Q) + [Q_last]
            hourly_Q = expand_to_hourly(period_Q, periods)
            hourly_Q = np.array(hourly_Q)
            hourly_Q = np.where(hourly_Q < self.cfg.Q_range_left[0], 0, hourly_Q)
            state = np.where(hourly_Q == 0, 0, 0.9)
            pop = np.array(2 * list(hourly_Q) + 2 * list(state))

            # ⭐ 临时修改 H0 做一次模拟
            old_H0 = self.cfg.H0
            self.cfg.H0 = H0
            result = self.sim.simulate(pop)
            self.cfg.H0 = old_H0

            return pop, result, 0.0

        def objective(decision):
            H0 = decision[0]
            partial_Q = decision[1:]

            pop, result, flag = build_pop_and_sim(H0, partial_Q)
            if flag > 0:  # Q_last 不可行
                return 1e12

            return result['cost']

        def constraint(decision):
            H0 = decision[0]
            partial_Q = decision[1:]

            pop, result, flag = build_pop_and_sim(H0, partial_Q)
            if flag > 0:
                # ⭐ 这里必须返回数组
                return np.array([1e12])

            # 和 run_pressurized 一致：只用 error 作为约束
            return np.array([max(0, result['error'])])

        ga = Panning_GA(
            func=objective,
            n_dim=n_dim,
            size_pop=self.cfg.pop_size,
            max_iter=self.cfg.max_iter,
            lb=lb,
            ub=ub,
            constraint_ueq=[constraint],
            n_len=[1] + [p['end'] - p['start'] + 1 for p in periods[:-1]],
            paning_step=0,
            panning_prob=0,
            prob_mut=0.01
        )
        ga.run_with_early_stop(use_feasibility_check=True, use_early_stop=True)
        self.ga = ga

        if ga.best_x is None:
            print("⚠ GA 本次运行无可行解，跳过本次优化")
            return None, None

        best = ga.best_x[0] if ga.best_x.ndim == 2 else ga.best_x
        H0_best = best[0]
        print(f"⭐ 最佳初始水位 H0_best = {H0_best:.2f} m")

        best_partial = np.array(best[1:])
        best_partial = np.where(best_partial < self.cfg.Q_range_left[0], 0, best_partial)

        Q_last = calc_last_period_flow(best_partial, periods, self.cfg.W_total)
        period_Q = list(best_partial) + [Q_last]
        hourly_Q = expand_to_hourly(period_Q, periods)
        hourly_Q = np.array(hourly_Q)
        hourly_Q = np.where(hourly_Q < self.cfg.Q_range_left[0], 0, hourly_Q)
        state = np.where(hourly_Q == 0, 0, 0.9)

        best_pop = np.array(list(hourly_Q) + list(hourly_Q) + list(state) + list(state))

        self.cfg.H0 = H0_best

        return best_pop, float(ga.best_y)

    def run_pressurized(self):
        n_periods = len(self.cfg.periods)
        n_dim = n_periods - 1  # ⭐ 固定水位版本：只优化前 n-1 段流量

        # lb = [self.cfg.Q_range_left[0]] * n_dim
        lb =[0]* n_dim
        ub = [self.cfg.Q_range_left[1]] * n_dim

        def objective(partial_Q):
            # 计算最后一段流量（闭合水量）
            partial_Q = np.array(partial_Q)
            partial_Q = np.where(partial_Q < self.cfg.Q_range_left[0], 0, partial_Q)

            Q_last = calc_last_period_flow(partial_Q, self.cfg.periods, self.cfg.W_total)

            if not (self.cfg.Q_range_left[0] <= Q_last <= self.cfg.Q_range_left[1] or abs(Q_last) < 1e-6):
                return 1e12

            period_Q = list(partial_Q) + [Q_last]
            hourly_Q = expand_to_hourly(period_Q, self.cfg.periods)

            hourly_Q =np.array(hourly_Q)
            hourly_Q = np.where(hourly_Q < self.cfg.Q_range_left[0], 0, hourly_Q)
            state = np.where(hourly_Q == 0, 0, 0.9)  # 0→关机，0.9→加压

            pop = np.array(2*list(hourly_Q) +2* list(state))

            result = self.sim.simulate(pop)
            return result['cost']

        def constraint(partial_Q):
            partial_Q = np.array(partial_Q)
            partial_Q = np.where(partial_Q < self.cfg.Q_range_left[0], 0, partial_Q)

            Q_last = calc_last_period_flow(partial_Q, self.cfg.periods, self.cfg.W_total)
            if not (self.cfg.Q_range_left[0] <= Q_last <= self.cfg.Q_range_left[1] or abs(Q_last) < 1e-6):
                return 1e12

            period_Q = list(partial_Q) + [Q_last]
            hourly_Q = expand_to_hourly(period_Q, self.cfg.periods)
            hourly_Q =np.array(hourly_Q)
            hourly_Q = np.where(hourly_Q < self.cfg.Q_range_left[0], 0, hourly_Q)
            state = np.where(hourly_Q == 0, 0, 0.9)  # 0→关机，0.9→加压
            pop = np.array(2*list(hourly_Q) +2* list(state))
            result = self.sim.simulate(pop)
            return np.array([max(0, result['error'])])

        ga = Panning_GA(
            func=objective,
            n_dim=n_dim,
            size_pop=self.cfg.pop_size,
            max_iter=self.cfg.max_iter,
            lb=lb,
            ub=ub,
            constraint_ueq=[constraint],
            n_len=[p['end'] - p['start'] + 1 for p in self.cfg.periods[:-1]],
            paning_step=0,
            panning_prob=0,
            prob_mut=0.01
        )

        ga.run_with_early_stop(use_feasibility_check=True, use_early_stop=True)
        self.ga = ga

        if ga.best_x is None:
            print("⚠ GA 本次运行无可行解，跳过本次优化")
            return None, None

        best_partial = ga.best_x[0] if ga.best_x.ndim == 2 else ga.best_x
        best_partial = np.array(best_partial)
        best_partial = np.where(best_partial < self.cfg.Q_range_left[0], 0, best_partial)
        Q_last = calc_last_period_flow(best_partial, self.cfg.periods, self.cfg.W_total)
        period_Q = list(best_partial) + [Q_last]
        hourly_Q = expand_to_hourly(period_Q, self.cfg.periods)
        hourly_Q = np.array(hourly_Q)
        hourly_Q = np.where(hourly_Q < self.cfg.Q_range_left[0], 0, hourly_Q)
        state = np.where(hourly_Q == 0, 0, 0.9)

        # ⭐ 固定水位版本的最终 pop
        best_pop = np.array(2*list(hourly_Q) +2* list(state))

        return best_pop, float(ga.best_y)

    def run_hybrid(self):
        n_periods = len(self.cfg.periods)
        lb = [self.cfg.Q_range_right[0]] * n_periods
        ub = [self.cfg.Q_range_right[1]] * n_periods

        def objective(period_Q_R):
            hourly_Q_R = expand_to_hourly(period_Q_R, self.cfg.periods)
            pop = np.array([0] * 24 + hourly_Q_R + [0.25] * 24 + [0.9] * 24)
            result = self.sim.simulate(pop)
            return result['cost']

        def constraint(period_Q_R):
            hourly_Q_R = expand_to_hourly(period_Q_R, self.cfg.periods)
            pop = np.array([0] * 24 + hourly_Q_R + [0.25] * 24 + [0.9] * 24)
            result = self.sim.simulate(pop)
            return np.array([max(0, result['error'])])

        ga = Panning_GA(
            func=objective, n_dim=n_periods, size_pop=self.cfg.pop_size,
            max_iter=self.cfg.max_iter, lb=lb, ub=ub,
            constraint_ueq=[constraint],
            n_len=[p['end'] - p['start'] + 1 for p in self.cfg.periods],
            paning_step=0, panning_prob=0, prob_mut=0.01
        )
        ga.run_with_early_stop(use_feasibility_check=True, use_early_stop=True)

        self.ga = ga

        if ga.best_x is None:
            print("⚠ GA 本次运行无可行解，跳过本次优化")
            return None, None

        best_period_Q = ga.best_x[0] if ga.best_x.ndim == 2 else ga.best_x
        hourly_Q_R = expand_to_hourly(best_period_Q, self.cfg.periods)
        best_pop = np.array([0] * 24 + hourly_Q_R + [0.25] * 24 + [0.9] * 24)

        return best_pop, float(ga.best_y)

    def run_hybrid_mode3(self):
        periods = self.cfg.periods
        n_p = len(periods)

        # 决策变量：Q_L_p, Q_R_p, state_L_p, state_R_p
        n_dim = 4 * n_p

        lb = (
                [self.cfg.Q_range_left[0]] * n_p +  # Q_L_p
                [self.cfg.Q_range_right[0]] * n_p +  # Q_R_p
                [0.0] * n_p +  # state_L_p ∈ [0,1] → 再映射到 {0,1,2}
                [0.0] * n_p  # state_R_p
        )
        ub = (
                [self.cfg.Q_range_left[1]] * n_p +  # Q_L_p
                [self.cfg.Q_range_right[1]] * n_p +  # Q_R_p
                [1.0] * n_p +  # state_L_p
                [1.0] * n_p  # state_R_p
        )


        def objective(x):
            Q_L_p = x[0:n_p]
            Q_R_p = x[n_p:2 * n_p]
            state_L_p = x[2 * n_p:3 * n_p]
            state_R_p = x[3 * n_p:4 * n_p]

            Q_L_24 = expand_to_hourly(Q_L_p, self.cfg.periods)
            Q_R_24 = expand_to_hourly(Q_R_p, self.cfg.periods)
            state_L_24 = expand_to_hourly(state_L_p, self.cfg.periods)
            state_R_24 = expand_to_hourly(state_R_p, self.cfg.periods)

            pop = np.concatenate([Q_L_24, Q_R_24, state_L_24, state_R_24])
            result = self.sim.simulate(pop)

            result = self.sim.simulate(pop)

            state_L = result['state_L']
            state_R = result['state_R']

            return result['cost']

        def constraint(x):
            Q_L_p = x[0:n_p]
            Q_R_p = x[n_p:2 * n_p]
            state_L_p = x[2 * n_p:3 * n_p]
            state_R_p = x[3 * n_p:4 * n_p]

            Q_L_24 = expand_to_hourly(Q_L_p, self.cfg.periods)
            Q_R_24 = expand_to_hourly(Q_R_p, self.cfg.periods)
            state_L_24 = expand_to_hourly(state_L_p, self.cfg.periods)
            state_R_24 = expand_to_hourly(state_R_p, self.cfg.periods)

            pop = np.concatenate([Q_L_24, Q_R_24, state_L_24, state_R_24])
            result = self.sim.simulate(pop)
            return np.array([max(0, result['error'])])

        ga = Panning_GA(
            func=objective, n_dim=n_dim, size_pop=self.cfg.pop_size,
            max_iter=self.cfg.max_iter, lb=lb, ub=ub,
            constraint_ueq=[constraint],
            n_len=[p['end'] - p['start'] + 1 for p in periods] * 4,
            paning_step=0, panning_prob=0, prob_mut=0.01
        )
        ga.run_with_early_stop(use_feasibility_check=True, use_early_stop=True)
        self.ga = ga

        if ga.best_x is None:
            print("⚠ GA 本次运行无可行解")
            return None, None

        best_x = ga.best_x[0] if ga.best_x.ndim == 2 else ga.best_x

        Q_L_p = best_x[0:n_p]
        Q_R_p = best_x[n_p:2 * n_p]
        state_L_p = best_x[2 * n_p:3 * n_p]
        state_R_p = best_x[3 * n_p:4 * n_p]


        Q_L_24 = expand_to_hourly(Q_L_p, self.cfg.periods)
        Q_R_24 = expand_to_hourly(Q_R_p, self.cfg.periods)
        state_L_24 = expand_to_hourly(state_L_p, self.cfg.periods)
        state_R_24 = expand_to_hourly(state_R_p, self.cfg.periods)

        best_pop = np.concatenate([Q_L_24, Q_R_24, state_L_24, state_R_24])
        return best_pop, float(ga.best_y)

    def run(self, mode=1):
        if mode == 1:
            return self.run_pressurized()
        elif mode == 2:
            return self.run_pressurized_optH0()
        else:
            return self.run_baseline()

    def save_result(self, pop, cost,  mode_name="unknown"):
        """
        保存结果（健壮版本）
        - 自动处理不可行解
        - 自动填充缺失字段
        """

        def fix_swap_for_json(result):
            # 复制，避免修改原始 result
            Ls = result['state_L'].copy()
            Rs = result['state_R'].copy()

            QL = result['Q_L'].copy()
            QR = result['Q_R'].copy()

            # ⭐ 从 details 中取能耗和费用
            details = result.get('details', {})
            eL = details.get('energy_L', np.zeros(24)).copy()
            eR = details.get('energy_R', np.zeros(24)).copy()
            cL = details.get('cost_L', np.zeros(24)).copy()
            cR = details.get('cost_R', np.zeros(24)).copy()

            numL, numR = result['nums']
            numL = numL.copy()
            numR = numR.copy()

            # 遍历 24 小时
            for t in range(1, 24):
                prev = (Ls[t - 1], Rs[t - 1])
                curr = (Ls[t], Rs[t])

                # 如果出现左右互换
                if (prev == (1, 2) and curr == (2, 1)) or (prev == (2, 1) and curr == (1, 2)):
                    # 强制保持前一个时段的模式
                    Ls[t], Rs[t] = Ls[t - 1], Rs[t - 1]

                    # 同步交换所有物理量
                    QL[t], QR[t] = QL[t - 1], QR[t - 1]
                    eL[t], eR[t] = eL[t - 1], eR[t - 1]
                    cL[t], cR[t] = cL[t - 1], cR[t - 1]
                    numL[t], numR[t] = numL[t - 1], numR[t - 1]

            # 写回 result
            result['state_L'] = Ls
            result['state_R'] = Rs
            result['Q_L'] = QL
            result['Q_R'] = QR
            result['nums'] = (numL, numR)

            # ⭐ 写回 details（非常关键）
            result['details']['energy_L'] = eL
            result['details']['energy_R'] = eR
            result['details']['cost_L'] = cL
            result['details']['cost_R'] = cR

            return result

        result0 = self.sim.simulate(pop)

        if mode_name == "mode3":
            result = fix_swap_for_json(result0)
        else:
            result = result0
        details = result.get('details', {})

        # 判断是否不可行解
        infeasible = ('cost_L' not in details) or ('cost_R' not in details) \
                     or ('energy_L' not in details) or ('energy_R' not in details)

        if infeasible:
            print("⚠ 警告：不可行解，details 字段不完整，将使用 0 填充并标记为 infeasible")

            # 用 24 个 0 填充缺失字段
            details = {
                'energy_L': np.zeros(24),
                'energy_R': np.zeros(24),
                'cost_L': np.zeros(24),
                'cost_R': np.zeros(24)
            }

        # 计算吨水费用和单元能耗
        total_water = (result['Q_L'].sum() + result['Q_R'].sum()) * 3600 / 1000  # 千吨
        total_energy = result['energy'].sum()

        # 平均扬程（加权）
        mask_pump = (result['state_L'] == 2) | (result['state_R'] == 2)
        avg_head = 0
        if mask_pump.any():
            H_avg = np.mean(result['levels'][mask_pump])
            avg_head = H_avg - self.cfg.H_up

        # 构建输出
        output = {
            "optimization_info": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": mode_name,
                "infeasible": bool(infeasible),  # ⭐ 新增：标记是否不可行
                "optimal_total_cost": int(round(cost)),
                "total_water_demand": self.cfg.W_total,
                "plant_demand": self.cfg.Q_plant,
                "initial_reservoir_level": self.cfg.H0,
                "upstream_level": self.cfg.H_up
            },

            "time_series_data": {
                "left_flow": [round(float(x), 2)  for x in result['Q_L']],
                "right_flow": [round(float(x), 2)  for x in result['Q_R']],
                "total_flow": [round(float(result['Q_L'][t] + result['Q_R'][t]), 2) for t in range(24)],
                "left_state": [int(x) for x in result['state_L']],
                "right_state": [int(x) for x in result['state_R']],
                "reservoir_level": [round(float(x),2) for x in result['levels']],
                "left_energy": [int(round(x)) for x in details['energy_L']],
                "right_energy": [int(round(x)) for x in details['energy_R']],
                "total_energy": [int(round(x)) for x in result['energy']],
                "left_energy_cost": [int(round(x)) for x in details['cost_L']],
                "right_energy_cost": [int(round(x)) for x in details['cost_R']],
                "total_energy_cost": [int(round(details['cost_L'][t] + details['cost_R'][t])) for t in range(24)],
                "electricity_price": [float(x) for x in self.cfg.prices],
                "left_pump_count": [int(x) for x in result['nums'][0]],
                "right_pump_count": [int(x) for x in result['nums'][1]]
            },

            "summary": {
                "actual_water_supply": int(round((result['Q_L'].sum() + result['Q_R'].sum()) * 3600)),
                "target_water_supply": self.cfg.W_total,
                "completion_rate": round((result['Q_L'].sum() + result['Q_R'].sum()) * 3600 / self.cfg.W_total * 100,2),
                "total_energy": int(round(total_energy)),
                "left_total_energy": int(round(details['energy_L'].sum())),
                "right_total_energy": int(round(details['energy_R'].sum())),
                "total_energy_cost": int(round(cost)),
                "left_total_energy_cost": int(round(details['cost_L'].sum())),
                "right_total_energy_cost": int(round(details['cost_R'].sum())),
                "cost_per_ton": round(cost / total_water,2) if total_water > 0 else 0,
                "energy_per_ktm": round(total_energy / (total_water * avg_head),2) if (total_water * avg_head) > 0 else 0,
                "max_reservoir_level": round(float(np.max(result['levels'])), 2),
                "min_reservoir_level": round(float(np.min(result['levels'])), 2),
                "avg_reservoir_level": round(float(np.mean(result['levels'])), 2),
                "final_reservoir_level": round(result['levels'][-1],2)
            },

            "performance_stats": self.sim.get_cache_stats()
        }

        # 保存文件
        mode_folder = f"./output/mode{mode_name}"  # ⭐ 自动按模式分类
        os.makedirs(mode_folder, exist_ok=True)

        # 文件名不再包含 mode 名称
        fname = f"result_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path = f"{mode_folder}/{fname}"

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        return path
