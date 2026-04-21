# simulator.py

import numpy as np
from physics import PhysicsCalculator

class Simulator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.phys = PhysicsCalculator(cfg)
        self._cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def simulate(self, pop):
        key = tuple(np.round(pop, 2))
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        self.cache_misses += 1

        if len(pop) == 48:
            pop = np.concatenate([pop, [0.9] * 48])

        Q_L_temp = pop[:24]
        Q_R_temp = pop[24:48]
        state_L = self._discretize_state(pop[48:72])
        state_R = self._discretize_state(pop[72:96])

        Q_L, Q_R, levels = self._run_24h(Q_L_temp, Q_R_temp, state_L, state_R)
        error = self._check_constraints(Q_L, Q_R, levels)

        if error > 0:
            cost, energy, nums, details = 1e9, np.zeros(24), (np.zeros(24), np.zeros(24)), {}
        else:
            cost, energy, nums, details = self._calc_cost_vectorized(Q_L, Q_R, state_L, state_R, levels)

        result = {
            'Q_L': Q_L, 'Q_R': Q_R,
            'state_L': state_L, 'state_R': state_R,
            'levels': levels,
            'cost': cost,
            'energy': energy,
            'nums': nums,
            'error': error,
            'details': details
        }

        self._cache[key] = result
        return result

    def _discretize_state(self, s):
        states = np.zeros(24, dtype=int)
        states[s < 0.2] = 0
        states[(s >= 0.2) & (s < 0.4)] = 1
        states[s >= 0.4] = 2
        return states

    def _run_24h(self, Q_L_temp, Q_R_temp, state_L, state_R):
        Q_L = np.zeros(24)
        Q_R = np.zeros(24)
        levels = np.zeros(24)
        H = self.cfg.H0

        for t in range(24):

            if state_L[t] == 0:
                Q_L[t] = 0
            elif state_L[t] == 1:  # 自流
                Q_R[t] = self.phys.calc_gravity_flow(H, self.cfg.H_up, self.cfg.k_gravity)
            else:  # 加压
                Q_L[t] = Q_L_temp[t]

            if state_R[t] == 0:
                Q_R[t] = 0
            elif state_R[t] == 1:  # 自流
                Q_R[t] = self.phys.calc_gravity_flow(H, self.cfg.H_up, self.cfg.k_gravity)
            else:  # 加压
                Q_R[t] = Q_R_temp[t]

            H = self.phys.update_level(H, Q_L[t] + Q_R[t])
            levels[t] = H

        return Q_L, Q_R, levels

    def _check_constraints(self, Q_L, Q_R, levels):
        error = 0
        error += np.sum(np.maximum(0, self.cfg.H_min - levels) * 10000)
        error += np.sum(np.maximum(0, levels - self.cfg.H_max) * 10000)
        total_vol = (Q_L.sum() + Q_R.sum()) * 3600
        error += max(0, abs(total_vol - self.cfg.W_total) - self.cfg.W_total * 0.0001)


        return error

    def _calc_cost_vectorized(self, Q_L, Q_R, state_L, state_R, levels):
        dt_hour = self.cfg.time_step / 3600
        price = self.cfg.prices

        energy_L = np.zeros(24)
        energy_R = np.zeros(24)
        cost_L = np.zeros(24)
        cost_R = np.zeros(24)
        num_L = np.zeros(24)
        num_R = np.zeros(24)

        # 左侧加压
        mask_L = (state_L == 2)
        if mask_L.any():
            idx_L = np.where(mask_L)[0]
            Q_batch = Q_L[idx_L]
            H_batch = self.phys.calc_head_batch(Q_batch, levels[idx_L], True)  # 扬程
            P_batch, num_batch = self.phys.calc_power_batch(Q_batch, H_batch)  # 功率 kW、台数


            energy_L[idx_L] = P_batch * dt_hour
            cost_L[idx_L] = energy_L[idx_L] * price[idx_L]
            num_L[idx_L] = num_batch

        # 右侧加压
        mask_R = (state_R == 2)
        if mask_R.any():
            idx_R = np.where(mask_R)[0]
            Q_batch = Q_R[idx_R]
            H_batch = self.phys.calc_head_batch(Q_batch, levels[idx_R], False)
            P_batch, num_batch= self.phys.calc_power_batch(Q_batch, H_batch)  # 功率 kW、台数


            energy_R[idx_R] = P_batch * dt_hour
            cost_R[idx_R] = energy_R[idx_R] * price[idx_R]
            num_R[idx_R] = num_batch

        # 如果在加压状态下，某些小时的扬程 <= 0，则认为这是物理上不合理的解
        if np.any(H_batch <= 0):
            # 直接返回一个巨大的惩罚成本，等价于“抛弃这个解”
            big_penalty = 1e9
            energy_zero = np.zeros(24)
            nums_zero = (np.zeros(24), np.zeros(24))
            details = {'energy_L': energy_zero, 'energy_R': energy_zero,
                       'cost_L': energy_zero, 'cost_R': energy_zero}
            return big_penalty, energy_zero, nums_zero, details

        total_energy = energy_L + energy_R
        total_cost = cost_L + cost_R

        details = {
            'energy_L': energy_L,
            'energy_R': energy_R,
            'cost_L': cost_L,
            'cost_R': cost_R,
        }

        return total_cost.sum(), total_energy, (num_L, num_R), details

    def get_cache_stats(self):
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total * 100 if total > 0 else 0
        return {
            'size': len(self._cache),
            'hits': self.cache_hits,
            'misses': self.cache_misses,
            'hit_rate': f"{hit_rate:.1f}%"
        }
# #
# import numpy as np
# from simulator import Simulator
# from config.system_config import SystemConfig
# from optimizer import PumpOptimizer
# from plot3 import plot_optimization_results_from_json
#
# if __name__ == '__main__':
#
#     # 1. 加载配置
#     cfg = SystemConfig()
#
#     # 2. 创建模拟器
#     sim = Simulator(cfg)
#     opt = PumpOptimizer(cfg)  # 只为了用 save_result()
#
#     # 3. 构造一个 pop（示例：全 0.5）
#     # pop 长度必须为 96 = Q_L(24) + Q_R(24) + state_L(24) + state_R(24)
#     Q_pattern = [37.33/2] * 3 + [37.91/2] * 5 + [39.81/2] * 3 + [35.33/2] * 3 + [45/2] * 2 + [57.88/2] * 8
#     states = [0.9] * 24
#     pop = np.array(Q_pattern + Q_pattern + states + states, dtype=float)
#
#     # 4. 调用模拟器
#     result = sim.simulate(pop)
#
#     # 5. 判断可行性
#     if result["error"] == 0:
#         print("方案可行")
#         best_x = pop
#         best_cost = result["cost"]
#         #json_path = opt.save_result(best_x, best_cost, mode_name="manual_test")
#         #plot_optimization_results_from_json(json_path)
#     else:
#         print("方案不可行，error =", result["error"])
#
#     # 6. 打印关键结果
#     print("总成本:", result["cost"])
#     print("水位轨迹:", result["levels"])
#     print("左侧流量 Q_L:", result["Q_L"])
#     print("右侧流量 Q_R:", result["Q_R"])
#     print("能耗:", result["energy"])
