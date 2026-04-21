import json
import os

import numpy as np

class SystemConfig:
    def __init__(self, config_file="./config/system_parameters.json",
                 period_mode="tou", period_length=1):
        """
        period_mode:
            "tou"  → 按电价变化自动分段（你现在的逻辑）
            "fixed" → 按固定时长分段（period_length 小时一段）
        period_length:
            固定时长模式下的时段长度（1,2,3,4,6,8,12,24）
        """


        with open(config_file, encoding="utf-8") as f:
            cfg = json.load(f)

        self.period_mode = period_mode
        self.period_length = period_length

        sys_p = cfg['system_parameters']
        self.time_step = sys_p['time_step']
        self.prices = np.array(sys_p['electricity_prices'])

        res_p = cfg['reservoir_parameters']
        self.H0 = res_p['initial_level']
        self.H_min = res_p['min_level']
        self.H_max = res_p['max_level']
        self.A = res_p['base_area']
        self.Q_plant = res_p['plant_demand']
        self.W_total = 86400 * self.Q_plant

        self.H_up = cfg['upstream_parameters']['fixed_level']
        self.k_gravity = cfg['gravity_loss_coefficient']

        pump_p = cfg['pump_parameters']
        self.k_left = self.k_gravity
        self.k_right = self.k_gravity
        self.Q_range_left = pump_p['left_side']['flow_range']
        self.Q_range_right = pump_p['right_side']['flow_range']

        opt_p = cfg['optimization_parameters']
        self.max_iter = opt_p['max_iterations']
        self.pop_size = opt_p['population_size']

        self.eff_table_file = pump_p.get("performance_table_file",
                                         "config/pump_performance（0.5步长225-375）.txt")

        # ⭐ 关键：periods 根据 mode 自动生成
        self.periods = self._parse_periods()

    def _parse_periods(self):
        if self.period_mode == "fixed":
            L = self.period_length
            return [
                {"start": i, "end": min(i + L - 1, 23), "price": None}
                for i in range(0, 24, L)
            ]

        # 默认：按电价变化自动分段（TOU）
        periods = []
        p0 = round(self.prices[0], 4)
        start = 0
        for t in range(1, 24):
            p = round(self.prices[t], 4)
            if p != p0:
                periods.append({'start': start, 'end': t - 1, 'price': p0})
                p0, start = p, t
        periods.append({'start': start, 'end': 23, 'price': p0})
        return periods

    def clone(self, **kwargs):
        new = SystemConfig.__new__(SystemConfig)
        new.__dict__ = self.__dict__.copy()
        for k, v in kwargs.items():
            setattr(new, k, v)
        if 'Q_plant' in kwargs:
            new.W_total = 86400 * new.Q_plant
        return new
