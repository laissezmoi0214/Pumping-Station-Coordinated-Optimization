# physics.py

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from physics_core import calc_head, calc_gravity_flow, update_level

class PhysicsCalculator:
    def __init__(self, cfg):
        self.cfg = cfg
        self._load_efficiency_table()
        self._eff_cache = {}

    def _load_efficiency_table(self):
        df = pd.read_csv(self.cfg.eff_table_file, delim_whitespace=True,
                         comment='#', header=None, names=['Q', 'H', 'η', 'NUM'])
        self.kd_tree = KDTree(df[['Q', 'H']].values)
        self.eff_vals = df['η'].values
        self.num_vals = df['NUM'].values

    def get_efficiency_batch(self, Q_arr, H_arr):
        eff_list, num_list = [], []
        for Q, H in zip(Q_arr, H_arr):
            key = (round(float(Q), 2), round(float(H), 2))
            if key in self._eff_cache:
                eff, num = self._eff_cache[key]
            else:
                _, idx = self.kd_tree.query([[Q, H]], k=1)
                eff = self.eff_vals[idx[0]]
                num = self.num_vals[idx[0]]
                self._eff_cache[key] = (eff, num)
            eff_list.append(eff)
            num_list.append(num)
        return np.array(eff_list), np.array(num_list)

    def calc_head(Q, H_res, H_up, k):
        """泵扬程 = 静压差 + 管损"""
        static_head = H_res-H_up   # 上游水位 - 水库水位
        loss_head = k * Q ** 2  # 管损项（如果你有）
        return static_head + loss_head

    def calc_head_batch(self, Q_arr, H_arr, is_left):
        k = self.cfg.k_left if is_left else self.cfg.k_right
        return calc_head(Q_arr, H_arr, self.cfg.H_up, k)

    def calc_gravity_flow(self, H_res, H_up, k_gravity):
        return calc_gravity_flow(H_res, H_up, k_gravity)

    def update_level(self, H_prev, Q_in):
        return update_level(H_prev, Q_in, self.cfg.Q_plant, self.cfg.A, self.cfg.time_step)

    def calc_power_batch(self, Q_arr, H_arr):
        eff_arr, num_arr = self.get_efficiency_batch(Q_arr, H_arr)

        eff_arr = np.where(eff_arr <= 0, 1e-10, eff_arr / 100)
        P_arr = (1000 * 9.81 * Q_arr * H_arr) / (eff_arr * 1000)
        return np.maximum(P_arr, 0), num_arr
