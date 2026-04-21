# physics_core.py

import numpy as np

def calc_head(Q, H_res, H_up, k):
    """扬程公式"""
    return (H_res - H_up) + k * Q**2

def calc_gravity_flow(H_res, H_up, k_gravity):
    """自流流量"""
    dH = H_up - H_res
    return np.sqrt(dH / k_gravity) if dH > 0 else 0

def update_level(H_prev, Q_in, Q_plant, A, dt):
    """水位更新"""
    V = H_prev * A
    V_new = V + (Q_in - Q_plant) * dt
    return max(V_new / A, 0)
