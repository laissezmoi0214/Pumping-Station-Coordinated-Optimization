# schedule_utils.py

def expand_to_hourly(period_Q, periods):
    """把按电价时段的流量展开成 24 小时流量"""
    hourly_Q = []
    for i, Q in enumerate(period_Q):
        period = periods[i]
        hourly_Q.extend([Q] * (period['end'] - period['start'] + 1))
    return hourly_Q


def calc_last_period_flow(partial_Q, periods, W_total):
    """根据前几个时段的流量，计算最后一个时段的补偿流量"""
    total_water = 0
    for i, Q in enumerate(partial_Q):
        period = periods[i]
        hours = period['end'] - period['start'] + 1
        total_water += Q * hours * 3600

    last_period = periods[-1]
    last_hours = last_period['end'] - last_period['start'] + 1
    water_needed = W_total - total_water * 2

    return water_needed / (3600 * last_hours * 2) if last_hours > 0 else 0
