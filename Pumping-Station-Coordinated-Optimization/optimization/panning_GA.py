import sko
import numpy as np
import numba
from numba import njit, int32
from sko.tool_kit import x2gray
from scipy.ndimage import shift


class Panning_GA(sko.GA.GA):
  def __init__(
      self,
      func,
      n_dim,
      size_pop=50,
      max_iter=200,
      prob_mut=0.001,
      feasible_patience=300,
      lb=-1,
      ub=1,
      constraint_eq=tuple(),
      constraint_ueq=tuple(),
      precision=1e-7,
      early_stop=None,
      panning_range=tuple(),
      paning_step=5,
      panning_prob=0.05,
      n_len=None
  ):
    if n_len is None:
      self.n_len = np.array([n_dim])
    else:
      self.n_len = np.array(n_len)
    self.panning_range = panning_range
    self.paning_step = paning_step
    self.panning_prob = panning_prob

    self.feasible_patience = feasible_patience

    super().__init__(
        func, n_dim, size_pop, max_iter, prob_mut, lb, ub, constraint_eq,
        constraint_ueq, precision, early_stop
    )
    self.history_best =[]

    # ============ 在这里添加早停方法 ============

  def run_with_early_stop(
          self,
          patience=200,
          min_improvement_ratio=0.001,
          verbose=False,
          use_feasibility_check=True,
          use_early_stop=True
  ):
      self.history_best = []
      self.history_best_x = []

      best_cost = None
      best_x = None
      no_improvement = 0

      for gen in range(self.max_iter):
          # 一代 GA
          self.X = self.chrom2x(self.Chrom)
          self.Y = self.x2y()

          # -------------------------------
          # ⭐ 可行性判断（可选）
          # -------------------------------
          feasible_mask = (self.Y < 1e10)
          feasible_count = feasible_mask.sum()

          if use_feasibility_check:
              if gen < self.feasible_patience and feasible_count == 0:
                  # 前 N 代无可行解 → 继续迭代，但不更新 best
                  if verbose:
                      print(f"代 {gen + 1}: （无可行解）")
                  self.ranking()
                  self.selection()
                  self.crossover()
                  self.mutation()
                  continue

              elif gen >= self.feasible_patience and feasible_count == 0:
                  # 超过 N 代仍无可行解 → 终止
                  if verbose:
                      print(f" 前 {self.feasible_patience} 代没有出现可行解，本次 GA 终止")
                  self.best_x = None
                  self.best_y = None
                  return self

          # -------------------------------
          # ⭐ GA 演化（原样保留）
          # -------------------------------
          self.ranking()
          self.selection()
          self.crossover()
          self.mutation()

          # -------------------------------
          # ⭐ 可行解优先（可选）
          # -------------------------------
          if use_feasibility_check and feasible_count > 0:
              feasible_Y = self.Y[feasible_mask]
              feasible_X = self.X[feasible_mask]
              idx = feasible_Y.argmin()
              current_best = feasible_Y[idx]
              current_x = feasible_X[idx].copy()
          else:
              # 不启用可行性判断 → 使用原始 GA 行为
              idx = self.Y.argmin()
              current_best = self.Y[idx]
              current_x = self.X[idx].copy()

          # 记录收敛曲线
          self.history_best.append(current_best)
          self.history_best_x.append(current_x)

          # -------------------------------
          # ⭐ 初始化 best
          # -------------------------------
          if best_cost is None:
              best_cost = current_best
              best_x = current_x
              if verbose:
                  print(f"代 {gen + 1}: {current_best:.2f} 元 (初始化)")
              continue

          # -------------------------------
          # ⭐ 改进判断
          # -------------------------------
          improvement_ratio = (best_cost - current_best) / max(abs(best_cost), 1)

          if improvement_ratio > min_improvement_ratio:
              best_cost = current_best
              best_x = current_x
              no_improvement = 0
              if verbose:
                  print(f"代 {gen + 1}: {current_best:.2f} 元 ↓ (改进 {improvement_ratio * 100:.3f}%)")
          else:
              no_improvement += 1
              if verbose and (gen + 1) % 10 == 0:
                  print(f"代 {gen + 1}: {current_best:.2f} 元 ({no_improvement} 代无改进)")

          # ⭐ 早停（可选）
          # -------------------------------
          if use_early_stop and no_improvement >= patience:
              if verbose:
                  print(f" 早停于第 {gen + 1} 代 (连续 {patience} 代无改进，最优 {best_cost:.2f} 元)")
              break

      # 保存最终结果
      self.best_y = best_cost
      self.best_x = best_x
      return self

  def mutation(self):
    mask = np.random.rand(self.size_pop, self.len_chrom) < self.prob_mut
    self.Chrom ^= mask

    panning = np.random.randint(
        self.paning_step * 2 + 1, size=(self.size_pop, )
    ) - self.paning_step
    mask = np.random.rand(self.size_pop) > self.panning_prob
    panning[mask] = 0

    self.Chrom = roll(
        self.n_len, self.Chrom.astype(float), panning.astype(float),
        self.Lind.astype(float)
    ).astype(int)

  def crossover(self):
    # 以概率panning_prob随机取一部分流量，这部分流量数据随机向上或向下取值，然后再做GA交叉
    mask = np.random.rand(self.size_pop, len(self.Lind)) < self.panning_prob
    mask = mask.astype(int)
    mask = np.repeat(mask, self.Lind, axis=1)
    chrom_up = shift(self.Chrom, [0, self.Lind[0]], cval=0)
    chrom_down = shift(self.Chrom, [0, -self.Lind[-1]], cval=0)
    mask_up = (chrom_up ^ self.Chrom) & mask
    chrom_up = self.Chrom ^ mask_up
    maks_down = (chrom_down ^ self.Chrom) & mask
    chrom_down = self.Chrom ^ maks_down
    mask2 = np.random.choice(
        self.size_pop, np.random.randint(self.size_pop), replace=False
    )
    chrom_down[mask2] = chrom_up[mask2]
    self.Chrom = chrom_down
    super().crossover()
    return self.Chrom

  def x2chrom(self, x, noise=1):
    """
    :param x: 1d array
    :param noise: float
    :return: 2d array
    设定初值
    """
    x = np.array(x)
    if x.shape == (1, self.n_dim):
      pass
    elif x.shape == (self.size_pop, self.n_dim):
      pass
    elif x.shape == (self.n_dim):
      x = x.reshape(1, self.n_dim)
    elif x.shape[-1] == self.n_dim and len(x.shape) == 2:
      x = x[np.random.choice(x.shape[0], self.size_pop)]
    elif not x:
      x = np.random.random([self.size_pop, self.n_dim]
                          ) * (self.lb - self.ub) + self.ub
    else:
      raise ValueError('x shape error')
    noise = (np.random.random([self.size_pop, self.n_dim]) - 0.5) * noise * 2
    # x *= 1.4
    x = noise + x
    x = np.clip(x, self.lb, self.ub)
    chrom = np.stack(x2gray(x, self.n_dim, self.lb, self.ub,
                            self.precision)).astype(int)
    return chrom


@njit
def roll(
    n_list=np.array([]), A=np.array([[]]), r=np.array([]), Lind=np.array([])
):
  """
  对矩阵 A 的列进行滚动操作。

  参数:
  n_list (numpy.ndarray): 每个子矩阵的列数列表。
  A (numpy.ndarray): 需要进行滚动操作的矩阵。
  r (numpy.ndarray): 每个子矩阵的滚动步长。
  Lind (numpy.ndarray): 每个子矩阵的列索引列表。

  返回:
  numpy.ndarray: 经过滚动操作后的矩阵 A。

  详细说明:
  1. 根据 n_list 和 Lind 将矩阵 A 分割成多个子矩阵。
  2. 对每个子矩阵，根据 r 的值进行滚动操作。
  3. 将滚动后的子矩阵重新组合成矩阵 A 并返回。
  """
  bias = 0
  lind_bias = 0
  for idx, n_len in enumerate(n_list):
    col_num = int(sum(Lind[lind_bias:lind_bias + n_len]))
    A_p = A[:, bias:bias + col_num]
    r_p = np.zeros_like(r)

    for idx, step in enumerate(r):
      if step > 0:
        step = sum(Lind[lind_bias:lind_bias + step])
      elif step < 0:
        step = -sum(Lind[step + lind_bias + n_len:lind_bias + n_len])
      r_p[idx] = step

    # 添加保护：防止空范围
    if A_p.shape[1] // n_len <= 0:
      # 如果范围为空，跳过这个子矩阵
      bias += col_num
      lind_bias += n_len
      continue

    range_mat = np.random.randint(0, A_p.shape[1] // n_len, (A_p.shape[0], 2))
    range_mat *= n_len
    roll_lenth = np.abs(range_mat[:, 1] - range_mat[:, 0])
    r_p = np.remainder(r_p, roll_lenth).astype(numba.int_)

    for idx in range(A_p.shape[0]):
      a, b = range_mat[idx]
      if a > b:
        a, b = b, a
      elif a == b:
        continue

      roll_slice = A_p[idx][a:b]
      roll_slice = np.roll(roll_slice, -r_p[idx])

      A_p[idx][a:b] = roll_slice

    A[:, bias:bias + col_num] = A_p
    bias += col_num
    lind_bias += n_len
  return A


if __name__ == "__main__":

  def func(x):
    return np.sum(x**2)

  ga = Panning_GA(func=func, n_dim=3, size_pop=4, max_iter=100, precision=1)
  ga.run()
