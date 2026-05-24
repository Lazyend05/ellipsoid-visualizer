#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旋转椭球面上法截面、法截弧与大地线的三维可视化
================================================

本脚本实现旋转椭球模型上法截面(normal section)、法截弧(normal section curve)
和大地线(geodesic)的三维可视化,帮助直观理解大地测量学中这三个核心概念。

大地测量学背景:
  - 法截面: 包含椭球面上某点处法线的平面
  - 法截弧: 法截面与椭球面的交线（一个椭圆）
  - 大地线: 椭球面上两点间的最短路径（双重弯曲的空间曲线）
  - 两点间有两条法截弧（分别用过P1和P2法线的法截面截取）；
    大地线介于两者之间，近似平分两条法截弧间的夹角。

依赖安装:
  pip install numpy scipy matplotlib geographiclib

用法:
  python ellipsoid_visualizer.py                              # 默认高度夸大(f=1/3)
  python ellipsoid_visualizer.py --f 10                       # 中等夸大(f=1/10)
  python ellipsoid_visualizer.py --f 298.257                  # 真实WGS84椭球
  python ellipsoid_visualizer.py --a 6378245 --b 6356863      # 自定义短半轴
  python ellipsoid_visualizer.py --B1 45 --L1 0 --B2 -30 --L2 80  # 自定义点
  python ellipsoid_visualizer.py --sphere                     # 球面(法截弧=大地线)

几何原理:
  P1和P2处椭球面法线方向不同 → 两个法截面是不同平面 → 交线(法截弧)不同
  → 大地线介于两条法截弧之间。本脚本默认使用高度夸大扁率(f=1/3)使差异
  肉眼可见。--f 298.257 可切换为真实WGS84椭球。
"""

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.widgets import Slider, CheckButtons
import argparse
import sys
import warnings
warnings.filterwarnings('ignore')

# --- 中文字体配置 (自动检测) ---
import matplotlib.font_manager as fm

_CJK_CANDIDATES = ['Microsoft YaHei', 'SimHei', 'SimSun',
                   'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'PingFang SC']
_available = {f.name for f in fm.fontManager.ttflist}
_selected = next((f for f in _CJK_CANDIDATES if f in _available), None)
if _selected:
    plt.rcParams['font.sans-serif'] = [_selected, 'DejaVu Sans']
    print(f"[字体] 使用: {_selected}")
else:
    print("[字体] 未找到中文字体，中文可能显示为方块。"
          "请在代码中将 _CJK_CANDIDATES 改为系统已有字体名。"
          f"可用字体: {sorted(_available)[:30]}...")
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 第一部分: 椭球模型
# ============================================================

class Ellipsoid:
    """旋转椭球模型。

    支持三种参数化方式:
      - 长半轴 a + 扁率 f
      - 长半轴 a + 扁率倒数 f_inv
      - 长半轴 a + 短半轴 b

    自动计算第一偏心率平方 e2 和第二偏心率平方 ep2。
    """

    def __init__(self, a, f_inv=None, f=None, b=None):
        self.a = float(a)
        if b is not None:
            self.b = float(b)
            self.f = (self.a - self.b) / self.a
        elif f_inv is not None:
            self.f = 1.0 / float(f_inv)
            self.b = self.a * (1.0 - self.f)
        elif f is not None:
            self.f = float(f)
            self.b = self.a * (1.0 - self.f)
        else:
            raise ValueError("必须提供 b, f 或 f_inv 之一来定义椭球形状")

        self.e2 = (self.a**2 - self.b**2) / self.a**2   # 第一偏心率平方
        self.ep2 = (self.a**2 - self.b**2) / self.b**2  # 第二偏心率平方

    def geodetic_to_cartesian(self, B, L, h=0.0):
        """大地坐标 (B, L, h) -> 空间直角坐标 (X, Y, Z)。

        Args:
            B: 大地纬度 (弧度，标量或数组)
            L: 大地经度 (弧度)
            h: 大地高 (米)，默认 0 = 椭球面上
        Returns:
            shape (3,) 或 (3, N, M) 的坐标数组
        """
        sinB = np.sin(B)
        cosB = np.cos(B)
        sinL = np.sin(L)
        cosL = np.cos(L)
        N = self.a / np.sqrt(1.0 - self.e2 * sinB**2)
        X = (N + h) * cosB * cosL
        Y = (N + h) * cosB * sinL
        Z = (N * (1.0 - self.e2) + h) * sinB
        return np.array([X, Y, Z])

    def geodetic_to_parametric(self, B):
        """大地纬度 B -> 归化纬度 beta: tan(beta) = b/a * tan(B)。"""
        return np.arctan2(self.b * np.sin(B), self.a * np.cos(B))

    def parametric_to_geodetic(self, beta):
        """归化纬度 beta -> 大地纬度 B: tan(B) = a/b * tan(beta)。"""
        return np.arctan2(self.a * np.sin(beta), self.b * np.cos(beta))

    def surface_normal(self, B, L):
        """椭球面上 (B, L) 处的外法线单位向量。

        利用椭球面隐式方程 F = x²/a² + y²/a² + z²/b² - 1 = 0，
        ∇F = (2x/a², 2y/a², 2z/b²)，归一化即得法向量。
        """
        pt = self.geodetic_to_cartesian(B, L, 0.0)
        grad = np.array([pt[0] / self.a**2,
                         pt[1] / self.a**2,
                         pt[2] / self.b**2])
        nrm = np.linalg.norm(grad, axis=0)
        return grad / nrm

    def surface_point(self, B, L):
        """椭球面上 (B, L) 处的空间直角坐标 (h=0 的便捷方法)。"""
        return self.geodetic_to_cartesian(B, L, 0.0)

    def surface_mesh(self, n_lat=61, n_lon=81):
        """生成椭球面网格，用于三维绘图。

        Args:
            n_lat: 纬度方向采样数
            n_lon: 经度方向采样数
        Returns:
            X, Y, Z 形状均为 (n_lon, n_lat) 的网格数组
        """
        B_vals = np.linspace(-np.pi / 2 + 0.02, np.pi / 2 - 0.02, n_lat)
        L_vals = np.linspace(-np.pi, np.pi, n_lon)
        B_grid, L_grid = np.meshgrid(B_vals, L_vals)
        pt = self.geodetic_to_cartesian(B_grid, L_grid, 0.0)
        return pt[0], pt[1], pt[2]

    def __repr__(self):
        if self.f == 0:
            return f"Sphere(R={self.a:.3f})"
        return (f"Ellipsoid(a={self.a:.3f}, b={self.b:.3f}, "
                f"f=1/{1/self.f:.7f}, e²={self.e2:.8f})")


# ============================================================
# 第二部分: 法截面与法截弧
# ============================================================

class NormalSectionComputer:
    """法截面与法截弧计算器。

    核心算法: 射线-椭球求交法。
    对于法截面内的每条单位方向 d(θ)，求解射线 P + t·d 与椭球的交点:
       (P + t·d)ᵀ diag(1/a²,1/a²,1/b²) (P + t·d) = 1
    由于 P 已在椭球面上，二次项化简为 t²(dᵀDd) + 2t(PᵀDd) = 0，
    非零解 t = -2(PᵀDd) / (dᵀDd)。
    """

    def __init__(self, ellipsoid, B1, L1, B2, L2, use_normal_at='P1'):
        """
        Args:
            ellipsoid: Ellipsoid 实例
            B1, L1: 点 P1 的大地纬度和经度 (弧度)
            B2, L2: 点 P2 的大地纬度和经度 (弧度)
            use_normal_at: 'P1' 表示用过 P1 法线的法截面
                           'P2' 表示用过 P2 法线的法截面
        """
        self.ell = ellipsoid

        if use_normal_at == 'P1':
            self.P_ref = ellipsoid.surface_point(B1, L1)
            self.P_other = ellipsoid.surface_point(B2, L2)
            self.n_ref = ellipsoid.surface_normal(B1, L1)
        else:
            self.P_ref = ellipsoid.surface_point(B2, L2)
            self.P_other = ellipsoid.surface_point(B1, L1)
            self.n_ref = ellipsoid.surface_normal(B2, L2)

        # 法截面平面的一组正交基
        chord = self.P_other - self.P_ref
        chord_dist = np.linalg.norm(chord)

        if chord_dist < 1e-15:
            raise ValueError("两点重合，无法定义法截面")

        # 平面由 P_ref、方向 e1(指向 P_other) 和法线 n_ref 张成
        self.chord = chord
        self.chord_dist = chord_dist
        self.e1 = chord / chord_dist          # 第一基向量: 指向 P_other

        # 用 Gram-Schmidt 正交化得到第二基向量 e2
        proj = np.dot(self.n_ref, self.e1) * self.e1
        e2_raw = self.n_ref - proj
        e2_norm = np.linalg.norm(e2_raw)

        if e2_norm < 1e-15:
            # 弦方向与法线平行（极罕见），用任意正交方向替代
            arbitrary = np.array([1.0, 0.0, 0.0]) if abs(self.e1[2]) < 0.9 else np.array([0.0, 0.0, 1.0])
            e2_raw = arbitrary - np.dot(arbitrary, self.e1) * self.e1
            e2_raw /= np.linalg.norm(e2_raw)
        self.e2 = e2_raw / e2_norm

        # 法截面平面的法向量 (用于绘制平面面片)
        self.plane_normal = np.cross(self.e1, self.e2)

    def compute_full_curve(self, n_points=720):
        """计算完整的法截弧（法截面与椭球面的交线椭圆），用于调试。

        Args:
            n_points: 采样点数
        Returns:
            shape (n_points, 3) 的曲线点数组
        """
        P = self.P_ref
        a2, b2 = self.ell.a**2, self.ell.b**2

        thetas = np.linspace(0, 2 * np.pi, n_points)
        points = np.empty((n_points, 3))

        for i, theta in enumerate(thetas):
            c, s = np.cos(theta), np.sin(theta)
            d = c * self.e1 + s * self.e2

            # A = dᵀ D d,  B = Pᵀ D d   (D = 椭球二次型矩阵)
            A = (d[0]**2 + d[1]**2) / a2 + d[2]**2 / b2
            B = (P[0] * d[0] + P[1] * d[1]) / a2 + P[2] * d[2] / b2

            t = -2.0 * B / A
            points[i] = P + t * d

        return points

    def compute_segment(self, n_points=200):
        """计算从 P_ref 到 P_other 的法截弧段。

        法截弧上各点的定位逻辑:
          - θ = 0:   d = e1，交点即 P_other
          - θ = θₜ:  满足 P_refᵀDd = 0 的切线方向，交点即 P_ref 自身
        取 θₜ 到 0 的短弧即为 P_ref→P_other 的法截弧段。

        Returns:
            shape (n_points, 3) 的曲线点数组
        """
        P = self.P_ref
        a2, b2 = self.ell.a**2, self.ell.b**2

        # B(θ) = cosθ·B1 + sinθ·B2 = P_refᵀ D d(θ)
        # B(θ) = 0 时曲线穿过 P_ref (t=0)
        B1 = (P[0] * self.e1[0] + P[1] * self.e1[1]) / a2 + P[2] * self.e1[2] / b2
        B2 = (P[0] * self.e2[0] + P[1] * self.e2[1]) / a2 + P[2] * self.e2[2] / b2

        theta_ref = np.arctan2(-B1, B2)   # 曲线过 P_ref 的角度
        theta_other = 0.0                  # 曲线过 P_other 的角度 (e1 方向)

        # 取短弧，归化角度差到 (-π, π]
        dtheta = theta_other - theta_ref
        dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))

        thetas = np.linspace(theta_ref, theta_ref + dtheta, n_points)
        points = np.empty((n_points, 3))

        for i, theta in enumerate(thetas):
            c, s = np.cos(theta), np.sin(theta)
            d = c * self.e1 + s * self.e2
            A = (d[0]**2 + d[1]**2) / a2 + d[2]**2 / b2
            B = c * B1 + s * B2
            t = -2.0 * B / A
            points[i] = P + t * d

        return points

    def get_plane_patch(self, scale=1.3):
        """获取法截面可视化用的矩形面片角点。

        Returns:
            shape (4, 3) 的角点数组 (可传给 Poly3DCollection)
        """
        s = scale * self.ell.a
        corners_2d = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
        world = np.column_stack([
            corners_2d[:, 0:1] * self.e1 + corners_2d[:, 1:2] * self.e2
        ]) + self.P_ref
        return world


# ============================================================
# 第三部分: 大地线计算
# ============================================================

class GeodesicComputer:
    """大地线计算器。

    优先使用 geographiclib (Karney 算法，亚毫米精度)；
    若未安装则回退到 Clairaut 方程数值积分 + 打靶法。
    """

    def __init__(self, ellipsoid, B1, L1, B2, L2):
        self.ell = ellipsoid
        self.B1, self.L1 = B1, L1
        self.B2, self.L2 = B2, L2
        try:
            from geographiclib.geodesic import Geodesic
            self._geod = Geodesic(ellipsoid.a, ellipsoid.f)
            self._use_lib = True
        except ImportError:
            self._use_lib = False
            print("提示: 未安装 geographiclib，使用数值积分法计算大地线。")
            print("      推荐执行: pip install geographiclib 以获得更高精度。")

    def compute(self, n_points=200):
        """计算大地线路径。

        Returns:
            shape (n_points+1, 3) 的点数组
        """
        if self._use_lib:
            return self._compute_via_geographiclib(n_points)
        else:
            return self._compute_via_clairaut(n_points)

    def _compute_via_geographiclib(self, n_points):
        """通过 geographiclib 的 InverseLine 精确计算。"""
        from geographiclib.geodesic import Geodesic
        geod = Geodesic(self.ell.a, self.ell.f)

        B1d = np.rad2deg(self.B1)
        L1d = np.rad2deg(self.L1)
        B2d = np.rad2deg(self.B2)
        L2d = np.rad2deg(self.L2)

        line = geod.InverseLine(B1d, L1d, B2d, L2d)
        self.distance = line.s13
        self.azimuth_fwd = line.azi1
        self.azimuth_rev = line.Position(line.s13)['azi2']

        points = np.empty((n_points + 1, 3))
        for i in range(n_points + 1):
            g = line.Position(i / n_points * line.s13)
            points[i] = self.ell.geodetic_to_cartesian(
                np.deg2rad(g['lat2']), np.deg2rad(g['lon2']), 0.0)
        return points

    def _compute_via_clairaut(self, n_points):
        """Clairaut 方程数值积分的打靶法。

        大地测量学原理:
          旋转面上的大地线满足 Clairaut 定理:
            r · sin(α) = 常数 = C
          其中 r = a·cos(β) 为点到旋转轴的距离, α 为大地线方位角, β 为归化纬度。

          以归化纬度 β 为自变量的大地线微分方程:
            dλ/dβ = C · √(1 - e²cos²β) / (cos²β · √(a²cos²β - C²))

          打靶法: 搜索使 λ(β₂) = λ₂ 的 Clairaut 常数 C。
        """
        a, e2 = self.ell.a, self.ell.e2

        beta1 = self.ell.geodetic_to_parametric(self.B1)
        beta2 = self.ell.geodetic_to_parametric(self.B2)

        # 经度差，归化到 (-π, π]
        dL = self.L2 - self.L1
        dL = np.arctan2(np.sin(dL), np.cos(dL))

        if abs(dL) < 1e-15 and abs(beta2 - beta1) < 1e-15:
            pt = self.ell.surface_point(self.B1, self.L1)
            return np.tile(pt, (n_points + 1, 1))

        # 打靶函数: 给定 C，积分并返回 λ 误差
        def lambda_error(C_abs):
            C = C_abs  # C 取正 (通过经度差符号处理方向)

            def ode(beta, lam):
                cosb = np.cos(beta)
                cosb2 = cosb * cosb
                denom = a * a * cosb2 - C * C
                if denom <= 1e-30:
                    # 到达顶点 (vertex)，dλ/dβ → ∞
                    return [1e10]
                dlam = C * np.sqrt(max(1 - e2 * cosb2, 0)) / (cosb2 * np.sqrt(denom))
                return [dlam]

            # β1 → β2
            beta_span = [beta1, beta2]
            sol = solve_ivp(ode, beta_span, [0.0],
                            method='RK45', rtol=1e-10, atol=1e-12,
                            max_step=abs(beta2 - beta1) / 50)

            if not sol.success or len(sol.y[0]) < 2:
                return 1e8

            lam_end = sol.y[0, -1]
            return lam_end - abs(dL)

        # C 的上界: a·cos(β) 的最大可能值
        C_max = a * np.cos(min(abs(beta1), abs(beta2))) * 0.9999
        C_min = 0.0

        try:
            # 先用扫描找根区间
            n_scan = 20
            C_vals = np.linspace(C_min, C_max, n_scan)
            errs = [lambda_error(c) for c in C_vals]

            # 找符号变化
            C_sol = None
            for i in range(len(C_vals) - 1):
                if errs[i] * errs[i + 1] <= 0:
                    try:
                        C_sol = brentq(lambda_error, C_vals[i], C_vals[i + 1], xtol=1e-12)
                    except ValueError:
                        continue
                    break

            if C_sol is None:
                raise RuntimeError("打靶法未收敛")
        except Exception:
            print("警告: 大地线打靶法失败，使用直线插值近似。")
            return self._fallback_chord(n_points)

        # 用找到的 C 积分得到完整路径
        return self._integrate_geodesic_path(C_sol * np.sign(dL) if dL != 0 else C_sol,
                                             beta1, beta2, n_points)

    def _integrate_geodesic_path(self, C, beta1, beta2, n_points):
        """用给定的 Clairaut 常数积分大地线。"""
        a, e2 = self.ell.a, self.ell.e2
        dL = self.L2 - self.L1
        dL = np.arctan2(np.sin(dL), np.cos(dL))

        beta_grid = np.linspace(beta1, beta2, n_points + 1)

        def ode(beta, lam):
            cosb = np.cos(beta)
            cosb2 = cosb * cosb
            denom = a * a * cosb2 - C * C
            if denom <= 1e-30:
                return [np.sign(C) * 1e10 if C != 0 else 0]
            dlam = C * np.sqrt(max(1 - e2 * cosb2, 0)) / (cosb2 * np.sqrt(denom))
            return [dlam]

        sol = solve_ivp(ode, [beta1, beta2], [0.0],
                        t_eval=beta_grid,
                        method='RK45', rtol=1e-10, atol=1e-12,
                        max_step=abs(beta2 - beta1) / 100)

        lam_offsets = sol.y[0]
        lams = self.L1 + lam_offsets

        points = np.empty((n_points + 1, 3))
        for i in range(n_points + 1):
            B = self.ell.parametric_to_geodetic(beta_grid[i])
            points[i] = self.ell.surface_point(B, min(i, len(lams) - 1))  # fallback

        # Recompute with correct lon for all points
        for i in range(n_points + 1):
            B = self.ell.parametric_to_geodetic(beta_grid[i])
            L = lams[i] if i < len(lams) else lams[-1]
            points[i] = self.ell.surface_point(B, L)

        self.distance = None
        self.azimuth_fwd = None
        self.azimuth_rev = None
        return points

    def _fallback_chord(self, n_points):
        """回退方案: 弦长线性插值再投影到椭球面。"""
        P1 = self.ell.surface_point(self.B1, self.L1)
        P2 = self.ell.surface_point(self.B2, self.L2)
        points = np.empty((n_points + 1, 3))
        for i in range(n_points + 1):
            t = i / n_points
            pt_3d = P1 + t * (P2 - P1)
            # 投影到椭球面: 缩放使 x²/a² + y²/a² + z²/b² = 1
            r2 = pt_3d[0]**2 + pt_3d[1]**2
            z = pt_3d[2]
            # 求解缩放因子 k 使 (k*r)²/a² + (k*z)²/b² = 1
            # k² * (r²/a² + z²/b²) = 1
            # k = 1 / sqrt(r²/a² + z²/b²)
            k = 1.0 / np.sqrt(r2 / self.ell.a**2 + z**2 / self.ell.b**2 + 1e-30)
            points[i] = k * pt_3d
        return points


# ============================================================
# 第四部分: 三维可视化
# ============================================================

class EllipsoidVisualizer:
    """椭球面法截弧与大地线的三维可视化器。

    在一张图上同时显示:
      - 旋转椭球面 (半透明网格)
      - P1, P2 两点 (标记点)
      - 过 P1 法线的法截弧 (红色)
      - 过 P2 法线的法截弧 (绿色)
      - P1-P2 间的大地线 (蓝色粗线)
      - 法截面平面 (半透明面片)
      - 两点处的法线向量 (箭头)
    """

    def __init__(self, ellipsoid, figsize=(14, 10)):
        self.ell = ellipsoid
        self.fig = plt.figure(figsize=figsize, facecolor='white')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('white')

        # 存储绘图元素的引用，用于更新
        self._ellipsoid_plot = None
        self._artists = {}

    def plot_ellipsoid(self, n_lat=51, n_lon=71, alpha=0.15, color='#4A90D9'):
        """绘制椭球面半透明网格。"""
        X, Y, Z = self.ell.surface_mesh(n_lat, n_lon)
        self._ellipsoid_plot = self.ax.plot_wireframe(
            X, Y, Z, color=color, alpha=alpha, linewidth=0.3, rstride=2, cstride=2)
        return self._ellipsoid_plot

    def plot_point(self, B, L, color='red', size=80, label=None, edgecolor='black'):
        """绘制椭球面上一点。"""
        pt = self.ell.surface_point(B, L)
        self.ax.scatter(*pt, c=color, s=size, edgecolors=edgecolor,
                        linewidths=1.5, zorder=10, label=label)
        return pt

    def plot_normal_vector(self, B, L, color='black', length=None, linewidth=2,
                           style='-'):
        """绘制椭球面法线向量。"""
        if length is None:
            length = self.ell.a * 0.25
        pt = self.ell.surface_point(B, L)
        n = self.ell.surface_normal(B, L)
        end = pt + length * n
        self.ax.plot([pt[0], end[0]], [pt[1], end[1]], [pt[2], end[2]],
                     color=color, linewidth=linewidth, linestyle=style, zorder=8)

    def plot_curve(self, points, color, linewidth=2.5, label=None, alpha=1.0):
        """绘制空间曲线。"""
        self.ax.plot(points[:, 0], points[:, 1], points[:, 2],
                     color=color, linewidth=linewidth, label=label,
                     alpha=alpha, zorder=5)

    def plot_plane_patch(self, corners, color, alpha=0.10):
        """绘制半透明平面面片。"""
        verts = [corners]
        patch = Poly3DCollection(verts, alpha=alpha, facecolor=color,
                                  edgecolor=color, linewidths=0.5)
        self.ax.add_collection3d(patch)

    def setup_axes(self):
        """配置坐标轴。"""
        a = self.ell.a
        self.ax.set_xlim(-a, a)
        self.ax.set_ylim(-a, a)
        self.ax.set_zlim(-a * 0.75, a * 0.75)
        self.ax.set_xlabel('X (m)', fontsize=10)
        self.ax.set_ylabel('Y (m)', fontsize=10)
        self.ax.set_zlabel('Z (m)', fontsize=10)
        self.ax.set_title(str(self.ell), fontsize=12, pad=20)

        # 设置等比例缩放
        self.ax.set_box_aspect([1, 1, self.ell.b / self.ell.a])

    def render_scene(self, B1, L1, B2, L2,
                     show_normal_sections=True,
                     show_geodesic=True,
                     show_planes=True,
                     show_normals=True,
                     ellipsoid_alpha=0.25):
        """渲染完整场景。

        Args:
            B1, L1: P1 的大地纬度和经度 (弧度)
            B2, L2: P2 的大地纬度和经度 (弧度)
            ellipsoid_alpha: 椭球面不透明度 (0~1)
        """
        # ---- 保存当前视图状态 (用于缩放后重绘时恢复) ----
        restore_view = hasattr(self, '_saved_elev')
        if restore_view:
            saved_elev = self.ax.elev
            saved_azim = self.ax.azim
            saved_xlim = self.ax.get_xlim3d() if hasattr(self.ax, 'get_xlim3d') else self.ax.get_xlim()
            saved_ylim = self.ax.get_ylim3d() if hasattr(self.ax, 'get_ylim3d') else self.ax.get_ylim()
            saved_zlim = self.ax.get_zlim3d() if hasattr(self.ax, 'get_zlim3d') else self.ax.get_zlim()

        self.ax.clear()
        self.setup_axes()

        # 1) 椭球面
        self.plot_ellipsoid(alpha=ellipsoid_alpha)

        # 2) P1, P2 两点
        P1_pt = self.plot_point(B1, L1, color='#E74C3C', size=100, label='P1')
        P2_pt = self.plot_point(B2, L2, color='#27AE60', size=100, label='P2')

        # 3) 法线向量 & 径向线 (解释为何两条法截弧不同)
        if show_normals:
            # 法线 (实线, 较长)
            self.plot_normal_vector(B1, L1, color='#E74C3C', length=self.ell.a * 0.35,
                                    linewidth=2.5, style='-')
            self.plot_normal_vector(B2, L2, color='#27AE60', length=self.ell.a * 0.35,
                                    linewidth=2.5, style='-')
            # 径向线 (虚线, 从椭球中心到表面点; 球面上径向=法线, 椭球上则不同)
            origin = np.zeros(3)
            for pt, c in [(P1_pt, '#E74C3C'), (P2_pt, '#27AE60')]:
                self.ax.plot([0, pt[0]], [0, pt[1]], [0, pt[2]],
                             color=c, linewidth=1.0, linestyle='dotted',
                             alpha=0.5, zorder=6)
                self.ax.scatter(*origin, c='gray', s=30, zorder=6)

        # 3.5) 几何原理解释
        explain = ("法线≠径向:  椭球面上法线不指向椭球中心\n"
                   "→ P1法线与P2法线方向不同\n"
                   "→ 两个法截面是不同平面\n"
                   "→ 两条法截弧不重合\n"
                   "→ 大地线介于两者之间")
        self.ax.text2D(0.02, 0.88, explain, transform=self.ax.transAxes,
                       fontsize=8.5, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightyellow',
                                 edgecolor='gray', alpha=0.92))

        # 4) 法截面 & 法截弧
        if show_normal_sections:
            try:
                # 过 P1 法线的法截面
                ns1 = NormalSectionComputer(self.ell, B1, L1, B2, L2, use_normal_at='P1')
                # 完整法截弧椭圆 (细线，展示法截面平面)
                full1 = ns1.compute_full_curve(360)
                self.plot_curve(full1, color='#E74C3C', linewidth=0.8, alpha=0.4,
                                label='正法截弧 (过P1法线)')
                # P1→P2 弧段 (粗线)
                seg1 = ns1.compute_segment(200)
                self.plot_curve(seg1, color='#E74C3C', linewidth=3.0,
                                label='正法截弧 P1→P2段')
                if show_planes:
                    self.plot_plane_patch(ns1.get_plane_patch(1.3),
                                          color='#E74C3C', alpha=0.06)

                # 过 P2 法线的法截面
                ns2 = NormalSectionComputer(self.ell, B1, L1, B2, L2, use_normal_at='P2')
                full2 = ns2.compute_full_curve(360)
                self.plot_curve(full2, color='#27AE60', linewidth=0.8, alpha=0.4,
                                label='反法截弧 (过P2法线)')
                seg2 = ns2.compute_segment(200)
                self.plot_curve(seg2, color='#27AE60', linewidth=3.0,
                                label='反法截弧 P2→P1段')
                if show_planes:
                    self.plot_plane_patch(ns2.get_plane_patch(1.3),
                                          color='#27AE60', alpha=0.06)
            except ValueError as e:
                print(f"法截面计算异常: {e}")

        # 5) 大地线
        if show_geodesic:
            geo = GeodesicComputer(self.ell, B1, L1, B2, L2)
            geo_points = geo.compute(200)
            self.plot_curve(geo_points, color='#F39C12', linewidth=4.0,
                            label='大地线 (最短路径)')

            # 显示距离信息
            if geo._use_lib and geo.distance is not None:
                B1d, B2d = np.rad2deg(B1), np.rad2deg(B2)
                L1d, L2d = np.rad2deg(L1), np.rad2deg(L2)
                info = (f"P1({B1d:.2f}°, {L1d:.2f}°) → P2({B2d:.2f}°, {L2d:.2f}°)\n"
                        f"大地线长: {geo.distance/1000:.3f} km")
                self.ax.text2D(0.02, 0.98, info, transform=self.ax.transAxes,
                               fontsize=9, verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 图例
        self.ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

        # ---- 恢复视图 ----
        if restore_view:
            self.ax.view_init(elev=saved_elev, azim=saved_azim)
            self.ax.set_xlim(saved_xlim)
            self.ax.set_ylim(saved_ylim)
            self.ax.set_zlim(saved_zlim)
        else:
            self.ax.view_init(elev=25, azim=-60)

        # 保存当前视图供下次恢复
        self._saved_elev = self.ax.elev
        self._saved_azim = self.ax.azim

        self.fig.canvas.draw_idle()


# ============================================================
# 第五部分: 交互式界面
# ============================================================

def interactive_visualizer(ellipsoid, B1_init=60, L1_init=0,
                           B2_init=0, L2_init=50):
    """启动带滑块的交互式可视化。

    控件:
      - B1, L1, B2, L2 滑块: 两点经纬度
      - 透明度滑块: 椭球面不透明度
      - 复选框: 法截弧 / 大地线 / 法截面 / 法线
    """
    B1_r = np.deg2rad(B1_init)
    L1_r = np.deg2rad(L1_init)
    B2_r = np.deg2rad(B2_init)
    L2_r = np.deg2rad(L2_init)

    viz = EllipsoidVisualizer(ellipsoid, figsize=(14, 10))
    plt.subplots_adjust(bottom=0.36)

    # --- 坐标滑块 ---
    slider_config = [
        ('B1 (°)', -90, 90, B1_init, [0.12, 0.24, 0.35, 0.022]),
        ('L1 (°)', -180, 180, L1_init, [0.55, 0.24, 0.35, 0.022]),
        ('B2 (°)', -90, 90, B2_init, [0.12, 0.18, 0.35, 0.022]),
        ('L2 (°)', -180, 180, L2_init, [0.55, 0.18, 0.35, 0.022]),
    ]

    sliders = {}
    for label, vmin, vmax, vinit, pos in slider_config:
        ax_slider = plt.axes(pos, facecolor='lightgoldenrodyellow')
        sl = Slider(ax_slider, label, vmin, vmax, valinit=vinit, valstep=0.5)
        sliders[label] = sl

    # --- 透明度滑块 ---
    alpha_ax = plt.axes([0.12, 0.12, 0.35, 0.022], facecolor='lightgoldenrodyellow')
    alpha_slider = Slider(alpha_ax, '椭球透明度', 0.02, 0.80, valinit=0.25, valstep=0.01)

    # --- 复选框 ---
    check_ax = plt.axes([0.12, 0.05, 0.30, 0.05], facecolor='lightgoldenrodyellow')
    check = CheckButtons(check_ax,
                         ['法截弧', '大地线', '法截面', '法线'],
                         [True, True, True, True])

    # 状态
    state = {'ns': True, 'geo': True, 'plane': True, 'normals': True,
             'alpha': 0.25}

    def on_check(label):
        if label == '法截弧':
            state['ns'] = not state['ns']
        elif label == '大地线':
            state['geo'] = not state['geo']
        elif label == '法截面':
            state['plane'] = not state['plane']
        elif label == '法线':
            state['normals'] = not state['normals']
        full_update(None)

    check.on_clicked(on_check)

    def on_alpha(val):
        """仅更新椭球透明度，不重绘全部内容（性能优化）。"""
        state['alpha'] = val
        if viz._ellipsoid_plot is not None:
            viz._ellipsoid_plot.set_alpha(val)
            viz.fig.canvas.draw_idle()

    alpha_slider.on_changed(on_alpha)

    def full_update(val):
        B1 = np.deg2rad(sliders['B1 (°)'].val)
        L1 = np.deg2rad(sliders['L1 (°)'].val)
        B2 = np.deg2rad(sliders['B2 (°)'].val)
        L2 = np.deg2rad(sliders['L2 (°)'].val)

        viz.render_scene(B1, L1, B2, L2,
                         show_normal_sections=state['ns'],
                         show_geodesic=state['geo'],
                         show_planes=state['plane'],
                         show_normals=state['normals'],
                         ellipsoid_alpha=state['alpha'])

    for sl in sliders.values():
        sl.on_changed(full_update)

    # 初始渲染
    viz.render_scene(B1_r, L1_r, B2_r, L2_r, ellipsoid_alpha=state['alpha'])

    plt.suptitle('旋转椭球面 法截面·法截弧·大地线 — 交互式三维可视化',
                 fontsize=14, fontweight='bold', y=0.99)
    plt.show()


# ============================================================
# 第六部分: 静态渲染 (命令行输出图片)
# ============================================================

def static_render(ellipsoid, B1, L1, B2, L2, output=None):
    """静态渲染并保存为图片文件。"""
    B1r, L1r = np.deg2rad(B1), np.deg2rad(L1)
    B2r, L2r = np.deg2rad(B2), np.deg2rad(L2)

    viz = EllipsoidVisualizer(ellipsoid, figsize=(14, 10))
    viz.render_scene(B1r, L1r, B2r, L2r)

    plt.suptitle('旋转椭球面法截面·法截弧·大地线',
                 fontsize=14, fontweight='bold', y=0.98)

    if output:
        plt.savefig(output, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"图片已保存: {output}")
    else:
        plt.show()


# ============================================================
# 第七部分: 命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='旋转椭球面上法截面、法截弧与大地线的三维可视化',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python ellipsoid_visualizer.py                       # 高度夸大扁率(f=1/3)
  python ellipsoid_visualizer.py --f 10                # 中等夸大(f=1/10)
  python ellipsoid_visualizer.py --f 298.257           # 真实WGS84椭球
  python ellipsoid_visualizer.py --B1 45 --L1 0 --B2 -30 --L2 80
  python ellipsoid_visualizer.py --sphere              # 球面(法截弧=大地线)
  python ellipsoid_visualizer.py --output figure.png  # 保存图片
        """)

    # 椭球参数
    parser.add_argument('--a', type=float, default=6378137.0,
                        help='长半轴 (米), 默认 6378137')
    parser.add_argument('--f', type=float, default=3.0,
                        help='扁率倒数, 默认 3 (高度夸大, 看清法截弧分叉); '
                             '--f 10 中等, --f 298.257 真实WGS84')
    parser.add_argument('--b', type=float, default=None,
                        help='短半轴 (米), 与 --f 二选一')
    parser.add_argument('--sphere', action='store_true',
                        help='使用球面模型 (R=6371 km)')

    # 点坐标 (度)
    parser.add_argument('--B1', type=float, default=60.0,
                        help='P1 大地纬度 (度), 默认 60')
    parser.add_argument('--L1', type=float, default=0.0,
                        help='P1 大地经度 (度), 默认 0')
    parser.add_argument('--B2', type=float, default=0.0,
                        help='P2 大地纬度 (度), 默认 0')
    parser.add_argument('--L2', type=float, default=50.0,
                        help='P2 大地经度 (度), 默认 50')

    # 输出
    parser.add_argument('--output', type=str, default=None,
                        help='输出图片路径 (指定后为非交互模式)')
    parser.add_argument('--no-interactive', action='store_true',
                        help='非交互模式 (直接显示)')

    args = parser.parse_args()

    # 构建椭球
    if args.sphere:
        ell = Ellipsoid(a=6371000.0, f=0.0)
    elif args.b is not None:
        ell = Ellipsoid(a=args.a, b=args.b)
    elif args.f is not None:
        ell = Ellipsoid(a=args.a, f_inv=args.f)
    else:
        ell = Ellipsoid(a=args.a, f_inv=298.257222101)  # WGS84

    print(ell)

    if args.output:
        static_render(ell, args.B1, args.L1, args.B2, args.L2, output=args.output)
    elif args.no_interactive:
        static_render(ell, args.B1, args.L1, args.B2, args.L2)
    else:
        interactive_visualizer(ell, args.B1, args.L1, args.B2, args.L2)


if __name__ == '__main__':
    main()
