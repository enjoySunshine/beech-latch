#!/usr/bin/env python3
"""平织与斜织两本账：二点 Haar 折叠，与折叠空间里的 15 度循环斜织。

设一维纱线 x = (x_0, x_1, ..., x_{2m-1})，按相邻两格配成 m 对：
    u_k = x_{2k},  v_k = x_{2k+1}

平织账 pair_fold —— 正交的二点 Haar 变换，输出布局为 concat(s, d)，长度不变：
    s_k = (u_k + v_k) / sqrt(2)   （和线）
    d_k = (u_k - v_k) / sqrt(2)   （差线）
若把 sqrt(2) 错换成 2（相邻两格直接除以二），四段纱会得到
0.5、0.5、0.5、-1.5，与题面的 0.7071068、0.7071068、0.7071068、-2.1213202 不符，
是必须挡下的错路。

斜织账 nn.TwillFold —— 先做平织得到 (s_k, d_k)，再令 s_n、d_n 为循环左移一位
（末格绕回首格；m=1 时移位退化为自身），以 15 度正交帧
    E = cos^2(15°) = (2 + sqrt(3))/4,  K = sin^2(15°) = (2 - sqrt(3))/4,  E + K = 1
做块循环的正交投影：
    outS_k = E*s_k + K*s_nk - d_k/4 + d_nk/4
    outD_k = -s_k/4 + s_nk/4 + K*d_k + E*d_nk
输出同样按 concat(outS, outD) 排布，整体仍是正交矩阵，平方和与长度都保持。
循环移位按各长度自己的 m 计算，所以两段、四段、六段各算各的，不能拿两段收场。

加权方向倒过来（反向斜织）时 outS 不变，outD 的 15 度帧反向投影为
    outD_k = s_k/4 - s_nk/4 - E*d_k - K*d_nk，
四段纱的后两格符号与先后都会对调。

“记号”是账上某一格（或整账加总）这个标量对原始纱线 x 的 autograd 梯度：
y[-1].backward() 与 y.sum().backward() 后读 x.grad，不手写导数表。

直接运行 `python3 hemp_ledger.py` 会逐项打印 PASS/FAIL，并按题面 7 位小数、
容差 5e-6 校验全部数字与硬性约束；全部通过时打印 `all checks passed` 并以
退出码 0 收场。
"""
from __future__ import annotations

import math
import os

# 本机 METAL 后端会挂死；在导入 tinygrad 之前锁定 CPU。
os.environ.setdefault("DEV", "CPU")

from tinygrad import Tensor, dtypes, nn  # noqa: E402

# 题面数字均为 7 位小数规格值，float32 前向与反向传播带末位噪声，容差适度放宽。
SPEC_TOL = 5e-6
NEAR_ZERO = 1e-5

FOUR = [1.0, 0.0, -1.0, 2.0]
TWO = [1.0, -1.0]
SIX = [2.0, -1.0, 0.5, 1.5, 0.0, -2.0]


def _tensor(x) -> Tensor:
    if isinstance(x, Tensor):
        return x.cast(dtypes.float)
    return Tensor(x, dtype=dtypes.float)


def pair_fold(x) -> Tensor:
    """平织账：Tensor.pair_fold 的函数式入口。"""
    return _tensor(x).pair_fold()


def twill_fold(x) -> Tensor:
    """斜织账：nn.TwillFold 的函数式入口。"""
    return nn.TwillFold()(_tensor(x))


def naive_half(x) -> Tensor:
    """错路：相邻两格直接除以二（sqrt(2) 被错换成 2），仅用于对照，不交付。"""
    t = _tensor(x)
    u, v = t[0::2], t[1::2]
    return ((u + v) * 0.5).cat((u - v) * 0.5)


def twill_fold_reverse(x) -> Tensor:
    """加权方向倒过来：outS 不变，outD 的 15 度帧反向投影（E/K 交换且整体反号）。"""
    t = _tensor(x)
    u, v = t[0::2], t[1::2]
    scale = 1.0 / math.sqrt(2.0)
    s, d = (u + v) * scale, (u - v) * scale
    sn = s[1:].cat(s[:1]) if s.shape[0] > 1 else s
    dn = d[1:].cat(d[:1]) if d.shape[0] > 1 else d
    e = (2.0 + math.sqrt(3.0)) / 4.0
    k = (2.0 - math.sqrt(3.0)) / 4.0
    out_s = e * s + k * sn - 0.25 * d + 0.25 * dn
    out_d = 0.25 * s - 0.25 * sn - e * d - k * dn
    return out_s.cat(out_d)


def _flat(t: Tensor) -> list[float]:
    return [float(v) for v in t.numpy().reshape(-1)]


def _close(got: list[float], want: list[float], tol: float = SPEC_TOL) -> bool:
    return len(got) == len(want) and all(
        math.isclose(g, w, rel_tol=0.0, abs_tol=tol) for g, w in zip(got, want))


def _last_mark(fold, x) -> list[float]:
    """账上最后一格这个标量，对原始纱线的 autograd 记号。"""
    t = _tensor(x)
    fold(t)[-1].backward()
    return _flat(t.grad)


def _sum_mark(fold, x) -> list[float]:
    """整账加总这个标量，对原始纱线的 autograd 记号。"""
    t = _tensor(x)
    fold(t).sum().backward()
    return _flat(t.grad)


def _matrix(fn, n: int) -> list[list[float]]:
    """用单位基底逐列探测线性算子的矩阵（纯 Python 表，避免引入额外依赖）。"""
    rows = [[0.0] * n for _ in range(n)]
    for j in range(n):
        basis = [0.0] * n
        basis[j] = 1.0
        col = fn(_tensor(basis)).numpy().reshape(-1)
        for i in range(n):
            rows[i][j] = float(col[i])
    return rows


def _orthogonality_error(mat: list[list[float]]) -> float:
    n = len(mat)
    err = 0.0
    for i in range(n):
        for j in range(n):
            dot = sum(mat[i][k] * mat[j][k] for k in range(n))
            err = max(err, abs(dot - (1.0 if i == j else 0.0)))
    return err


def run_checks() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    def add(name: str, got: list[float], want: list[float]) -> None:
        ok = _close(got, want)
        shown = "[" + ", ".join(f"{g:.7f}" for g in got) + "]"
        results.append((name, ok, f"got {shown}  want {want}"))

    # ---- 四、二、六段的两本账 ----
    add("四段·平织账", _flat(pair_fold(FOUR)),
        [0.7071068, 0.7071068, 0.7071068, -2.1213202])
    add("四段·斜织账", _flat(twill_fold(FOUR)),
        [0.0, 1.4142135, -1.9318516, 0.5176381])
    add("四段·反向斜织（加权方向倒过来）", _flat(twill_fold_reverse(FOUR)),
        [0.0, 1.4142137, -0.5176381, 1.9318517])
    add("两段·平织账", _flat(pair_fold(TWO)), [0.0, 1.4142135])
    add("两段·斜织账", _flat(twill_fold(TWO)), [0.0, 1.4142137])
    add("六段·平织账", _flat(pair_fold(SIX)),
        [0.7071068, 1.4142135, -1.4142135, 2.1213202, -0.7071068, 1.4142135])
    add("六段·斜织账", _flat(twill_fold(SIX)),
        [0.0473671, 1.7550750, -1.0953354, -0.3408614, 0.5650052, 2.6042831])

    # ---- 错路对照：相邻两格直接除以二 ----
    naive = _flat(naive_half(FOUR))
    ok = _close(naive, [0.5, 0.5, 0.5, -1.5]) and not _close(naive, _flat(pair_fold(FOUR)))
    results.append(("四段·错路（直接除以二）必须与平织不同", ok,
                    f"naive={naive}  pair_fold={_flat(pair_fold(FOUR))}"))

    # ---- 记号：末格与整账加总 ----
    add("四段·平织末格记号", _last_mark(pair_fold, FOUR),
        [0.0, 0.0, 0.7071068, -0.7071068])
    twill_last = _last_mark(twill_fold, FOUR)
    ok = _close(twill_last[:2], [0.8365163, -0.4829629]) and _close(
        twill_last, [0.8365163, -0.4829629, -0.1294095, -0.2241439])
    results.append(("四段·斜织末格记号（前两格题面，全四格解析）", ok,
                    "[" + ", ".join(f"{g:.7f}" for g in twill_last) + "]"))
    add("四段·平织加总记号", _sum_mark(pair_fold, FOUR),
        [1.4142135, 0.0, 1.4142135, 0.0])
    add("四段·斜织加总记号", _sum_mark(twill_fold, FOUR),
        [1.4142135, 0.0000001, 1.4142135, 0.0000001])

    # ---- 硬性约束 ----
    anchor_ok = abs(_flat(twill_fold(FOUR))[0]) < NEAR_ZERO and math.isclose(
        _flat(pair_fold(FOUR))[0], 0.7071068, abs_tol=SPEC_TOL)
    results.append(("首格锚点：斜织停在 0、平织停在 0.7071068", anchor_ok,
                    f"twill[0]={_flat(twill_fold(FOUR))[0]:.7f}  "
                    f"pair[0]={_flat(pair_fold(FOUR))[0]:.7f}"))

    sum_ok = math.isclose(float(_tensor(FOUR).sum().numpy().reshape(-1)[0]), 2.0,
                          rel_tol=0.0, abs_tol=SPEC_TOL)
    results.append(("四段纱相加保持 2", sum_ok, f"sum={float(Tensor(FOUR).sum().item()):.7f}"))

    length_fails = []
    for n, x in ((2, TWO), (4, FOUR), (6, SIX)):
        for name, fn in (("平织", pair_fold), ("斜织", twill_fold)):
            if len(_flat(fn(x))) != n:
                length_fails.append(f"{name} n={n} 得 {len(_flat(fn(x)))} 格")
    results.append(("两本账长度都保持（两段/四段/六段）", not length_fails,
                    "; ".join(length_fails) or "长度逐格一致"))

    energy_fails = []
    for n, x in ((2, TWO), (4, FOUR), (6, SIX)):
        x_energy = float((_tensor(x) * _tensor(x)).sum().item())
        for name, fn in (("平织", pair_fold), ("斜织", twill_fold)):
            y = fn(x)
            y_energy = float((y * y).sum().item())
            if not math.isclose(x_energy, y_energy, rel_tol=1e-5, abs_tol=1e-5):
                energy_fails.append(f"{name} n={n}: {x_energy:.7f} -> {y_energy:.7f}")
    results.append(("平方和（能量）保持：正交变换不增减账面", not energy_fails,
                    "; ".join(energy_fails) or "三种长度两本账能量均守恒"))

    orth_fails = []
    for n in (2, 4, 6):
        for name, fn in (("平织", pair_fold), ("斜织", twill_fold)):
            err = _orthogonality_error(_matrix(fn, n))
            if err > 1e-5:
                orth_fails.append(f"{name} n={n} 正交误差 {err:.2e}")
    results.append(("矩阵正交：M·Mᵀ = I（两段/四段/六段）", not orth_fails,
                    "; ".join(orth_fails) or "六个矩阵全部正交"))

    return results


def verify() -> None:
    """断言式入口：任何一项不通过即抛 AssertionError，全过打印 all checks passed。"""
    results = run_checks()
    failed = [f"{name}: {detail}" for name, ok, detail in results if not ok]
    assert not failed, "规格未通过：\n" + "\n".join(failed)
    print("all checks passed")


def main() -> int:
    print("=" * 84)
    print("平织（二点 Haar 折叠）与斜织（15 度帧循环斜织）逐格自校验")
    print("=" * 84)
    for label, x in (("四段", FOUR), ("两段", TWO), ("六段", SIX)):
        print(f"{label} 纱线 {x}")
        print(f"  平织 {_flat(pair_fold(x))}")
        print(f"  斜织 {_flat(twill_fold(x))}")
    print(f"  反向斜织（四段）{_flat(twill_fold_reverse(FOUR))}")
    print(f"  错路除以二（四段）{_flat(naive_half(FOUR))}")
    print("-" * 84)

    failed = 0
    for name, ok, detail in run_checks():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
            print(f"       {detail}")

    print("-" * 84)
    if failed:
        print(f"{failed} 项规格未通过。")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
