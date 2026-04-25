import math
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PARAMETERS
# ============================================================
S0 = 100
l = 0.98
u = 1.10
r = 0.05
R = 1 + r
T = 3

# risk-neutral probability
q = (R - l) / (u - l)

if not (0 < q < 1):
    raise ValueError("No-arbitrage violated: the risk-neutral probability is not in (0,1).")

print("Parameters:")
print(f"S0 = {S0}, l = {l}, u = {u}, r = {r}, T = {T}")
print(f"Risk-neutral probability q = {q:.6f}")
print()


# ============================================================
# PAYOFFS
# ============================================================
def payoff_h1(S):
    return max(100 - S, 0)

def payoff_h2(S):
    return math.sqrt(S) + 5


# ============================================================
# STOCK TREE
# ============================================================
def build_stock_tree(S0, u, l, T):
    tree = []
    for n in range(T + 1):
        level = []
        for k in range(n + 1):
            S = S0 * (u ** k) * (l ** (n - k))
            level.append(S)
        tree.append(level)
    return tree


stock_tree = build_stock_tree(S0, u, l, T)


# ============================================================
# METHOD 1: BINOMIAL DENSITY / RISK-NEUTRAL EXPECTATION
# ============================================================
def binom_coeff(n, k):
    return math.comb(n, k)

def price_by_binomial_density(S0, u, l, R, q, T, payoff):
    price = 0.0
    terminal_values = []
    for k in range(T + 1):
        ST = S0 * (u ** k) * (l ** (T - k))
        prob = binom_coeff(T, k) * (q ** k) * ((1 - q) ** (T - k))
        pay = payoff(ST)
        terminal_values.append((k, ST, prob, pay))
        price += prob * pay

    price /= (R ** T)
    return price, terminal_values


# ============================================================
# METHOD 2: BACKWARD INDUCTION
# Also compute hedging strategy:
# Delta_n,k = (V_up - V_down) / (S_up - S_down)
#
# B_n,k is the amount of money invested in the bank account at time n:
# B_n,k = (u * V_down - l * V_up) / ((u - l) * R)
#
# beta_n,k is the number of units of the bank account:
# beta_n,k = B_n,k / R^n
#
# Portfolio value:
# V_n = Delta_n * S_n + beta_n * R^n
# ============================================================
def backward_induction(stock_tree, R, q, payoff):
    T = len(stock_tree) - 1

    value_tree = [None] * (T + 1)
    value_tree[T] = [payoff(S) for S in stock_tree[T]]

    delta_tree = [None] * T
    beta_tree = [None] * T

    for n in range(T - 1, -1, -1):
        values_n = []
        deltas_n = []
        betas_n = []

        for k in range(n + 1):
            V_down = value_tree[n + 1][k]
            V_up = value_tree[n + 1][k + 1]

            S = stock_tree[n][k]
            S_down = stock_tree[n + 1][k]
            S_up = stock_tree[n + 1][k + 1]

            V = (q * V_up + (1 - q) * V_down) / R
            values_n.append(V)

            Delta = (V_up - V_down) / (S_up - S_down)

            B = (u * V_down - l * V_up) / ((u - l) * R)
            beta = B / (R ** n)

            deltas_n.append(Delta)
            betas_n.append(beta)

        value_tree[n] = values_n
        delta_tree[n] = deltas_n
        beta_tree[n] = betas_n

    return value_tree, delta_tree, beta_tree


# ============================================================
# PRICING BOTH OPTIONS
# ============================================================
for name, payoff in [("h1 = (100 - S3)+", payoff_h1), ("h2 = sqrt(S3) + 5", payoff_h2)]:
    price_density, terminal_info = price_by_binomial_density(S0, u, l, R, q, T, payoff)
    value_tree, delta_tree, beta_tree = backward_induction(stock_tree, R, q, payoff)
    price_backward = value_tree[0][0]

    print("=" * 60)
    print(name)
    print("-" * 60)
    print(f"Fair price at time 0 by binomial density  : {price_density:.6f}")
    print(f"Fair price at time 0 by backward induction: {price_backward:.6f}")
    print()

    print("Terminal nodes:")
    print("k_up |    S_T    |   Prob   |  Payoff")
    for k, ST, prob, pay in terminal_info:
        print(f"{k:4d} | {ST:8.4f} | {prob:8.6f} | {pay:8.6f}")
    print()


# ============================================================
# HELPER TO PRINT TREES
# ============================================================
def print_tree(tree, title, decimals=6):
    print(title)
    for n, level in enumerate(tree):
        formatted = [f"{x:.{decimals}f}" for x in level]
        print(f"n={n}: {formatted}")
    print()


# Full trees for h1
h1_values, h1_deltas, h1_betas = backward_induction(stock_tree, R, q, payoff_h1)

print_tree(stock_tree, "STOCK TREE", decimals=4)
print_tree(h1_values, "OPTION VALUE TREE for h1", decimals=6)
print_tree(h1_deltas, "DELTA TREE for h1", decimals=6)
print_tree(h1_betas, "BETA TREE for h1", decimals=6)

# Full trees for h2
h2_values, h2_deltas, h2_betas = backward_induction(stock_tree, R, q, payoff_h2)

print_tree(h2_values, "OPTION VALUE TREE for h2", decimals=6)
print_tree(h2_deltas, "DELTA TREE for h2", decimals=6)
print_tree(h2_betas, "BETA TREE for h2", decimals=6)


# ============================================================
# PART (b) and (c): observed trajectory
# s0 = 100, s1 = 98, s2 = 107.8
#
# Since:
# 100 -> 98 is a DOWN move
# 98 -> 107.8 is an UP move, because 98 * 1.1 = 107.8
#
# so the path is:
# n=0, k=0
# n=1, k=0
# n=2, k=1
# ============================================================
observed_path = [(0, 0), (1, 0), (2, 1)]

def extract_along_path(tree, path):
    return [tree[n][k] for n, k in path]

print("=" * 60)
print("OBSERVED TRAJECTORY")
print("=" * 60)
print("Path in nodes:", observed_path)
print("Observed stock prices:", extract_along_path(stock_tree, observed_path))
print()

for name, values, deltas, betas in [
    ("h1", h1_values, h1_deltas, h1_betas),
    ("h2", h2_values, h2_deltas, h2_betas),
]:
    prices_along = extract_along_path(values, observed_path)

    # Delta and beta are needed at n=0,1,2
    deltas_along = [deltas[n][k] for n, k in observed_path]
    betas_along = [betas[n][k] for n, k in observed_path]

    print(f"{name}:")
    print(f"  Fair prices at n=0,1,2 along observed path: {[round(x, 6) for x in prices_along]}")
    print(f"  Hedge deltas at n=0,1,2 along observed path: {[round(x, 6) for x in deltas_along]}")
    print(f"  Hedge betas  at n=0,1,2 along observed path: {[round(x, 6) for x in betas_along]}")
    print()


# ============================================================
# PLOTS (2x3 layout, clean labels + light watermark)
# ============================================================
def add_watermark_ax(ax):
    ax.text(
        0.5, 0.5,
        "Niccolò Maestri",
        transform=ax.transAxes,
        fontsize=18,
        alpha=0.08,
        ha="center",
        va="center",
        rotation=30
    )


def plot_tree_on_axis(ax, tree, title):
    for n, level in enumerate(tree):
        yvals = level
        xvals = [n] * len(level)

        ax.scatter(xvals, yvals, s=20)

        for k, y in enumerate(yvals):
            ax.text(n + 0.03, y, f"{y:.1f}", fontsize=9)

        if n < len(tree) - 1:
            for k, y in enumerate(level):
                y_down = tree[n + 1][k]
                y_up = tree[n + 1][k + 1]
                ax.plot([n, n + 1], [y, y_down], linewidth=0.8)
                ax.plot([n, n + 1], [y, y_up], linewidth=0.8)

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("n", fontsize=8, labelpad=2)
    ax.tick_params(axis='both', labelsize=7)
    ax.grid(True, alpha=0.3)

    add_watermark_ax(ax)


def plot_all_trees_3x2(stock_tree, h1_values, h1_deltas, h2_values, h2_deltas):
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)

    plot_tree_on_axis(axes[0, 0], stock_tree, "Stock Tree (h1)")
    plot_tree_on_axis(axes[1, 0], h1_values, "Value Tree (h1)")
    plot_tree_on_axis(axes[2, 0], h1_deltas, "Delta Tree (h1)")

    plot_tree_on_axis(axes[0, 1], stock_tree, "Stock Tree (h2)")
    plot_tree_on_axis(axes[1, 1], h2_values, "Value Tree (h2)")
    plot_tree_on_axis(axes[2, 1], h2_deltas, "Delta Tree (h2)")

    fig.suptitle("CRR Model Trees", fontsize=14)

    plt.show()
def plot_terminal_payoff(S0, u, l, T, payoff, title):
    ST_vals = [S0 * (u ** k) * (l ** (T - k)) for k in range(T + 1)]
    payoff_vals = [payoff(S) for S in ST_vals]

    plt.figure(figsize=(6, 4))
    plt.plot(ST_vals, payoff_vals, marker='o')
    plt.title(title)
    plt.xlabel(r"$S_T$")
    plt.ylabel("Payoff")
    plt.grid(True, alpha=0.3)
    add_watermark_ax(plt.gca())
    plt.tight_layout()
    plt.show()


def plot_option_prices_subplot(h1_values, h2_values, path):
    times = [n for n, _ in path]

    h1_vals = [h1_values[n][k] for n, k in path]
    h2_vals = [h2_values[n][k] for n, k in path]

    fig, axes = plt.subplots(2, 1, figsize=(11, 12), constrained_layout=True)

    # ===== h1 =====
    axes[0].plot(times, h1_vals, marker='o')
    axes[0].set_title("Fair Prices along Path (h1)")
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("Option value")
    axes[0].grid(True, alpha=0.3)

    # add values
    for x, y in zip(times, h1_vals):
        axes[0].text(x, y, f"{y:.3f}", fontsize=12, ha='left', va='bottom')

    # ===== h2 =====
    axes[1].plot(times, h2_vals, marker='o')
    axes[1].set_title("Fair Prices along Path (h2)")
    axes[1].set_xlabel("n")
    axes[1].set_ylabel("Option value")
    axes[1].grid(True, alpha=0.3)

    # add values
    for x, y in zip(times, h2_vals):
        axes[1].text(x, y, f"{y:.3f}", fontsize=12, ha='left', va='bottom')

    plt.show()

def plot_delta_along_path(delta_tree, path, title):
    times = [n for n, _ in path]
    delta_vals = [delta_tree[n][k] for n, k in path]

    plt.figure(figsize=(6, 4))
    plt.plot(times, delta_vals, marker='o')
    plt.title(title)
    plt.xlabel("n")
    plt.ylabel(r"$\Delta_n$")
    plt.grid(True, alpha=0.3)
    add_watermark_ax(plt.gca())
    plt.tight_layout()
    plt.show()


# ============================================================
# CALLS
# ============================================================

plot_all_trees_3x2(stock_tree, h1_values, h1_deltas, h2_values, h2_deltas)

plot_terminal_payoff(S0, u, l, T, payoff_h1, "Terminal Payoff h1")
plot_terminal_payoff(S0, u, l, T, payoff_h2, "Terminal Payoff h2")

plot_option_prices_subplot(h1_values, h2_values, observed_path)

plot_delta_along_path(h1_deltas, observed_path, "Delta Path h1")
plot_delta_along_path(h2_deltas, observed_path, "Delta Path h2")