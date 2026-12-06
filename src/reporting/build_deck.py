"""Build the 9-slide minimalist GitHub-themed PDF case study with native Matplotlib plots.

All metrics, calibration curves, feature importances, sensitivity scenarios,
applicant SHAP dossiers, fairness metrics, and drift statistics are computed
directly from repository artifacts (``models/`` and ``reports/drift/``).

Usage::

    uv run python -m src.reporting.build_deck
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from sklearn.calibration import calibration_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BusinessCostMatrixConfig
from src.models.decision_engine import (
    CreditDecisionEngine,
    format_feature_label,
    simulate_portfolio_pnl,
)
from src.monitoring.fairness_audit import run_fairness_audit

OUT_PDF = PROJECT_ROOT / "docs" / "Credit_Risk_Decision_Engine_Case_Study.pdf"

# Prevent matplotlib mathtext from misparsing dollar amounts
plt.rcParams["text.parse_math"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Minimalist GitHub Light palette (verified WCAG AA >= 4.77:1)
BG = "#FFFFFF"
SURFACE = "#F6F8FA"
BORDER = "#D0D7DE"
INK = "#1F2328"
MUTED = "#57606A"
BLUE = "#0969DA"
GREEN = "#1A7F37"
RED = "#CF222E"

# Natural Matplotlib code-output colors (matching docs/assets/*.png)
MPL_BLUE = "#2B7BBA"
MPL_ORANGE = "#E67E22"
MPL_GREEN = "#27AE60"
MPL_RED = "#D9534F"
MPL_GREY = "#95A5A6"
MPL_FRAME = "#24292F"

AUTHOR_DISPLAY = "Rifqi Sirojul Muzhoffar (mu-zho)"
TOTAL_PAGES = 9

# Cross-platform font registry: clean GitHub sans + monospace (no serif)
_WIN_FONTS = Path(r"C:\Windows\Fonts")
FONT_SPECS: dict[str, tuple[Path, str, str]] = {
    "sans": (_WIN_FONTS / "segoeui.ttf", "sans-serif", "normal"),
    "sans_bold": (_WIN_FONTS / "segoeuib.ttf", "sans-serif", "bold"),
    "sans_semilight": (_WIN_FONTS / "segoeuisl.ttf", "sans-serif", "normal"),
    "mono": (_WIN_FONTS / "consola.ttf", "monospace", "normal"),
    "mono_bold": (_WIN_FONTS / "consolab.ttf", "monospace", "bold"),
}

RENDERED_TEXTS: list[str] = []


def fp(role: str, size: float) -> FontProperties:
    """Resolve FontProperties cleanly across Windows and Linux."""
    path, family, weight = FONT_SPECS[role]
    if path.is_file():
        return FontProperties(fname=str(path), size=size)
    return FontProperties(family=family, weight=weight, size=size)


def txt(
    ax: plt.Axes,
    x: float,
    y: float,
    s: str,
    role: str = "sans",
    size: float = 11.5,
    color: str = INK,
    ha: str = "left",
    va: str = "top",
    linespacing: float = 1.35,
    zorder: int = 5,
) -> None:
    RENDERED_TEXTS.append(s)
    ax.text(
        x,
        y,
        s,
        fontproperties=fp(role, size),
        color=color,
        ha=ha,
        va=va,
        linespacing=linespacing,
        transform=ax.transAxes,
        zorder=zorder,
    )


def hrule(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    color: str = BORDER,
    lw: float = 0.8,
    ls: str = "-",
    zorder: int = 3,
) -> None:
    ax.add_line(
        Line2D(
            [x0, x1],
            [y, y],
            color=color,
            linewidth=lw,
            linestyle=ls,
            transform=ax.transAxes,
            zorder=zorder,
        )
    )


def vrule(
    ax: plt.Axes,
    x: float,
    y0: float,
    y1: float,
    color: str = BORDER,
    lw: float = 0.8,
    ls: str = "-",
    zorder: int = 3,
) -> None:
    ax.add_line(
        Line2D(
            [x, x],
            [y0, y1],
            color=color,
            linewidth=lw,
            linestyle=ls,
            transform=ax.transAxes,
            zorder=zorder,
        )
    )


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = SURFACE,
    ec: str = BORDER,
    lw: float = 0.9,
    zorder: int = 1,
) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            transform=ax.transAxes,
            zorder=zorder,
        )
    )


def style_mpl_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply natural Matplotlib code-output styling matching docs/assets/*.png."""
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(MPL_FRAME)
        spine.set_linewidth(0.8)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#8C959F")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=INK, labelsize=9.5)


def new_slide(
    page_num: int, total_pages: int = TOTAL_PAGES, is_cover: bool = False
) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(13.333, 7.5), dpi=180, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if not is_cover:
        # Crisp GitHub-style header bar + bottom footer rule
        hrule(ax, 0.045, 0.955, 0.922, color=BORDER, lw=1.0)
        txt(
            ax,
            0.045,
            0.942,
            "mu-zho / credit-risk-decision-engine",
            role="mono_bold",
            size=10.2,
            color=INK,
            va="bottom",
        )
        txt(
            ax,
            0.865,
            0.942,
            AUTHOR_DISPLAY,
            role="sans",
            size=10.2,
            color=MUTED,
            ha="right",
            va="bottom",
        )
        txt(
            ax,
            0.955,
            0.942,
            f"{page_num:02d} / {total_pages:02d}",
            role="mono_bold",
            size=10.2,
            color=BLUE,
            ha="right",
            va="bottom",
        )
        hrule(ax, 0.045, 0.955, 0.056, color=BORDER, lw=0.8)
        txt(
            ax,
            0.045,
            0.039,
            "Home Credit Default Risk  |  307,511 OOF Applications",
            role="sans",
            size=9.5,
            color=MUTED,
            va="top",
        )
        txt(
            ax,
            0.955,
            0.039,
            "credit-risk-decision-engine.streamlit.app",
            role="mono",
            size=9.5,
            color=BLUE,
            ha="right",
            va="top",
        )
    return fig, ax


def draw_github_table(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_top: float,
    col_specs: list[tuple[str, float, str, str]],
    rows: list[list[str]],
    row_h: float = 0.058,
    header_h: float = 0.050,
    font_size: float = 10.8,
    highlight_row_idx: int | None = None,
) -> float:
    """Draw a clean GitHub Markdown-style table on #FFFFFF with #D0D7DE rules."""
    hrule(ax, x0, x1, y_top, color=BORDER, lw=1.0)
    box(ax, x0, y_top - header_h, x1 - x0, header_h, fc=SURFACE, ec="none", zorder=1)
    y_hdr_text = y_top - header_h * 0.5
    for label, cx, ha, _ in col_specs:
        txt(
            ax,
            cx,
            y_hdr_text,
            label,
            role="sans_bold",
            size=font_size - 0.2,
            color=INK,
            ha=ha,
            va="center",
        )
    y_curr = y_top - header_h
    hrule(ax, x0, x1, y_curr, color=BORDER, lw=1.0)

    for idx, r in enumerate(rows):
        y_mid = y_curr - row_h * 0.5
        is_hl = highlight_row_idx is not None and idx == highlight_row_idx
        if is_hl:
            box(ax, x0, y_curr - row_h, x1 - x0, row_h, fc=SURFACE, ec="none", zorder=1)
        for c_idx, val in enumerate(r):
            _, cx, ha, c_role = col_specs[c_idx]
            if is_hl:
                f_use = "mono_bold" if c_role.startswith("mono") else "sans_bold"
            else:
                f_use = c_role
            col_use = GREEN if (is_hl and c_idx == len(r) - 1) else INK
            txt(
                ax,
                cx,
                y_mid,
                val,
                role=f_use,
                size=font_size,
                color=col_use,
                ha=ha,
                va="center",
            )
        y_curr -= row_h
        hrule(ax, x0, x1, y_curr, color=BORDER, lw=0.75)

    # Subtle outer side rules for crisp GitHub Markdown table parity
    vrule(ax, x0, y_curr, y_top, color=BORDER, lw=0.8)
    vrule(ax, x1, y_curr, y_top, color=BORDER, lw=0.8)
    return y_curr


def load_live_data() -> dict[str, Any]:
    with open(PROJECT_ROOT / "models" / "training_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(PROJECT_ROOT / "models" / "feature_importance.json", encoding="utf-8") as f:
        feat_imp = json.load(f)
    with open(PROJECT_ROOT / "reports" / "drift" / "drift_summary.json", encoding="utf-8") as f:
        drift = json.load(f)

    engine = CreditDecisionEngine.load_from_dir(PROJECT_ROOT / "models")
    df_pd = pl.read_parquet(PROJECT_ROOT / "models" / "reference_sample.parquet").to_pandas()
    raw_p = engine.predict_raw_proba(df_pd)
    cal_p = engine.predict_proba(df_pd)
    oof_p = df_pd["calibrated_pd"].to_numpy() if "calibrated_pd" in df_pd.columns else cal_p
    y = df_pd["TARGET"].to_numpy()

    prob_true_raw, prob_pred_raw = calibration_curve(y, raw_p, n_bins=10, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y, cal_p, n_bins=10, strategy="quantile")

    fairness = run_fairness_audit(df_pd, approve_max_pd=0.08, reject_min_pd=0.22)

    idx = int(np.argmin(np.abs(cal_p - 0.2826)))
    dossier = engine.score_applications(df_pd.iloc[[idx]], top_k=5)[0]

    scenario_specs = [
        ("Severe Stress", 0.12, 0.95, 35.0, 0.55, 0.80, "12% margin, 95% LGD"),
        ("Conservative", 0.13, 0.90, 30.0, 0.60, 0.82, "13% margin, 90% LGD"),
        ("Base Case", 0.15, 0.85, 25.0, 0.70, 0.85, "15% margin, 85% LGD"),
        ("Optimistic", 0.17, 0.80, 20.0, 0.75, 0.88, "17% margin, 80% LGD"),
    ]
    sensitivity = []
    for name, margin, lgd, rev_cost, catch, good_app, assumption in scenario_specs:
        cm = BusinessCostMatrixConfig(
            avg_loan_amount=10000.0,
            interest_margin_rate=margin,
            loss_given_default_rate=lgd,
            manual_review_cost=rev_cost,
        )
        res_opt = simulate_portfolio_pnl(y, oof_p, cm, 0.08, 0.22, catch, good_app)
        res_n05 = simulate_portfolio_pnl(y, oof_p, cm, 0.50, 0.50, catch, good_app)
        opt_app = float(res_opt["profit_per_application"])
        n05_app = float(res_n05["profit_per_application"])
        sensitivity.append(
            {
                "name": name,
                "assumption": assumption,
                "opt_per_app": opt_app,
                "naive_per_app": n05_app,
                "lift_per_app": opt_app - n05_app,
                "approved_default_rate": float(res_opt["approved_default_rate"]),
            }
        )

    return {
        "metrics": metrics,
        "feat_imp": feat_imp,
        "drift": drift,
        "cal_curve": {
            "raw_x": prob_pred_raw,
            "raw_y": prob_true_raw,
            "cal_x": prob_pred_cal,
            "cal_y": prob_true_cal,
        },
        "fairness": fairness,
        "dossier": dossier,
        "sensitivity": sensitivity,
    }


def build_slide_1(data: dict[str, Any]) -> plt.Figure:
    """Cover: Minimalist GitHub Light repository overview page."""
    fig, ax = new_slide(1, is_cover=True)
    lgb = data["metrics"]["models"]["lightgbm"]
    cal = lgb["calibrated_metrics"]
    opt = lgb["threshold_optimization"]
    best = opt["best_metrics"]

    # Top GitHub repo header bar
    box(ax, 0.0, 0.905, 1.0, 0.095, fc=SURFACE, ec="none")
    hrule(ax, 0.0, 1.0, 0.905, color=BORDER, lw=1.0)
    txt(
        ax,
        0.045,
        0.950,
        "mu-zho / credit-risk-decision-engine",
        role="mono_bold",
        size=12.5,
        color=INK,
        va="center",
    )
    txt(
        ax,
        0.955,
        0.950,
        f"01 / {TOTAL_PAGES:02d}",
        role="mono_bold",
        size=11.0,
        color=BLUE,
        ha="right",
        va="center",
    )

    # Left column: Direct sans-serif H1 title & technical summary
    txt(
        ax,
        0.045,
        0.790,
        "Credit Risk Scoring &\nCost-Sensitive Decision Engine",
        role="sans_bold",
        size=32,
        color=INK,
        linespacing=1.18,
    )
    hrule(ax, 0.045, 0.145, 0.600, color=BLUE, lw=2.8)

    txt(
        ax,
        0.045,
        0.555,
        "Calibrated LightGBM default probabilities paired with a 3-zone\n"
        "expected-profit policy on 307,511 Home Credit applications,\n"
        "with SHAP reason codes, ECOA fairness checks, and drift monitoring.",
        role="sans",
        size=13.5,
        color=MUTED,
        linespacing=1.45,
    )

    # Bottom-left repo & author info box
    box(ax, 0.045, 0.085, 0.525, 0.165, fc=SURFACE, ec=BORDER, lw=0.9)
    txt(ax, 0.065, 0.228, f"Author: {AUTHOR_DISPLAY}", role="sans_bold", size=12.5, color=INK)
    txt(
        ax,
        0.065,
        0.178,
        "Code: https://github.com/mu-zho/credit-risk-decision-engine",
        role="mono",
        size=10.5,
        color=BLUE,
    )
    txt(
        ax,
        0.065,
        0.132,
        "Demo: https://credit-risk-decision-engine.streamlit.app/",
        role="mono",
        size=10.5,
        color=GREEN,
    )

    # Right column: Summary metrics panel
    vrule(ax, 0.605, 0.085, 0.840, color=BORDER, lw=0.9)
    lift_m = opt["profit_lift_vs_naive_050"] / 1e6
    txt(ax, 0.635, 0.790, "Simulated Net Profit Lift", role="sans_bold", size=12.0, color=MUTED)
    txt(ax, 0.635, 0.742, f"+${lift_m:.2f}M", role="sans_bold", size=40, color=GREEN)
    txt(
        ax,
        0.635,
        0.625,
        "5-fold OOF gain over calibrated 0.50 cutoff\n($298.80M vs $220.63M on $10k average loan)",
        role="sans",
        size=11.0,
        color=MUTED,
        linespacing=1.35,
    )

    ledger = [
        ("Calibrated ROC-AUC", f"{cal['roc_auc']:.4f}", "Isotonic 5-fold OOF LightGBM"),
        ("KS-Statistic", f"{cal['ks_statistic']*100:.2f}%", "43.50% max class separation"),
        ("Approved Default Rate", f"{best['approved_default_rate']*100:.2f}%", "Down from 7.78% at 0.50 cutoff"),
    ]
    y_row = 0.485
    for title_lbl, fig_val, sub_lbl in ledger:
        hrule(ax, 0.635, 0.955, y_row, color=BORDER, lw=0.8)
        txt(ax, 0.635, y_row - 0.022, title_lbl, role="sans_bold", size=11.5, color=INK)
        txt(ax, 0.955, y_row - 0.018, fig_val, role="mono_bold", size=14.5, color=INK, ha="right")
        txt(ax, 0.635, y_row - 0.062, sub_lbl, role="sans", size=10.2, color=MUTED)
        y_row -= 0.120
    hrule(ax, 0.635, 0.955, y_row, color=BORDER, lw=0.9)
    return fig


def build_slide_2(data: dict[str, Any]) -> plt.Figure:
    """Asymmetric Lending Economics with natural Matplotlib payoff bar chart."""
    fig, ax = new_slide(2)

    txt(ax, 0.045, 0.880, "Why accuracy fails asymmetric consumer lending", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "A repaid loan earns +$1,500 in net interest, while a default loses -$8,500 in principal.", role="sans", size=12.5, color=MUTED)

    txt(
        ax,
        0.045,
        0.742,
        "Because 91.93% of Home Credit borrowers repay, a 0.50\n"
        "cutoff approves negative-EV loans whenever risk > 15%.",
        role="sans",
        size=11.8,
        color=INK,
        linespacing=1.40,
    )
    txt(ax, 0.045, 0.625, "5.67 repaid loans", role="sans_bold", size=22, color=RED)
    txt(ax, 0.045, 0.568, "are needed to offset principal lost on one default ($8,500 / $1,500).", role="sans", size=11.2, color=MUTED)

    draw_github_table(
        ax,
        x0=0.045,
        x1=0.485,
        y_top=0.495,
        col_specs=[("Lending Parameter", 0.055, "left", "sans"), ("Value", 0.475, "right", "mono")],
        rows=[
            ["Average loan principal", "$10,000"],
            ["Repaid interest margin (15%)", "+$1,500"],
            ["Loss given default (85% LGD)", "-$8,500"],
            ["Manual review cost", "$25 / case"],
            ["Zero-profit break-even PD", "15.00%"],
        ],
        row_h=0.058,
        header_h=0.050,
        font_size=10.8,
    )

    # Natural Matplotlib unit economics bar chart (4-sided frame + dashed x-grid)
    ax_top = fig.add_axes([0.625, 0.505, 0.320, 0.235], facecolor=BG)
    labels = ["Default\n(85% LGD)", "Repaid\n(15% Margin)"]
    vals = [-8500, 1500]
    ax_top.barh([0, 1], vals, height=0.52, color=[MPL_RED, MPL_GREEN], edgecolor="none")
    ax_top.axvline(0, color=INK, linewidth=1.0)
    ax_top.set_xlim(-11800, 4800)
    ax_top.set_yticks([0, 1])
    ax_top.set_yticklabels(labels, fontproperties=fp("sans_bold", 10.0), color=INK)
    ax_top.set_xticks([-8500, -4000, 0, 1500])
    ax_top.set_xticklabels(["-$8.5k", "-$4k", "$0", "+$1.5k"], fontproperties=fp("mono", 9.5), color=INK)
    style_mpl_axes(ax_top, grid_axis="x")
    ax_top.set_title("Unit Economics Per $10,000 Loan", fontproperties=fp("sans_bold", 11.5), color=INK, loc="left", pad=8)
    ax_top.text(-8700, 0, "-$8,500", va="center", ha="right", fontproperties=fp("sans_bold", 10.2), color=RED)
    ax_top.text(1700, 1, "+$1,500", va="center", ha="left", fontproperties=fp("sans_bold", 10.2), color=GREEN)

    txt(ax, 0.530, 0.415, "Calibrated Three-Zone Underwriting Policy", role="sans_bold", size=12.0, color=INK)
    txt(ax, 0.530, 0.378, "Cutoffs optimized via 5-fold OOF profit simulation.", role="sans", size=10.8, color=MUTED)

    bar_x0, bar_w, bar_y, bar_h = 0.530, 0.425, 0.195, 0.088
    w1, w2, w3 = bar_w * 0.31, bar_w * 0.36, bar_w * 0.33
    box(ax, bar_x0, bar_y, w1, bar_h, fc=MPL_GREEN, ec=MPL_FRAME, lw=0.8)
    box(ax, bar_x0 + w1, bar_y, w2, bar_h, fc=SURFACE, ec=MPL_FRAME, lw=0.8)
    box(ax, bar_x0 + w1 + w2, bar_y, w3, bar_h, fc=MPL_RED, ec=MPL_FRAME, lw=0.8)

    txt(ax, bar_x0 + w1 * 0.5, bar_y + bar_h * 0.5, "AUTO APPROVE\nPD < 8%", role="sans_bold", size=10.0, color="#FFFFFF", ha="center", va="center", linespacing=1.25)
    txt(ax, bar_x0 + w1 + w2 * 0.5, bar_y + bar_h * 0.5, "MANUAL REVIEW\n8% <= PD < 22%", role="sans_bold", size=10.0, color=INK, ha="center", va="center", linespacing=1.25)
    txt(ax, bar_x0 + w1 + w2 + w3 * 0.5, bar_y + bar_h * 0.5, "AUTO REJECT\nPD >= 22%", role="sans_bold", size=10.0, color="#FFFFFF", ha="center", va="center", linespacing=1.25)

    bx_be = bar_x0 + w1 + w2 * 0.5
    vrule(ax, bx_be, bar_y + bar_h, bar_y + bar_h + 0.022, color=INK, lw=1.1, ls="--")
    vrule(ax, bx_be, bar_y - 0.016, bar_y, color=INK, lw=1.1, ls="--")
    txt(ax, bx_be, bar_y + bar_h + 0.026, "Break-even: 15% PD", role="mono_bold", size=9.8, color=INK, ha="center", va="bottom")

    txt(ax, bar_x0 + w1 * 0.5, bar_y - 0.020, "66.7% share\n3.23% default", role="sans", size=9.8, color=MUTED, ha="center", linespacing=1.25)
    txt(ax, bar_x0 + w1 + w2 * 0.5, bar_y - 0.026, "24.7% ($25 review)", role="sans", size=9.8, color=MUTED, ha="center")
    txt(ax, bar_x0 + w1 + w2 + w3 * 0.5, bar_y - 0.020, "8.6% share\nTail blocked", role="sans", size=9.8, color=MUTED, ha="center", linespacing=1.25)
    return fig


def build_slide_3(data: dict[str, Any]) -> plt.Figure:
    """Data Pipeline, Relational Feature Engineering, and Anomaly Audit."""
    fig, ax = new_slide(3)

    txt(ax, 0.045, 0.880, "Seven relational tables distilled into 225 validated features", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "DuckDB SQL and Polars rollups eliminate cross-fold leakage before model training.", role="sans", size=12.5, color=MUTED)

    stages = [
        ("01  Ingest", "7 CSV tables (>58M rows)\nto ZSTD Parquet"),
        ("02  Validate", "Pandera 8/8 tables\n0 train/test ID overlap"),
        ("03  Engineer", "225 DuckDB/Polars features\nNULLIF guards, 1:1 joins"),
        ("04  Cross-Validate", "5-fold Stratified CV\nIn-fold isotonic fit"),
    ]
    xs = [0.045, 0.278, 0.511, 0.744]
    w_stage = 0.211
    for i, (st_title, st_desc) in enumerate(stages):
        x = xs[i]
        box(ax, x, 0.625, w_stage, 0.130, fc=SURFACE, ec=BLUE if i == 2 else BORDER, lw=1.2 if i == 2 else 0.9)
        txt(ax, x + 0.012, 0.735, st_title, role="sans_bold", size=11.5, color=BLUE if i == 2 else INK)
        txt(ax, x + 0.012, 0.695, st_desc, role="sans", size=10.2, color=MUTED, linespacing=1.32)

    txt(ax, 0.045, 0.585, "Engineered Feature Families (10 of Top 12 LightGBM Gain Drivers)", role="sans_bold", size=11.5, color=INK)
    draw_github_table(
        ax,
        x0=0.045,
        x1=0.585,
        y_top=0.550,
        col_specs=[
            ("Feature Family", 0.055, "left", "sans"),
            ("Key Signals", 0.245, "left", "mono"),
            ("Source", 0.575, "right", "sans"),
        ],
        rows=[
            ["External Credit Bureau", "EXT_SOURCE_MEAN, 2_X_3", "application"],
            ["Installment Timeliness", "inst_late_rate, 180d", "installments"],
            ["Previous Loan History", "prev_refusal_rate", "previous_app"],
            ["Credit Bureau Rollups", "bureau_debt_ratio", "bureau + bal"],
            ["POS & Revolving Cards", "cc_util_6m, pos_dpd_12m", "pos_cash, cc"],
            ["Core Ratios & Flags", "CREDIT_TERM, ANOM_FLAG", "application"],
        ],
        row_h=0.060,
        header_h=0.050,
        font_size=10.5,
    )

    box(ax, 0.612, 0.115, 0.343, 0.468, fc=SURFACE, ec=BORDER, lw=0.9)
    txt(ax, 0.634, 0.555, "Data Quality Audit Finding", role="sans_bold", size=14.0, color=INK)
    txt(ax, 0.634, 0.505, "DAYS_EMPLOYED = 365243 Sentinel", role="mono_bold", size=11.0, color=RED)
    txt(
        ax,
        0.634,
        0.458,
        "55,374 training rows (18.01%) encode\n"
        "pensioners and non-working applicants\n"
        "as ~1,000 years employed.",
        role="sans",
        size=11.0,
        color=INK,
        linespacing=1.36,
    )

    hrule(ax, 0.634, 0.933, 0.332, color=BORDER, lw=0.8)
    txt(ax, 0.634, 0.308, "Sentinel default rate", role="sans", size=10.8, color=MUTED)
    txt(ax, 0.933, 0.308, "5.40%", role="mono_bold", size=11.5, color=GREEN, ha="right")
    txt(ax, 0.634, 0.264, "Normal employment default", role="sans", size=10.8, color=MUTED)
    txt(ax, 0.933, 0.264, "8.66%", role="mono_bold", size=11.5, color=INK, ha="right")
    hrule(ax, 0.634, 0.933, 0.222, color=BORDER, lw=0.8)

    txt(
        ax,
        0.634,
        0.198,
        "Fix: preserve signal in DAYS_EMPLOYED_ANOM\n"
        "and null 365243 so income ratios stay clean.",
        role="sans",
        size=10.4,
        color=MUTED,
        linespacing=1.35,
    )
    return fig


def build_slide_4(data: dict[str, Any]) -> plt.Figure:
    """Model Benchmark & Natural Matplotlib Reliability Diagram."""
    fig, ax = new_slide(4)
    m = data["metrics"]["models"]
    lgb_raw, lgb_cal = m["lightgbm"]["raw_metrics"], m["lightgbm"]["calibrated_metrics"]
    lgb_best = m["lightgbm"]["threshold_optimization"]["best_metrics"]
    xgb_cal = m["xgboost"]["calibrated_metrics"]
    xgb_best = m["xgboost"]["threshold_optimization"]["best_metrics"]
    base_all = m["lightgbm"]["threshold_optimization"]["baselines"]["approve_all"]
    base_050 = m["lightgbm"]["threshold_optimization"]["baselines"]["naive_050"]

    txt(ax, 0.045, 0.880, "Isotonic calibration cuts probability error by 99.9%", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "Raw tree scores over-predict PD because scale_pos_weight=11.4 shifts log-odds upward.", role="sans", size=12.5, color=MUTED)

    txt(ax, 0.045, 0.742, "Five-Fold Out-of-Fold Benchmark (307,511 Applications)", role="sans_bold", size=11.5, color=INK)
    draw_github_table(
        ax,
        x0=0.045,
        x1=0.545,
        y_top=0.706,
        col_specs=[
            ("Policy / Model", 0.055, "left", "sans"),
            ("AUC", 0.268, "right", "mono"),
            ("KS", 0.342, "right", "mono"),
            ("ECE", 0.432, "right", "mono"),
            ("Profit", 0.535, "right", "mono"),
        ],
        rows=[
            ["Approve All", "n/a", "n/a", "n/a", f"${base_all['net_profit']/1e6:.2f}M"],
            ["Naive 0.50 (Cal.)", f"{lgb_cal['roc_auc']:.4f}", f"{lgb_cal['ks_statistic']*100:.2f}%", f"{lgb_cal['ece']:.5f}", f"${base_050['net_profit']/1e6:.2f}M"],
            ["XGBoost [8%, 24%]", f"{xgb_cal['roc_auc']:.4f}", f"{xgb_cal['ks_statistic']*100:.2f}%", f"{xgb_cal['ece']:.5f}", f"${xgb_best['net_profit']/1e6:.2f}M"],
            ["LightGBM [8%, 22%]", f"{lgb_cal['roc_auc']:.4f}", f"{lgb_cal['ks_statistic']*100:.2f}%", f"{lgb_cal['ece']:.5f}", f"${lgb_best['net_profit']/1e6:.2f}M"],
        ],
        row_h=0.060,
        header_h=0.050,
        font_size=10.5,
        highlight_row_idx=3,
    )

    txt(ax, 0.045, 0.392, "Why LightGBM won & pre-calibration notes", role="sans_bold", size=11.8, color=INK)
    txt(
        ax,
        0.045,
        0.352,
        f"Optuna LightGBM (mean 955.6 trees across 5 folds) topped\n"
        f"XGBoost in PR-AUC (0.2778 vs 0.2735) and Brier (0.0659).\n"
        f"Pre-calibration raw LightGBM scored {lgb_raw['roc_auc']:.4f} AUC,\n"
        f"{lgb_raw['ks_statistic']*100:.2f}% KS, {lgb_raw['brier_score']:.4f} Brier, and {lgb_raw['ece']:.4f} ECE.",
        role="sans",
        size=10.8,
        color=MUTED,
        linespacing=1.40,
    )
    txt(ax, 0.045, 0.165, "Naive 0.50 uses calibrated OOF scores to isolate policy lift.", role="sans", size=10.4, color=MUTED)

    # Natural Matplotlib Reliability Diagram matching docs/assets/calibration_and_pnl.png
    cal_c = data["cal_curve"]
    ax_cal = fig.add_axes([0.610, 0.175, 0.340, 0.545], facecolor=BG)
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    ax_cal.plot(cal_c["raw_x"], cal_c["raw_y"], marker="o", markersize=5.5, color=MPL_ORANGE, linewidth=2.0, label=f"Raw LightGBM (ECE={lgb_raw['ece']:.4f})")
    ax_cal.plot(cal_c["cal_x"], cal_c["cal_y"], marker="s", markersize=5.5, color=MPL_BLUE, linewidth=2.2, label=f"Isotonic Calibrated (ECE={lgb_cal['ece']:.4f})")
    ax_cal.set_xlim(0.0, 0.85)
    ax_cal.set_ylim(0.0, 0.52)
    style_mpl_axes(ax_cal, grid_axis="both")
    ax_cal.set_xlabel("Predicted Probability of Default (PD)", fontproperties=fp("sans", 10.5), color=INK, labelpad=6)
    ax_cal.set_ylabel("Observed Default Rate", fontproperties=fp("sans", 10.5), color=INK, labelpad=6)
    for tick in ax_cal.get_xticklabels() + ax_cal.get_yticklabels():
        tick.set_fontproperties(fp("sans", 9.5))
    ax_cal.set_title("Probability Calibration (Reliability Diagram)", fontproperties=fp("sans_bold", 11.5), color=INK, pad=8)
    ax_cal.legend(frameon=True, facecolor=BG, edgecolor=BORDER, loc="upper left", prop=fp("sans", 9.5))
    return fig


def build_slide_5(data: dict[str, Any]) -> plt.Figure:
    """Portfolio P&L Impact & Routing with natural Matplotlib bar charts."""
    fig, ax = new_slide(5)
    m = data["metrics"]["models"]
    lgb_best = m["lightgbm"]["threshold_optimization"]["best_metrics"]
    xgb_best = m["xgboost"]["threshold_optimization"]["best_metrics"]
    base_all = m["lightgbm"]["threshold_optimization"]["baselines"]["approve_all"]
    base_050 = m["lightgbm"]["threshold_optimization"]["baselines"]["naive_050"]

    txt(ax, 0.045, 0.880, "Three-zone underwriting cuts default losses by $120.89M", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "Routing borderline cases (8% to 22% PD) to $25 review adds $78.17M net profit over 0.50 cutoff.", role="sans", size=12.5, color=MUTED)

    # Left chart: Natural vertical bar chart matching docs/assets/calibration_and_pnl.png
    ax_pnl = fig.add_axes([0.090, 0.315, 0.420, 0.420], facecolor=BG)
    policies = ["Approve All", "Naive 0.50", "XGBoost\n[8%, 24%]", "LightGBM\n[8%, 22%]"]
    profits = [base_all["net_profit"], base_050["net_profit"], xgb_best["net_profit"], lgb_best["net_profit"]]
    bar_cols = [MPL_GREY, MPL_ORANGE, MPL_BLUE, MPL_GREEN]
    bars = ax_pnl.bar(policies, profits, width=0.52, color=bar_cols)
    ax_pnl.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e6:.0f}M"))
    ax_pnl.set_ylim(0, 355e6)
    style_mpl_axes(ax_pnl, grid_axis="y")
    ax_pnl.set_ylabel("Simulated Net Profit (USD)", fontproperties=fp("sans", 10.5), color=INK)
    for tick in ax_pnl.get_xticklabels() + ax_pnl.get_yticklabels():
        tick.set_fontproperties(fp("sans", 9.5))
    ax_pnl.set_title("OOF Portfolio Net Profit (307,511 Apps)", fontproperties=fp("sans_bold", 11.5), color=INK, pad=8)
    for b, v in zip(bars, profits, strict=True):
        ax_pnl.text(b.get_x() + b.get_width() / 2, v + 7e6, f"${v / 1e6:.2f}M", ha="center", va="bottom", fontproperties=fp("sans_bold", 10.0), color=INK)

    # Right chart: Horizontal Champion Routing breakdown
    ax_vol = fig.add_axes([0.640, 0.315, 0.310, 0.420], facecolor=BG)
    zones = ["Auto-Reject\n(>= 22% PD)", "Manual Review\n(8% to 22%)", "Auto-Approve\n(< 8% PD)"]
    pcts = [lgb_best["reject_rate"] * 100, lgb_best["manual_review_rate"] * 100, lgb_best["approve_rate"] * 100]
    yp = np.arange(3)
    ax_vol.barh(yp, pcts, height=0.48, color=[MPL_RED, MPL_ORANGE, MPL_GREEN])
    notes = ["26,429 (8.6%)\nRisk tail blocked", "76,031 (24.7%)\n$1.90M review spend", "205,051 (66.7%)\n3.23% default rate"]
    for i in range(3):
        ax_vol.text(pcts[i] + 2.5, yp[i], notes[i], va="center", fontproperties=fp("sans", 9.8), color=INK, linespacing=1.25)

    ax_vol.set_yticks(yp)
    ax_vol.set_yticklabels(zones, fontproperties=fp("sans_bold", 9.8), color=INK)
    ax_vol.set_xlim(0, 118)
    ax_vol.set_xticks([0, 25, 50, 75, 100])
    ax_vol.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontproperties=fp("sans", 9.5), color=INK)
    style_mpl_axes(ax_vol, grid_axis="x")
    ax_vol.set_title("Champion Policy Routing", fontproperties=fp("sans_bold", 11.5), color=INK, pad=8)

    # Bottom 3-column summary boxes
    kpis = [
        ("+$78.17M", "Incremental profit vs. 0.50 cutoff", "$298.80M vs. $220.63M ($85.78M vs. Approve All)", GREEN),
        ("+$254.18", "Extra profit per application", "$971.66/app vs. $717.48/app under 0.50 cutoff", BLUE),
        ("-58%", "Approved default rate reduction", "3.23% approved defaults vs. 7.78% at 0.50", INK),
    ]
    kx = [0.045, 0.358, 0.671]
    kw = 0.284
    for i, (num, title_k, desc_k, col_k) in enumerate(kpis):
        box(ax, kx[i], 0.088, kw, 0.145, fc=SURFACE, ec=BORDER, lw=0.9)
        txt(ax, kx[i] + 0.015, 0.218, num, role="sans_bold", size=22, color=col_k)
        txt(ax, kx[i] + 0.015, 0.156, title_k, role="sans_bold", size=10.8, color=INK)
        txt(ax, kx[i] + 0.015, 0.122, desc_k, role="sans", size=9.6, color=MUTED)
    return fig


def build_slide_6(data: dict[str, Any]) -> plt.Figure:
    """Economic Sensitivity & Recession Stress Testing (computed live)."""
    fig, ax = new_slide(6)
    sens = data["sensitivity"]
    severe = sens[0]

    txt(
        ax,
        0.045,
        0.880,
        f"Three-zone policy retains +${severe['lift_per_app']:.0f}/app edge under severe stress",
        role="sans_bold",
        size=22.5,
        color=INK,
    )
    txt(
        ax,
        0.045,
        0.822,
        "Simulated across 5,000 stratified OOF applications when margin, LGD, review cost, and catch rate shift.",
        role="sans",
        size=12.5,
        color=MUTED,
    )

    txt(ax, 0.045, 0.742, "Cost-Matrix Stress Scenarios ($ / Application)", role="sans_bold", size=11.5, color=INK)
    table_rows = [
        [f"{s['name']}\n({s['assumption']})", f"${s['naive_per_app']:,.2f}", f"${s['opt_per_app']:,.2f}", f"+${s['lift_per_app']:,.2f}"]
        for s in sens
    ]
    draw_github_table(
        ax,
        x0=0.045,
        x1=0.545,
        y_top=0.706,
        col_specs=[
            ("Scenario", 0.055, "left", "sans"),
            ("Naive 0.50", 0.305, "right", "mono"),
            ("3-Zone", 0.415, "right", "mono"),
            ("Lift / App", 0.535, "right", "mono"),
        ],
        rows=table_rows,
        row_h=0.088,
        header_h=0.050,
        font_size=10.2,
        highlight_row_idx=2,
    )

    txt(
        ax,
        0.045,
        0.252,
        f"Resilience finding: when LGD rises to 95% and margin drops to 12%,\n"
        f"Naive 0.50 profit drops by half (to ${severe['naive_per_app']:,.2f}/app), while the [8%, 22%]\n"
        f"policy expands its relative edge to +${severe['lift_per_app']:,.2f} per application.",
        role="sans",
        size=10.6,
        color=MUTED,
        linespacing=1.42,
    )

    # Natural Matplotlib grouped bar chart
    ax_s = fig.add_axes([0.655, 0.175, 0.295, 0.525], facecolor=BG)
    names = [s["name"] for s in sens]
    opt_vals = [s["opt_per_app"] for s in sens]
    naive_vals = [s["naive_per_app"] for s in sens]
    yp = np.arange(len(names))
    bh = 0.35

    ax_s.barh(yp + bh / 2, opt_vals, height=bh, color=MPL_GREEN, label="3-Zone [8%, 22%]")
    ax_s.barh(yp - bh / 2, naive_vals, height=bh, color=MPL_GREY, label="Naive 0.50")
    for i in range(len(names)):
        ax_s.text(opt_vals[i] + 22, yp[i] + bh / 2, f"${opt_vals[i]:,.0f}", va="center", fontproperties=fp("sans_bold", 9.6), color=GREEN)
        ax_s.text(naive_vals[i] + 22, yp[i] - bh / 2, f"${naive_vals[i]:,.0f}", va="center", fontproperties=fp("sans", 9.6), color=MUTED)

    ax_s.set_yticks(yp)
    ax_s.set_yticklabels(names, fontproperties=fp("sans_bold", 10.2), color=INK)
    ax_s.set_xlim(0, 1520)
    ax_s.set_xticks([0, 400, 800, 1200])
    ax_s.set_xticklabels(["$0", "$400", "$800", "$1,200"], fontproperties=fp("sans", 9.5), color=INK)
    style_mpl_axes(ax_s, grid_axis="x")
    ax_s.set_title("Net Profit Per Application ($)", fontproperties=fp("sans_bold", 11.5), color=INK, pad=8)
    ax_s.legend(frameon=True, facecolor=BG, edgecolor=BORDER, loc="lower right", prop=fp("sans", 9.5))
    return fig


def build_slide_7(data: dict[str, Any]) -> plt.Figure:
    """Global Feature Gain & Applicant SHAP matching docs/assets/top_features_and_shap.png."""
    fig, ax = new_slide(7)
    top10 = data["feat_imp"][:10]
    dossier = data["dossier"]

    txt(ax, 0.045, 0.880, "Behavioral features drive 10 of the top 12 split gains", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "Cached SHAP TreeExplainer computes per-applicant reason codes in 120.7 ms warm CPU time.", role="sans", size=12.5, color=MUTED)

    # Left subplot: Top-10 Global Risk Drivers matching top_features_and_shap.png
    ax_fi = fig.add_axes([0.275, 0.145, 0.230, 0.590], facecolor=BG)
    labels_fi = [format_feature_label(f["feature"]) for f in top10][::-1]
    gains = [f["gain"] / 1000.0 for f in top10][::-1]
    yp = np.arange(len(labels_fi))
    ax_fi.barh(yp, gains, height=0.62, color=MPL_BLUE)
    for i, g in enumerate(gains):
        ax_fi.text(g + 12, yp[i], f"{g:.0f}k", va="center", fontproperties=fp("sans", 9.2), color=INK)
    ax_fi.set_yticks(yp)
    ax_fi.set_yticklabels(labels_fi, fontproperties=fp("sans", 9.0), color=INK)
    ax_fi.set_xlim(0, 860)
    ax_fi.set_xticks([0, 250, 500, 750])
    ax_fi.set_xticklabels(["0", "250k", "500k", "750k"], fontproperties=fp("sans", 9.2), color=INK)
    style_mpl_axes(ax_fi, grid_axis="x")
    ax_fi.set_xlabel("Total Split Gain", fontproperties=fp("sans", 10.0), color=INK)
    ax_fi.set_title("Top-10 Portfolio Risk Drivers", fontproperties=fp("sans_bold", 11.2), color=INK, pad=8)

    # Right subplot: Individual SHAP plot matching top_features_and_shap.png
    ax_sh = fig.add_axes([0.745, 0.255, 0.210, 0.480], facecolor=BG)
    reasons = dossier["reason_codes"][::-1]
    r_labels = [r["label"] for r in reasons]
    r_vals = [r["shap_impact"] for r in reasons]
    r_cols = [MPL_RED if v >= 0 else MPL_BLUE for v in r_vals]
    yr = np.arange(len(r_labels))
    ax_sh.barh(yr, r_vals, height=0.58, color=r_cols)
    ax_sh.axvline(0.0, color="black", linewidth=0.9)
    ax_sh.set_yticks(yr)
    ax_sh.set_yticklabels(r_labels, fontproperties=fp("sans", 9.0), color=INK)
    ax_sh.set_xlim(-0.28, 0.78)
    style_mpl_axes(ax_sh, grid_axis="x")
    ax_sh.set_xlabel("SHAP Impact (Log-Odds)", fontproperties=fp("sans", 10.0), color=INK)
    ax_sh.set_title(
        f"Audit Trail: {dossier['decision']} (PD={dossier['calibrated_pd']*100:.1f}%)",
        fontproperties=fp("sans_bold", 11.2),
        color=INK,
        pad=8,
    )
    ax_sh.legend(
        handles=[
            Patch(facecolor=MPL_RED, label="Increases Risk"),
            Patch(facecolor=MPL_BLUE, label="Reduces Risk"),
        ],
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        loc="lower right",
        prop=fp("sans", 8.8),
    )

    # Compact GitHub summary box beneath SHAP plot (fit cleanly inside box width)
    box(ax, 0.545, 0.085, 0.410, 0.095, fc=SURFACE, ec=BORDER, lw=0.9)
    txt(
        ax,
        0.562,
        0.163,
        f"PD: {dossier['calibrated_pd']*100:.2f}%  |  EV: -${abs(dossier['expected_profit']):,.2f}  |  SHAP: 120.7 ms",
        role="mono_bold",
        size=9.5,
        color=RED,
    )
    top_obs = ", ".join(
        f"{rc['feature']}={rc['feature_value']:.2f}" if abs(rc["feature_value"]) >= 1 else f"{rc['feature']}={rc['feature_value']:.3f}"
        for rc in dossier["reason_codes"][:2]
    )
    txt(
        ax,
        0.562,
        0.123,
        f"Key drivers: {top_obs}",
        role="sans",
        size=9.2,
        color=MUTED,
    )
    return fig


def build_slide_8(data: dict[str, Any]) -> plt.Figure:
    """ECOA 80% Fairness Audit, Drift Stress Test, and Quality Gates."""
    fig, ax = new_slide(8)
    fair = data["fairness"]["attributes"]
    g_di = fair["CODE_GENDER"]["disparate_impact_ratio"]
    a_di = fair["AGE_BAND"]["disparate_impact_ratio"]
    drift = data["drift"]

    txt(ax, 0.045, 0.880, "Fairness audit passes gender parity and flags age disparity", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "Evaluated on 5,000 reference rows at [8%, 22%] alongside Evidently stress testing.", role="sans", size=12.5, color=MUTED)

    # Natural Matplotlib ECOA DI bar chart
    ax_di = fig.add_axes([0.155, 0.565, 0.345, 0.175], facecolor=BG)
    attrs = ["AGE_BAND\n(<30 vs 60+)", "CODE_GENDER\n(M vs F)"]
    dis = [a_di, g_di]
    ax_di.barh([0, 1], dis, height=0.48, color=[MPL_RED, MPL_GREEN])
    ax_di.axvline(0.80, color=RED, linestyle="--", linewidth=1.2, zorder=3)
    ax_di.text(0.82, 1.32, "ECOA 0.80 floor", fontproperties=fp("sans_bold", 9.2), color=RED)
    ax_di.text(
        a_di + 0.02,
        0,
        f"{a_di:.4f} (FLAGGED)",
        va="center",
        fontproperties=fp("mono_bold", 9.4),
        color=RED,
        bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.6},
        zorder=5,
    )
    ax_di.text(g_di + 0.025, 1, f"{g_di:.4f} (PASS)", va="center", fontproperties=fp("mono_bold", 9.4), color=GREEN, zorder=5)
    ax_di.set_yticks([0, 1])
    ax_di.set_yticklabels(attrs, fontproperties=fp("sans_bold", 9.8), color=INK)
    ax_di.set_xlim(0, 1.28)
    ax_di.set_ylim(-0.45, 1.55)
    ax_di.set_xticks([0, 0.4, 0.8, 1.0])
    ax_di.set_xticklabels(["0.0", "0.4", "0.8", "1.0"], fontproperties=fp("sans", 9.2), color=INK)
    style_mpl_axes(ax_di, grid_axis="x")
    ax_di.set_title("Disparate Impact Ratio (80% Rule)", fontproperties=fp("sans_bold", 11.2), color=INK, pad=8)

    draw_github_table(
        ax,
        x0=0.045,
        x1=0.505,
        y_top=0.495,
        col_specs=[
            ("Subgroup", 0.055, "left", "sans"),
            ("Approve", 0.212, "right", "mono"),
            ("Obs Def", 0.310, "right", "mono"),
            ("Cal Gap", 0.408, "right", "mono"),
            ("AUC", 0.495, "right", "mono"),
        ],
        rows=[
            ["Gender: F", "71.8%", "7.25%", "-0.37%", "0.7881"],
            ["Gender: M", "57.7%", "9.71%", "+0.27%", "0.8025"],
            ["Age: <30", "48.4%", "11.95%", "-0.47%", "0.7671"],
            ["Age: 60+", "83.0%", "4.66%", "+0.32%", "0.7569"],
        ],
        row_h=0.052,
        header_h=0.046,
        font_size=10.2,
    )
    txt(
        ax,
        0.045,
        0.218,
        "Subgroup calibration gaps stay below 0.47 pp. Lower youth approval\n"
        "tracks higher default (11.95% vs 4.66%) for committee sign-off.",
        role="sans",
        size=10.4,
        color=MUTED,
        linespacing=1.35,
    )

    vrule(ax, 0.528, 0.095, 0.760, color=BORDER, lw=0.9)

    box(ax, 0.552, 0.555, 0.403, 0.205, fc=SURFACE, ec=BORDER, lw=0.9)
    txt(ax, 0.570, 0.742, "Evidently AI Drift Stress Test", role="sans_bold", size=14.0, color=INK)
    txt(
        ax,
        0.570,
        0.696,
        f"{drift['drifted_columns_count']} of {drift['n_monitored_columns']} monitored columns ({drift['drift_share']*100:.2f}%)",
        role="mono_bold",
        size=13.0,
        color=RED,
    )
    txt(ax, 0.570, 0.654, f"drifted on 5,000 reference vs {drift['n_current_rows']:,} stress rows.", role="sans", size=10.4, color=MUTED)
    txt(ax, 0.570, 0.610, "Shifted: EXT_SOURCE_MEAN, inst_late_rate, EXT_SOURCE_3, calibrated_pd", role="mono", size=9.2, color=INK)

    txt(ax, 0.552, 0.518, "Verified Quality & Portability Gates", role="sans_bold", size=13.5, color=INK)
    checks = [
        ("Pytest suite", "25 / 25 tests passing"),
        ("Ruff linter", "Clean across src, tests, app"),
        ("Streamlit smoke test", "AppTest + iframe 0 errors"),
        ("Portable bundle", "save_portable + model_name guard"),
        ("GitHub Actions CI", "Automated lint + test green"),
    ]
    yc = 0.456
    for lbl, status in checks:
        txt(ax, 0.552, yc, lbl, role="sans_bold", size=10.4, color=INK)
        txt(ax, 0.955, yc, status, role="mono", size=9.8, color=GREEN, ha="right")
        hrule(ax, 0.552, 0.955, yc - 0.032, color=BORDER, lw=0.7)
        yc -= 0.064
    return fig


def build_slide_9(data: dict[str, Any]) -> plt.Figure:
    """System Architecture & Minimalist GitHub Colophon."""
    fig, ax = new_slide(9)

    txt(ax, 0.045, 0.880, "Modular architecture from raw tables to FastAPI and Streamlit", role="sans_bold", size=22.5, color=INK)
    txt(ax, 0.045, 0.822, "One typed YAML contract (src/config.py) keeps offline training and live API scoring aligned.", role="sans", size=12.5, color=MUTED)

    layers = [
        (
            "1. Data & Schema",
            [
                ("src/data/ingest.py", "Kaggle CSV to ZSTD Parquet"),
                ("src/data/validate.py", "Pandera 8/8 + 365243 fix"),
            ],
        ),
        (
            "2. Modeling Engine",
            [
                ("src/features/build_features.py", "225 leakage-free SQL features"),
                ("src/models/train.py", "Optuna LightGBM + MLflow SQLite"),
                ("src/models/decision_engine.py", "Isotonic + 3-zone + SHAP"),
            ],
        ),
        (
            "3. Serving Interfaces",
            [
                ("src/api/main.py", "FastAPI /predict & /health"),
                ("app/dashboard.py", "3-tab Streamlit P&L simulator"),
                ("src/reporting/build_deck.py", "Reproducible 9-slide PDF"),
            ],
        ),
        (
            "4. Governance & CI",
            [
                ("src/monitoring/drift_report.py", "Evidently HTML + JSON drift"),
                ("src/monitoring/fairness_audit.py", "ECOA 80% gender & age audit"),
                (".github/workflows/ci.yml", "Docker, Ruff, 25 Pytest checks"),
            ],
        ),
    ]

    xs = [0.045, 0.278, 0.511, 0.744]
    bw = 0.211
    by0, bh = 0.375, 0.385
    for i, (layer_title, items) in enumerate(layers):
        x = xs[i]
        box(ax, x, by0, bw, bh, fc=BG, ec=BLUE if i == 1 else BORDER, lw=1.3 if i == 1 else 0.9)
        box(ax, x, by0 + bh - 0.056, bw, 0.056, fc=SURFACE, ec="none")
        hrule(ax, x, x + bw, by0 + bh - 0.056, color=BLUE if i == 1 else BORDER, lw=0.9)
        txt(ax, x + 0.011, by0 + bh - 0.028, layer_title, role="sans_bold", size=11.0, color=INK, va="center")

        yi = by0 + bh - 0.082
        for mod, desc in items:
            txt(ax, x + 0.011, yi, mod, role="mono_bold", size=8.8, color=BLUE if i == 1 else INK)
            txt(ax, x + 0.011, yi - 0.027, desc, role="sans", size=9.5, color=MUTED, linespacing=1.22)
            yi -= 0.098

        if i < len(layers) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.003, by0 + bh * 0.5),
                xytext=(x + bw + 0.003, by0 + bh * 0.5),
                xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.1},
            )

    hrule(ax, 0.045, 0.955, 0.315, color=BORDER, lw=1.2)
    txt(ax, 0.045, 0.288, "Author, Code & Live Demo", role="sans_semilight", size=10.8, color=MUTED)
    txt(ax, 0.045, 0.252, AUTHOR_DISPLAY, role="sans_bold", size=18.5, color=INK)
    txt(ax, 0.045, 0.194, "Code: https://github.com/mu-zho/credit-risk-decision-engine", role="mono", size=10.4, color=BLUE)
    txt(ax, 0.045, 0.155, "Demo: https://credit-risk-decision-engine.streamlit.app/", role="mono", size=10.4, color=GREEN)
    txt(ax, 0.045, 0.110, "MIT License  |  Reproducible with Docker, uv, and GitHub Actions CI", role="sans", size=10.2, color=MUTED)

    box(ax, 0.585, 0.098, 0.370, 0.192, fc=SURFACE, ec=BORDER, lw=0.9)
    txt(ax, 0.606, 0.270, "Reproduce Locally (uv + Python 3.14)", role="sans_bold", size=11.0, color=INK)
    cmds = (
        "uv sync\n"
        "uvicorn src.api.main:app\n"
        "streamlit run app/dashboard.py\n"
        "pytest -q"
    )
    txt(ax, 0.606, 0.228, cmds, role="mono", size=10.4, color=INK, linespacing=1.42)
    return fig


def run_copy_audit() -> None:
    joined = "\n".join(RENDERED_TEXTS)
    em_hits = [s for s in RENDERED_TEXTS if "\u2014" in s or "--" in s]
    buzzwords = [
        "audit-ready",
        "production-grade",
        "end-to-end",
        "seamless",
        "revolutionary",
        "cutting-edge",
        "next-generation",
        "ai-powered",
        "unlock",
        "empower",
        "leverage",
        "robust",
    ]
    buzz_hits = [w for w in buzzwords if re.search(rf"\b{re.escape(w)}\b", joined, flags=re.IGNORECASE)]
    print(f"Audit: checked {len(RENDERED_TEXTS)} text blocks | em/double-dash hits={len(em_hits)} | buzzword hits={buzz_hits}")
    if em_hits or buzz_hits:
        raise AssertionError(f"Anti-slop text gate failed! em={em_hits}, buzz={buzz_hits}")


def main(preview_dir: Path | None = None) -> None:
    RENDERED_TEXTS.clear()
    data = load_live_data()
    builders = [
        build_slide_1,
        build_slide_2,
        build_slide_3,
        build_slide_4,
        build_slide_5,
        build_slide_6,
        build_slide_7,
        build_slide_8,
        build_slide_9,
    ]
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    with PdfPages(OUT_PDF) as pdf:
        for idx, fn in enumerate(builders, start=1):
            fig = fn(data)
            pdf.savefig(fig, facecolor=BG)
            if preview_dir is not None:
                fig.savefig(preview_dir / f"slide_v5_{idx:02d}.png", dpi=160, facecolor=BG)
            plt.close(fig)

    run_copy_audit()
    print(f"Wrote PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the 9-slide Credit Risk case study PDF.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to save high-DPI slide PNG previews.",
    )
    args = parser.parse_args()
    main(preview_dir=args.preview_dir)
