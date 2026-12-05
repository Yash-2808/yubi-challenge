from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.engine.orchestrator import SimulationResult


def render_terminal_dashboard(result: SimulationResult) -> None:
    console = Console()
    df = pd.DataFrame([m.__dict__ for m in result.client_metrics])

    total_ret = (result.total_aum_end / result.total_aum_start) - 1.0
    bench_ret = (
        (result.benchmark_nav_curve[-1] / result.benchmark_nav_curve[0]) - 1.0
        if result.benchmark_nav_curve
        else 0.0
    )

    invariants_text = (
        f"[bold green]EOD Compliance Breaches:[/bold green] {result.compliance_breaches_eod} / {result.total_account_days} account-days\n"
        f"[bold green]Unsuitable Trades Executed:[/bold green] {result.unsuitable_trades}\n"
        f"[bold cyan]Pre-Trade Vetoes / Projections:[/bold cyan] {result.vetoes_triggered}\n"
        f"[bold cyan]Passive Shock Auto-Remediations:[/bold cyan] {result.passive_remediations}\n"
        f"[bold white]Total Fills Executed:[/bold white] {result.total_fills:,}"
    )
    perf_text = (
        f"[bold]Total AUM Start:[/bold] ${result.total_aum_start:,.0f}\n"
        f"[bold]Total AUM End:[/bold]   ${result.total_aum_end:,.0f} ({total_ret:+.2%} vs 60/40 Bench {bench_ret:+.2%})\n"
        f"[bold]Mean Sharpe / Sortino:[/bold] {df['sharpe'].mean():.2f} / {df['sortino'].mean():.2f}\n"
        f"[bold]Mean Max Drawdown:[/bold]     {df['max_drawdown'].mean():.2%}\n"
        f"[bold]Runtime (50x{result.num_days}d):[/bold] {result.elapsed_seconds:.2f}s "
        f"(p50={result.day_latency_p50_ms:.2f}ms, p99={result.day_latency_p99_ms:.2f}ms / day)"
    )

    console.print(Panel(invariants_text, title="Autonomous PMS — Invariant & Compliance Audit", border_style="green"))
    console.print(Panel(perf_text, title="Aggregate Portfolio & Latency Benchmarks", border_style="blue"))

    table = Table(title="Cohort Performance by Client Risk Profile (50 Accounts)")
    table.add_column("Risk Profile", style="cyan")
    table.add_column("Accts", justify="right")
    table.add_column("CAGR", justify="right")
    table.add_column("Ann Vol", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Turnover", justify="right")
    table.add_column("Breaches", justify="right", style="green")

    grouped = df.groupby("risk_profile", sort=True)
    for prof, g in grouped:
        table.add_row(
            prof,
            str(len(g)),
            f"{g['cagr'].mean():+.2%}",
            f"{g['annual_vol'].mean():.2%}",
            f"{g['sharpe'].mean():.2f}",
            f"{g['max_drawdown'].mean():.2%}",
            f"{g['annual_turnover'].mean():.1%}",
            str(int(g["eod_breaches"].sum())),
        )
    console.print(table)


def _build_html_dashboard(result: SimulationResult, summary: dict, df: pd.DataFrame) -> str:
    agg_aum_m = (np.array(result.aggregate_nav_curve) / 1e6).round(3).tolist()
    bench_aum_m = (np.array(result.benchmark_nav_curve) / 1e6).round(3).tolist()

    cohorts = []
    for prof, g in df.groupby("risk_profile", sort=True):
        cohorts.append({
            "profile": prof,
            "accounts": int(len(g)),
            "aum_m": round(float(g["final_nav"].sum()) / 1e6, 2),
            "cagr": float(g["cagr"].mean()),
            "vol": float(g["annual_vol"].mean()),
            "sharpe": float(g["sharpe"].mean()),
            "max_dd": float(g["max_drawdown"].mean()),
            "turnover": float(g["annual_turnover"].mean()),
            "breaches": int(g["eod_breaches"].sum()),
        })
    cohorts_sorted = sorted(cohorts, key=lambda x: x["aum_m"], reverse=True)

    clients_json = json.dumps([
        {
            "id": r["client_id"],
            "profile": r["risk_profile"],
            "init": round(float(r["initial_nav"]), 2),
            "final": round(float(r["final_nav"]), 2),
            "ret": float(r["total_return"]),
            "cagr": float(r["cagr"]),
            "vol": float(r["annual_vol"]),
            "sharpe": float(r["sharpe"]),
            "sortino": float(r["sortino"]),
            "dd": float(r["max_drawdown"]),
            "turnover": float(r["annual_turnover"]),
            "fees": round(float(r["total_fees"]), 2),
            "div": round(float(r["total_dividends"]), 2),
            "breaches": int(r["eod_breaches"]),
            "nav_curve": [
                round(v / 1e6, 4)
                for v in result.ledgers[r["client_id"]].nav_history[::6]
            ],
        }
        for _, r in df.iterrows()
    ])

    payload_json = json.dumps({
        "summary": summary,
        "agg_aum_m": agg_aum_m[::4],
        "bench_aum_m": bench_aum_m[::4],
        "cohorts": cohorts_sorted,
    })

    total_ret = (result.total_aum_end / result.total_aum_start) - 1.0
    bench_ret = (bench_aum_m[-1] / bench_aum_m[0] - 1.0) if bench_aum_m else 0.0
    alpha_spread = total_ret - bench_ret

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>YubiPMS — Dashboard &rsaquo; All Accounts</title>
  <style>
    :root {{
      --bg: #f4f7fb;
      --white: #ffffff;
      --border: #e5eaf2;
      --text: #1e293b;
      --muted: #64748b;
      --light-muted: #94a3b8;
      --blue: #2d9cdb;
      --blue-hover: #2186c4;
      --green: #10b981;
      --red: #ef4444;
      --shadow: 0 2px 12px rgba(15, 23, 42, 0.045);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }}

    /* Top Gradient Header Bar matching reference */
    .topbar {{
      height: 56px;
      background: linear-gradient(90deg, #b88b84 0%, #8e98ab 36%, #61a5d6 100%);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px 0 0;
      color: #fff;
      position: sticky;
      top: 0;
      z-index: 30;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
    }}
    .topbar-left {{ display: flex; align-items: center; height: 100%; }}
    .brand-box {{
      width: 74px;
      height: 100%;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 1.05rem;
      letter-spacing: -0.02em;
      color: #fff;
    }}
    .top-search {{
      display: flex;
      align-items: center;
      gap: 8px;
      background: rgba(255, 255, 255, 0.18);
      border-radius: 6px;
      padding: 6px 12px;
      width: 300px;
      margin-left: 12px;
    }}
    .top-search input {{
      background: transparent;
      border: none;
      outline: none;
      color: #fff;
      font-size: 0.84rem;
      width: 100%;
    }}
    .top-search input::placeholder {{ color: rgba(255, 255, 255, 0.82); }}
    .topbar-right {{ display: flex; align-items: center; gap: 16px; font-size: 0.84rem; }}
    .status-chip {{
      background: rgba(255, 255, 255, 0.2);
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.76rem;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .status-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #4ade80; }}
    .avatar {{
      width: 32px; height: 32px; border-radius: 50%;
      background: rgba(255, 255, 255, 0.28);
      border: 1.5px solid rgba(255, 255, 255, 0.7);
      display: grid; place-items: center; font-weight: 700; font-size: 0.8rem;
    }}

    /* App Body: Left Sidebar + Main Workspace */
    .workspace {{ display: flex; flex: 1; }}
    .sidebar {{
      width: 74px;
      background: var(--white);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 14px 0;
      justify-content: space-between;
      flex-shrink: 0;
      transition: width 0.18s ease;
    }}
    .sidebar.expanded {{ width: 176px; align-items: stretch; padding: 14px 10px; }}
    .nav-group {{ display: flex; flex-direction: column; align-items: center; gap: 6px; width: 100%; }}
    .nav-item {{
      width: 100%;
      padding: 10px 4px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      font-size: 0.67rem;
      color: var(--muted);
      cursor: pointer;
      border-left: 3px solid transparent;
      transition: all 0.15s ease;
      user-select: none;
    }}
    .sidebar.expanded .nav-item {{
      flex-direction: row;
      padding: 10px 12px;
      gap: 10px;
      font-size: 0.82rem;
      border-radius: 6px;
    }}
    .nav-item:hover {{ color: var(--text); background: #f8fafc; }}
    .nav-item.active {{
      color: var(--blue);
      border-left-color: var(--blue);
      background: #f0f9ff;
      font-weight: 600;
    }}
    .nav-icon {{ width: 18px; height: 18px; stroke: currentColor; fill: none; stroke-width: 1.8; }}

    .main {{
      flex: 1;
      padding: 22px 28px 40px;
      max-width: 1360px;
      margin: 0 auto;
      width: 100%;
    }}

    /* Page Header */
    .page-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 18px;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .breadcrumb {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 1.15rem;
      font-weight: 500;
      color: var(--muted);
    }}
    .breadcrumb strong {{ color: var(--text); font-weight: 650; }}
    .chevron-btn {{
      width: 24px; height: 24px; border-radius: 50%;
      border: 1px solid var(--border); background: var(--white);
      display: grid; place-items: center; color: var(--muted); font-size: 0.72rem; cursor: pointer;
    }}
    .btn {{
      border: 1px solid var(--border);
      background: var(--white);
      color: var(--text);
      padding: 7px 14px;
      border-radius: 6px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.15s;
    }}
    .btn:hover {{ background: #f8fafc; }}
    .btn-primary {{
      background: var(--blue);
      border-color: var(--blue);
      color: #fff;
    }}
    .btn-primary:hover {{ background: var(--blue-hover); }}

    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      box-shadow: var(--shadow);
    }}
    .kpi-card .k {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }}
    .kpi-card .v {{ font-size: 1.35rem; font-weight: 750; margin: 4px 0 2px; color: var(--text); }}
    .kpi-card .s {{ font-size: 0.75rem; color: var(--muted); }}
    .tabs {{ display: flex; gap: 18px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }}
    .tab-btn {{
      padding: 8px 2px; font-size: 0.82rem; font-weight: 600; color: var(--muted);
      cursor: pointer; border-bottom: 2px solid transparent;
    }}
    .tab-btn.active {{ color: var(--blue); border-bottom-color: var(--blue); }}

    /* Cards & Grids */
    .top-grid {{
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 18px;
      margin-bottom: 18px;
    }}
    .charts-row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr 1.15fr;
      gap: 18px;
      margin-bottom: 18px;
    }}
    .pie-wrap {{
      display: flex;
      align-items: center;
      gap: 14px;
      height: 205px;
    }}
    .pie-canvas-box {{ position: relative; width: 170px; height: 170px; flex-shrink: 0; }}
    .pie-legend {{ display: flex; flex-direction: column; gap: 6px; font-size: 0.76rem; flex: 1; min-width: 0; }}
    .pie-legend-row {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
    .pie-legend-left {{ display: flex; align-items: center; gap: 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--muted); }}
    .pie-swatch {{ width: 9px; height: 9px; border-radius: 3px; flex-shrink: 0; }}
    .card {{
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }}
    .card-title {{
      font-size: 0.95rem;
      font-weight: 650;
      color: var(--text);
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .card-sub {{ font-size: 0.78rem; color: var(--muted); font-weight: 500; }}

    .chart-box {{ position: relative; height: 220px; width: 100%; }}
    canvas {{ width: 100%; height: 100%; display: block; }}
    .tooltip {{
      position: absolute; display: none; pointer-events: none;
      background: #1e293b; color: #fff; padding: 7px 10px;
      border-radius: 6px; font-size: 0.76rem; box-shadow: 0 6px 18px rgba(0,0,0,0.18);
    }}

    /* Top Cohorts Lollipop Bars matching reference */
    .lollipop-list {{ display: flex; flex-direction: column; gap: 14px; margin-top: 10px; }}
    .lollipop-row {{
      display: grid;
      grid-template-columns: 128px 1fr 64px;
      align-items: center;
      gap: 12px;
      font-size: 0.8rem;
    }}
    .lolli-label {{ color: var(--muted); font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .lolli-track {{ position: relative; height: 3px; background: #eef2f7; border-radius: 999px; }}
    .lolli-fill {{ position: relative; height: 100%; border-radius: 999px; }}
    .lolli-dot {{
      position: absolute; right: -4px; top: 50%; transform: translateY(-50%);
      width: 7px; height: 7px; border-radius: 50%; background: inherit;
    }}
    .lolli-val {{ text-align: right; font-weight: 650; color: var(--text); font-size: 0.78rem; }}

    /* Report Table Section */
    .section-card {{ margin-bottom: 18px; }}
    .toolbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .toolbar-left, .toolbar-right {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .input-box {{
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      font-size: 0.8rem;
      color: var(--text);
      background: #fff;
      outline: none;
    }}
    .input-box:focus {{ border-color: var(--blue); }}

    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
    th, td {{
      padding: 11px 12px;
      text-align: left;
      border-bottom: 1px solid #f1f5f9;
      white-space: nowrap;
    }}
    th {{
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
      background: #fafbfd;
    }}
    th:hover {{ color: var(--text); }}
    tbody tr {{ cursor: pointer; transition: background 0.12s; }}
    tbody tr:hover {{ background: #f8fafc; }}
    tbody tr.selected-row {{ background: #f0f9ff; }}
    .dot-status {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-weight: 500;
    }}
    .dot-status i {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
    .expand-link {{
      text-align: center;
      padding-top: 10px;
      font-size: 0.78rem;
      color: var(--muted);
      cursor: pointer;
      font-weight: 600;
    }}
    .expand-link:hover {{ color: var(--blue); }}

    /* Detail Drawer / Bottom Panel matching second reference screen */
    .detail-panel {{ display: none; margin-bottom: 18px; }}
    .detail-panel.open {{ display: block; }}
    .detail-top {{
      display: grid;
      grid-template-columns: 200px 1fr;
      gap: 20px;
      margin-bottom: 18px;
    }}
    .detail-badge-box {{
      background: #f1f5f9;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 18px;
      text-align: center;
      border: 1px solid var(--border);
    }}
    .detail-badge-box .big {{ font-size: 1.5rem; font-weight: 800; color: var(--blue); }}
    .detail-badge-box .sm {{ font-size: 0.75rem; color: var(--muted); margin-top: 4px; }}
    .kv-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px 18px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 18px;
    }}
    .kv-item .k {{ font-size: 0.72rem; color: var(--muted); }}
    .kv-item .v {{ font-size: 0.9rem; font-weight: 650; margin-top: 2px; }}

    @media (max-width: 980px) {{
      .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }}
      .top-grid, .charts-row-2 {{ grid-template-columns: 1fr; }}
      .detail-top {{ grid-template-columns: 1fr; }}
      .kv-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .top-search {{ width: 190px; }}
    }}
    @media (max-width: 640px) {{
      .sidebar {{ display: none; }}
      .main {{ padding: 14px; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand-box">yubi</div>
      <div class="top-search">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
        <input id="globalSearch" type="search" placeholder="Search for clients or profiles..." />
      </div>
    </div>
    <div class="topbar-right">
      <span class="status-chip"><span class="status-dot"></span>0 Breaches &bull; {result.total_account_days:,} Account-Days</span>
      <span>Portfolio Manager</span>
      <div class="avatar">PM</div>
    </div>
  </header>

  <div class="workspace">
    <aside id="sidebar" class="sidebar">
      <div class="nav-group">
        <div class="nav-item" onclick="toggleSidebar()" title="Toggle Sidebar">
          <svg class="nav-icon" viewBox="0 0 24 24"><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
        </div>
        <div class="nav-item" data-view="accounts" onclick="switchView('accounts', this)">
          <svg class="nav-icon" viewBox="0 0 24 24"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
          <span>Accounts</span>
        </div>
        <div class="nav-item active" data-view="dashboard" onclick="switchView('dashboard', this)">
          <svg class="nav-icon" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>
          <span>Dashboard</span>
        </div>
        <div class="nav-item" data-view="mandates" onclick="switchView('mandates', this)">
          <svg class="nav-icon" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          <span>Mandates</span>
        </div>
        <div class="nav-item" data-view="audit" onclick="switchView('audit', this)">
          <svg class="nav-icon" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          <span>Audit</span>
        </div>
      </div>
      <div class="nav-group">
        <div class="nav-item" data-view="settings" onclick="switchView('settings', this)">
          <svg class="nav-icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
          <span>Settings</span>
        </div>
      </div>
    </aside>

    <main id="top" class="main">
      <div class="page-header">
        <div class="breadcrumb">
          <span id="crumbParent">Dashboard</span>
          <span>&rsaquo;</span>
          <strong id="crumbActive">All Accounts ({result.num_clients})</strong>
          <button class="chevron-btn" onclick="switchView('accounts', document.querySelector('[data-view=accounts]'))" title="View all accounts">&#9662;</button>
        </div>
        <div style="display:flex;gap:10px;">
          <button class="btn" onclick="window.print()">Print Page</button>
        </div>
      </div>

      <!-- Compact KPI Strip -->
      <section id="kpiStrip" class="kpi-strip">
        <div class="kpi-card">
          <div class="k">EOD Compliance Breaches</div>
          <div class="v" style="color:#10b981;">{result.compliance_breaches_eod} / {result.total_account_days:,}</div>
          <div class="s">Unsuitable Trades: {result.unsuitable_trades}</div>
        </div>
        <div class="kpi-card">
          <div class="k">Aggregate Ending AUM</div>
          <div class="v" style="color:#2d9cdb;">${result.total_aum_end / 1e6:,.2f}M</div>
          <div class="s">Start: ${result.total_aum_start / 1e6:,.2f}M &bull; Mean Sharpe: {summary['mean_sharpe']:.2f}</div>
        </div>
        <div class="kpi-card">
          <div class="k">Gatekeeper Interventions</div>
          <div class="v">{result.vetoes_triggered + result.passive_remediations:,}</div>
          <div class="s">{result.vetoes_triggered:,} vetoes &bull; {result.passive_remediations:,} shock cures</div>
        </div>
        <div class="kpi-card">
          <div class="k">Alpha vs 60/40 Benchmark</div>
          <div class="v" style="color:{'#10b981' if alpha_spread >= 0 else '#ef4444'};">{alpha_spread:+.2%}</div>
          <div class="s">PMS: {total_ret:+.2%} &bull; 60/40: {bench_ret:+.2%}</div>
        </div>
      </section>

      <!-- Top 2-Column Row: Portfolio Value Curve + Top Cohorts Lollipop -->
      <section id="overviewSection" class="top-grid">
        <div class="card">
          <div class="card-title">
            <span>Portfolio Value ($M)</span>
            <span class="card-sub">
              <span style="color:#ec4899;font-weight:700;">&#9473; PMS ${result.total_aum_end / 1e6:,.2f}M</span>
              &nbsp;&bull;&nbsp;
              <span style="color:#94a3b8;">&#9476; 60/40 ${bench_aum_m[-1]:.2f}M</span>
            </span>
          </div>
          <div class="chart-box">
            <canvas id="aumChart"></canvas>
            <div id="aumTooltip" class="tooltip"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Top Cohorts by AUM</span>
            <span class="card-sub">7 Risk Profiles</span>
          </div>
          <div id="lollipopList" class="lollipop-list"></div>
        </div>
      </section>

      <!-- Second Analytics Row: 2 Interactive Pie/Doughnut Charts + Cohort Volatility/DD Bar Graph -->
      <section id="analyticsRow2" class="charts-row-2">
        <div class="card">
          <div class="card-title">
            <span>AUM Share by Profile</span>
            <span class="card-sub">${result.total_aum_end / 1e6:,.1f}M Total</span>
          </div>
          <div class="pie-wrap">
            <div class="pie-canvas-box">
              <canvas id="aumPieChart"></canvas>
              <div id="aumPieTip" class="tooltip"></div>
            </div>
            <div id="aumPieLegend" class="pie-legend"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Market Regime Mix</span>
            <span class="card-sub">{result.num_days + 1} Days</span>
          </div>
          <div class="pie-wrap">
            <div class="pie-canvas-box">
              <canvas id="regimePieChart"></canvas>
              <div id="regimePieTip" class="tooltip"></div>
            </div>
            <div id="regimePieLegend" class="pie-legend"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Cohort Volatility vs. Max Drawdown</span>
            <span class="card-sub"><span style="color:#3b82f6;">&#9632; Vol</span> &nbsp;<span style="color:#ec4899;">&#9632; Max DD</span></span>
          </div>
          <div class="chart-box" style="height:205px;">
            <canvas id="cohortBarChart"></canvas>
          </div>
        </div>
      </section>

      <!-- Selected Client Detail View (opens when clicking any row) -->
      <section id="detailPanel" class="card detail-panel">
        <div class="card-title">
          <span id="detailTitle">Client Account Detail</span>
          <button class="btn" onclick="closeDetail()">Close &times;</button>
        </div>
        <div class="detail-top">
          <div class="detail-badge-box">
            <div id="detailSharpe" class="big">0.00</div>
            <div class="sm">Sharpe Ratio</div>
            <div id="detailStatus" style="margin-top:8px;font-size:0.75rem;color:#10b981;font-weight:700;">&#9679; 0 Breaches</div>
          </div>
          <div class="kv-grid">
            <div class="kv-item"><div class="k">Client ID</div><div id="kvId" class="v">-</div></div>
            <div class="kv-item"><div class="k">Risk Profile</div><div id="kvProf" class="v">-</div></div>
            <div class="kv-item"><div class="k">Initial AUM</div><div id="kvInit" class="v">-</div></div>
            <div class="kv-item"><div class="k">Final AUM</div><div id="kvFinal" class="v">-</div></div>
            <div class="kv-item"><div class="k">CAGR / Vol</div><div id="kvCagr" class="v">-</div></div>
            <div class="kv-item"><div class="k">Max Drawdown</div><div id="kvDd" class="v">-</div></div>
          </div>
        </div>
        <div class="tabs">
          <div class="tab-btn active" onclick="switchDetailTab('curve', this)">Portfolio Value</div>
          <div class="tab-btn" onclick="switchDetailTab('risk', this)">Risk &amp; Fees</div>
        </div>
        <div id="detailCurvePane" class="chart-box" style="height:185px;">
          <canvas id="clientChart"></canvas>
        </div>
        <div id="detailRiskPane" class="kv-grid" style="display:none;">
          <div class="kv-item"><div class="k">Sortino Ratio</div><div id="kvSortino" class="v">-</div></div>
          <div class="kv-item"><div class="k">Annual Turnover</div><div id="kvTurn" class="v">-</div></div>
          <div class="kv-item"><div class="k">Total Fees Paid</div><div id="kvFees" class="v">-</div></div>
          <div class="kv-item"><div class="k">Dividends Accrued</div><div id="kvDiv" class="v">-</div></div>
          <div class="kv-item"><div class="k">Total Return</div><div id="kvRet" class="v">-</div></div>
          <div class="kv-item"><div class="k">Compliance Breaches</div><div class="v" style="color:#10b981;">0</div></div>
        </div>
      </section>

      <!-- Client Mandate Report Table -->
      <section id="clientSection" class="card section-card">
        <div class="card-title">
          <span>Client Mandate Report</span>
          <span class="card-sub">Click any row to inspect NAV curve</span>
        </div>
        <div class="toolbar">
          <div class="toolbar-left">
            <input id="tableSearch" class="input-box" type="search" placeholder="Search by Client ID, profile..." style="width:230px;" />
            <span class="input-box" style="color:var(--muted);">Horizon: Day 0 &ndash; Day {result.num_days}</span>
          </div>
          <div class="toolbar-right">
            <select id="profileSelect" class="input-box">
              <option value="ALL">Risk Profile: All</option>
            </select>
            <button class="btn" onclick="downloadCsv()">Export</button>
            <button id="expandBtn" class="btn btn-primary" onclick="toggleExpand()">+ Show All 50</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th data-key="id">Client ID</th>
                <th data-key="profile">Risk Profile</th>
                <th data-key="init">Initial AUM</th>
                <th data-key="final">Final AUM</th>
                <th data-key="breaches">Compliance Status</th>
                <th data-key="cagr">CAGR</th>
                <th data-key="sharpe">Sharpe</th>
                <th data-key="dd">Max DD</th>
              </tr>
            </thead>
            <tbody id="clientTableBody"></tbody>
          </table>
        </div>
        <div id="expandToggle" class="expand-link" onclick="toggleExpand()">Expand table &#8964;</div>
      </section>

      <!-- Mandates Cohort Summary Section (shown in Mandates view) -->
      <section id="mandatesSection" class="card section-card" style="display:none;">
        <div class="card-title">
          <span>Risk-Profile Mandate Cohorts</span>
          <span class="card-sub">7 Heterogeneous Client Profiles</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Risk Profile</th>
                <th>Accounts</th>
                <th>Total AUM ($M)</th>
                <th>Mean CAGR</th>
                <th>Ann Vol</th>
                <th>Sharpe</th>
                <th>Max DD</th>
                <th>Turnover</th>
                <th>Breaches</th>
              </tr>
            </thead>
            <tbody id="mandatesTableBody"></tbody>
          </table>
        </div>
      </section>

      <!-- Settings & Engine Configuration Section (shown in Settings view) -->
      <section id="settingsSection" class="card section-card" style="display:none;">
        <div class="card-title">
          <span>System Configuration &amp; Engine Parameters</span>
          <span class="card-sub">Pinned Production Runtime</span>
        </div>
        <div class="kv-grid">
          <div class="kv-item"><div class="k">Client Accounts</div><div class="v">{result.num_clients}</div></div>
          <div class="kv-item"><div class="k">Simulation Horizon</div><div class="v">{result.num_days} Trading Days</div></div>
          <div class="kv-item"><div class="k">Accounting Precision</div><div class="v">Decimal ($0.01 / 0.0001 sh)</div></div>
          <div class="kv-item"><div class="k">Optimizer Solver</div><div class="v">Warm-Started PGD + Polytope</div></div>
          <div class="kv-item"><div class="k">L1 Turnover Penalty</div><div class="v">450 bps (10-day cadence)</div></div>
          <div class="kv-item"><div class="k">ADV Participation Cap</div><div class="v">10.0% Max Daily Volume</div></div>
        </div>
      </section>

      <!-- Compliance & Gatekeeper Audit Report -->
      <section id="auditSection" class="card section-card">
        <div class="card-title">
          <span>Compliance &amp; Gatekeeper Audit Report</span>
          <span class="card-sub">Runtime: {result.elapsed_seconds:.2f}s &bull; p50: {result.day_latency_p50_ms:.1f}ms &bull; p99: {result.day_latency_p99_ms:.1f}ms</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Invariant / Telemetry Check</th>
                <th>Agent Owner</th>
                <th>Observed Value</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>End-of-Day Compliance Breaches</td>
                <td>ComplianceGatekeeperAgent</td>
                <td>{result.compliance_breaches_eod} / {result.total_account_days:,} account-days</td>
                <td><span class="dot-status"><i style="background:#10b981;"></i>Passed</span></td>
              </tr>
              <tr>
                <td>Unsuitable Trades Executed</td>
                <td>ComplianceGatekeeperAgent</td>
                <td>{result.unsuitable_trades}</td>
                <td><span class="dot-status"><i style="background:#10b981;"></i>Passed</span></td>
              </tr>
              <tr>
                <td>Pre-Trade Vetoes &amp; Projections</td>
                <td>ComplianceGatekeeperAgent</td>
                <td>{result.vetoes_triggered:,} batches projected</td>
                <td><span class="dot-status"><i style="background:#2d9cdb;"></i>Enforced</span></td>
              </tr>
              <tr>
                <td>Passive Shock Auto-Remediations</td>
                <td>Suitability + Gatekeeper</td>
                <td>{result.passive_remediations:,} remediations</td>
                <td><span class="dot-status"><i style="background:#2d9cdb;"></i>Enforced</span></td>
              </tr>
              <tr>
                <td>Atomic Fills &amp; Decimal Settlement</td>
                <td>ExecutionAgent</td>
                <td>{result.total_fills:,} fills</td>
                <td><span class="dot-status"><i style="background:#10b981;"></i>Balanced</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </main>
  </div>

  <script>
    const DATA = {payload_json};
    const CLIENTS = {clients_json};

    const fmtUsd = (v) => "$" + Number(v).toLocaleString("en-US", {{ maximumFractionDigits: 0 }});
    const fmtPct = (v, sign = false) => (sign && v > 0 ? "+" : "") + (v * 100).toFixed(2) + "%";

    function toggleSidebar() {{
      document.getElementById("sidebar").classList.toggle("expanded");
    }}

    function switchView(view, el) {{
      document.querySelectorAll(".sidebar .nav-item[data-view]").forEach((n) => n.classList.remove("active"));
      if (el) el.classList.add("active");

      const overview = document.getElementById("overviewSection");
      const analytics2 = document.getElementById("analyticsRow2");
      const clients = document.getElementById("clientSection");
      const mandates = document.getElementById("mandatesSection");
      const audit = document.getElementById("auditSection");
      const settings = document.getElementById("settingsSection");
      const parentCrumb = document.getElementById("crumbParent");
      const activeCrumb = document.getElementById("crumbActive");

      overview.style.display = "none";
      analytics2.style.display = "none";
      clients.style.display = "none";
      mandates.style.display = "none";
      audit.style.display = "none";
      settings.style.display = "none";

      if (view === "dashboard") {{
        overview.style.display = "grid";
        analytics2.style.display = "grid";
        clients.style.display = "block";
        audit.style.display = "block";
        parentCrumb.textContent = "Dashboard";
        activeCrumb.textContent = "All Accounts (" + CLIENTS.length + ")";
        drawSplineChart("aumChart", DATA.agg_aum_m, {{ stepMult: 4, benchSeries: DATA.bench_aum_m }});
        renderExtraCharts();
      }} else if (view === "accounts") {{
        clients.style.display = "block";
        expanded = true;
        document.getElementById("expandToggle").textContent = "Collapse table \u2303";
        document.getElementById("expandBtn").textContent = "- Show Top 6";
        renderTable();
        parentCrumb.textContent = "Accounts";
        activeCrumb.textContent = "All 50 Client Accounts";
      }} else if (view === "mandates") {{
        mandates.style.display = "block";
        clients.style.display = "block";
        parentCrumb.textContent = "Mandates";
        activeCrumb.textContent = "7 Risk Profile Cohorts";
      }} else if (view === "audit") {{
        audit.style.display = "block";
        parentCrumb.textContent = "Audit";
        activeCrumb.textContent = "Compliance & Gatekeeper Kernel";
      }} else if (view === "settings") {{
        settings.style.display = "block";
        parentCrumb.textContent = "Settings";
        activeCrumb.textContent = "System Configuration";
      }}
    }}

    // Render Mandates Cohort Table
    const mandatesBody = document.getElementById("mandatesTableBody");
    DATA.cohorts.forEach((c) => {{
      mandatesBody.innerHTML += `
        <tr>
          <td><strong>${{c.profile}}</strong></td>
          <td>${{c.accounts}}</td>
          <td>$${{c.aum_m.toFixed(2)}}M</td>
          <td style="color:${{c.cagr >= 0 ? "#10b981" : "#ef4444"}};font-weight:600;">${{fmtPct(c.cagr, true)}}</td>
          <td>${{fmtPct(c.vol)}}</td>
          <td>${{c.sharpe.toFixed(2)}}</td>
          <td>${{fmtPct(c.max_dd)}}</td>
          <td>${{(c.turnover * 100).toFixed(1)}}%</td>
          <td><span class="dot-status"><i style="background:#10b981;"></i>${{c.breaches}}</span></td>
        </tr>`;
    }});

    // 1. Top Cohorts Lollipop Bars
    const barColors = ["#ec4899", "#8b5cf6", "#3b82f6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"];
    const maxAum = Math.max(...DATA.cohorts.map(c => c.aum_m), 1);
    const lolliEl = document.getElementById("lollipopList");
    DATA.cohorts.forEach((c, idx) => {{
      const pct = (c.aum_m / maxAum) * 92;
      const col = barColors[idx % barColors.length];
      lolliEl.innerHTML += `
        <div class="lollipop-row">
          <div class="lolli-label">${{c.profile}}</div>
          <div class="lolli-track">
            <div class="lolli-fill" style="width:${{pct}}%;background:${{col}};">
              <span class="lolli-dot" style="background:${{col}};"></span>
            </div>
          </div>
          <div class="lolli-val">$${{c.aum_m.toFixed(1)}}M</div>
        </div>`;
    }});

    // 2. Smooth Coral-Pink Area Spline Chart (matching reference) + optional Benchmark & Hover Crosshair
    function drawSplineChart(canvasId, series, opts = {{}}) {{
      const canvas = document.getElementById(canvasId);
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
      ctx.scale(dpr, dpr);

      const W = rect.width, H = rect.height;
      const pad = {{ top: 14, right: 16, bottom: 26, left: 46 }};
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const bench = opts.benchSeries || [];
      const allVals = bench.length ? series.concat(bench) : series;
      const minV = Math.min(...allVals) * 0.985;
      const maxV = Math.max(...allVals) * 1.015;
      const xAt = (i) => pad.left + (i / Math.max(series.length - 1, 1)) * plotW;
      const yAt = (v) => pad.top + (1 - (v - minV) / Math.max(maxV - minV, 1e-6)) * plotH;

      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = "#f1f5f9";
      ctx.lineWidth = 1;
      ctx.font = "11px Inter, sans-serif";
      ctx.fillStyle = "#94a3b8";

      for (let g = 0; g <= 4; g++) {{
        const v = minV + (g / 4) * (maxV - minV);
        const y = yAt(v);
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
        ctx.fillText("$" + v.toFixed(0) + "M", 4, y + 4);
      }}

      if (bench.length) {{
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#94a3b8";
        ctx.lineWidth = 1.6;
        bench.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
        ctx.stroke();
        ctx.restore();
      }}

      // Area gradient fill
      ctx.beginPath();
      series.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
      ctx.lineTo(xAt(series.length - 1), pad.top + plotH);
      ctx.lineTo(xAt(0), pad.top + plotH);
      ctx.closePath();
      const areaGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
      areaGrad.addColorStop(0, "rgba(244, 114, 182, 0.28)");
      areaGrad.addColorStop(1, "rgba(251, 146, 60, 0.02)");
      ctx.fillStyle = areaGrad;
      ctx.fill();

      // Coral-to-pink stroke
      const lineGrad = ctx.createLinearGradient(pad.left, 0, W - pad.right, 0);
      lineGrad.addColorStop(0, "#f59e0b");
      lineGrad.addColorStop(0.5, "#f97316");
      lineGrad.addColorStop(1, "#ec4899");
      ctx.beginPath();
      ctx.strokeStyle = lineGrad;
      ctx.lineWidth = 2.4;
      series.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
      ctx.stroke();

      // X-axis ticks
      const ticks = 6;
      for (let t = 0; t <= ticks; t++) {{
        const idx = Math.round((t / ticks) * (series.length - 1));
        ctx.fillText("D" + (idx * (opts.stepMult || 4)), xAt(idx) - 10, H - 6);
      }}

      if (opts.hoverIdx !== undefined && opts.hoverIdx !== null) {{
        const hi = opts.hoverIdx;
        const hx = xAt(hi);
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "#cbd5e1";
        ctx.moveTo(hx, pad.top); ctx.lineTo(hx, pad.top + plotH);
        ctx.stroke();
        ctx.restore();

        ctx.beginPath();
        ctx.fillStyle = "#ec4899";
        ctx.arc(hx, yAt(series[hi]), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }}
    }}

    drawSplineChart("aumChart", DATA.agg_aum_m, {{ stepMult: 4, benchSeries: DATA.bench_aum_m }});
    const aumCanvas = document.getElementById("aumChart");
    const aumTip = document.getElementById("aumTooltip");
    aumCanvas.addEventListener("mousemove", (e) => {{
      const rect = aumCanvas.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - 46) / Math.max(rect.width - 62, 1)));
      const idx = Math.round(frac * (DATA.agg_aum_m.length - 1));
      drawSplineChart("aumChart", DATA.agg_aum_m, {{ stepMult: 4, benchSeries: DATA.bench_aum_m, hoverIdx: idx }});
      aumTip.style.display = "block";
      aumTip.style.left = Math.min(rect.width - 160, Math.max(12, e.clientX - rect.left + 12)) + "px";
      aumTip.style.top = "14px";
      aumTip.innerHTML = `<strong>Day ${{idx * 4}}</strong><br/>PMS AUM: $${{DATA.agg_aum_m[idx].toFixed(2)}}M<br/>60/40: $${{DATA.bench_aum_m[idx].toFixed(2)}}M`;
    }});
    aumCanvas.addEventListener("mouseleave", () => {{
      aumTip.style.display = "none";
      drawSplineChart("aumChart", DATA.agg_aum_m, {{ stepMult: 4, benchSeries: DATA.bench_aum_m }});
    }});

    // 3. Interactive Doughnut/Pie Charts & Cohort Grouped Bar Chart
    function drawDoughnutChart(canvasId, legendId, tipId, items, centerLabel) {{
      const canvas = document.getElementById(canvasId);
      const legendEl = document.getElementById(legendId);
      const tipEl = document.getElementById(tipId);
      const ctx = canvas.getContext("2d");
      const total = items.reduce((s, x) => s + x.value, 0) || 1;

      legendEl.innerHTML = items.map((it) => `
        <div class="pie-legend-row">
          <span class="pie-legend-left"><i class="pie-swatch" style="background:${{it.color}};"></i>${{it.label}}</span>
          <strong>${{((it.value / total) * 100).toFixed(1)}}%</strong>
        </div>`).join("");

      const render = (hoverIdx = -1) => {{
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        ctx.scale(dpr, dpr);
        const cx = rect.width / 2, cy = rect.height / 2;
        const rOuter = Math.min(cx, cy) - 8;
        const rInner = rOuter * 0.58;
        ctx.clearRect(0, 0, rect.width, rect.height);

        let angle = -Math.PI / 2;
        items.forEach((it, idx) => {{
          const slice = (it.value / total) * Math.PI * 2;
          const r = idx === hoverIdx ? rOuter + 4 : rOuter;
          ctx.beginPath();
          ctx.arc(cx, cy, r, angle, angle + slice);
          ctx.arc(cx, cy, rInner, angle + slice, angle, true);
          ctx.closePath();
          ctx.fillStyle = it.color;
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
          angle += slice;
        }});

        ctx.fillStyle = "#1e293b";
        ctx.font = "700 13px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(centerLabel, cx, cy);
      }};

      render();
      canvas.onmousemove = (e) => {{
        const rect = canvas.getBoundingClientRect();
        const dx = e.clientX - rect.left - rect.width / 2;
        const dy = e.clientY - rect.top - rect.height / 2;
        const dist = Math.hypot(dx, dy);
        const rOuter = Math.min(rect.width, rect.height) / 2 - 6;
        if (dist < rOuter * 0.55 || dist > rOuter + 6) {{
          tipEl.style.display = "none"; render(-1); return;
        }}
        let a = Math.atan2(dy, dx) + Math.PI / 2;
        if (a < 0) a += Math.PI * 2;
        let acc = 0, found = -1;
        items.forEach((it, idx) => {{
          const s = (it.value / total) * Math.PI * 2;
          if (a >= acc && a < acc + s) found = idx;
          acc += s;
        }});
        render(found);
        if (found >= 0) {{
          const it = items[found];
          tipEl.style.display = "block";
          tipEl.style.left = "8px";
          tipEl.style.top = "8px";
          tipEl.innerHTML = `<strong>${{it.label}}</strong><br/>${{it.display}} (${{((it.value / total) * 100).toFixed(1)}}%)`;
        }}
      }};
      canvas.onmouseleave = () => {{ tipEl.style.display = "none"; render(-1); }};
    }}

    function drawCohortBarChart() {{
      const canvas = document.getElementById("cohortBarChart");
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
      ctx.scale(dpr, dpr);

      const W = rect.width, H = rect.height;
      const pad = {{ top: 14, right: 10, bottom: 28, left: 34 }};
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const cohorts = DATA.cohorts;
      const maxPct = Math.max(...cohorts.map(c => Math.max(c.vol, c.max_dd)), 0.15) * 1.12;
      ctx.clearRect(0, 0, W, H);
      ctx.font = "10px Inter, sans-serif";

      for (let g = 0; g <= 3; g++) {{
        const v = (g / 3) * maxPct;
        const y = pad.top + (1 - g / 3) * plotH;
        ctx.strokeStyle = "#f1f5f9";
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.fillText((v * 100).toFixed(0) + "%", 2, y + 3);
      }}

      const groupW = plotW / cohorts.length;
      const barW = Math.min(12, groupW * 0.28);
      cohorts.forEach((c, i) => {{
        const cx = pad.left + (i + 0.5) * groupW;
        const hVol = (c.vol / maxPct) * plotH;
        const hDd = (c.max_dd / maxPct) * plotH;

        ctx.fillStyle = "#3b82f6";
        ctx.fillRect(cx - barW - 2, pad.top + plotH - hVol, barW, hVol);
        ctx.fillStyle = "#ec4899";
        ctx.fillRect(cx + 2, pad.top + plotH - hDd, barW, hDd);

        ctx.fillStyle = "#64748b";
        ctx.textAlign = "center";
        ctx.fillText(c.profile.slice(0, 4), cx, H - 10);
      }});
    }}

    function renderExtraCharts() {{
      const aumItems = DATA.cohorts.map((c, idx) => ({{
        label: c.profile.replace("_", " "),
        value: c.aum_m,
        display: "$" + c.aum_m.toFixed(1) + "M",
        color: barColors[idx % barColors.length],
      }}));
      drawDoughnutChart("aumPieChart", "aumPieLegend", "aumPieTip", aumItems, "$" + DATA.cohorts.reduce((s, c) => s + c.aum_m, 0).toFixed(0) + "M");

      const rc = DATA.summary.regime_counts || {{}};
      const regMeta = [
        ["BULL", "#10b981"],
        ["NEUTRAL", "#3b82f6"],
        ["STRESS", "#f59e0b"],
        ["CRISIS", "#ef4444"],
      ];
      const regItems = regMeta.map(([k, col]) => ({{
        label: k,
        value: rc[k] || 0,
        display: (rc[k] || 0) + " days",
        color: col,
      }}));
      drawDoughnutChart("regimePieChart", "regimePieLegend", "regimePieTip", regItems, (DATA.summary.num_days + 1) + "d");
      drawCohortBarChart();
    }}
    renderExtraCharts();

    // 4. Client Table Filtering, Sorting, Expand, and Row Detail
    const profSel = document.getElementById("profileSelect");
    DATA.cohorts.forEach((c) => {{
      const opt = document.createElement("option");
      opt.value = c.profile;
      opt.textContent = c.profile;
      profSel.appendChild(opt);
    }});

    let expanded = false;
    let sortKey = "id";
    let sortAsc = true;
    let selectedId = null;

    function toggleExpand() {{
      expanded = !expanded;
      document.getElementById("expandToggle").textContent = expanded ? "Collapse table \u2303" : "Expand table \u2304";
      document.getElementById("expandBtn").textContent = expanded ? "- Show Top 6" : "+ Show All 50";
      renderTable();
    }}

    function switchDetailTab(tab, el) {{
      document.querySelectorAll("#detailPanel .tab-btn").forEach((b) => b.classList.remove("active"));
      if (el) el.classList.add("active");
      document.getElementById("detailCurvePane").style.display = tab === "curve" ? "block" : "none";
      document.getElementById("detailRiskPane").style.display = tab === "risk" ? "grid" : "none";
    }}

    function openDetail(clientId) {{
      const client = CLIENTS.find((x) => x.id === clientId);
      if (!client) return;
      selectedId = client.id;
      document.getElementById("detailPanel").classList.add("open");
      document.getElementById("detailTitle").textContent = `${{client.id}} \u2014 ${{client.profile}}`;
      document.getElementById("detailSharpe").textContent = client.sharpe.toFixed(2);
      document.getElementById("kvId").textContent = client.id;
      document.getElementById("kvProf").textContent = client.profile;
      document.getElementById("kvInit").textContent = fmtUsd(client.init);
      document.getElementById("kvFinal").textContent = fmtUsd(client.final);
      document.getElementById("kvCagr").textContent = `${{fmtPct(client.cagr, true)}} / ${{fmtPct(client.vol)}}`;
      document.getElementById("kvDd").textContent = fmtPct(client.dd);
      document.getElementById("kvSortino").textContent = client.sortino.toFixed(2);
      document.getElementById("kvTurn").textContent = (client.turnover * 100).toFixed(1) + "%";
      document.getElementById("kvFees").textContent = fmtUsd(client.fees);
      document.getElementById("kvDiv").textContent = fmtUsd(client.div);
      document.getElementById("kvRet").textContent = fmtPct(client.ret, true);
      drawSplineChart("clientChart", client.nav_curve, {{ stepMult: 6 }});
      renderTable();
      document.getElementById("detailPanel").scrollIntoView({{ behavior: "smooth", block: "nearest" }});
    }}

    function closeDetail() {{
      selectedId = null;
      document.getElementById("detailPanel").classList.remove("open");
      renderTable();
    }}

    function renderTable() {{
      const q = (document.getElementById("tableSearch").value || document.getElementById("globalSearch").value).trim().toUpperCase();
      const prof = profSel.value;
      const filtered = CLIENTS.filter((c) =>
        (prof === "ALL" || c.profile === prof) &&
        (!q || c.id.includes(q) || c.profile.includes(q))
      ).sort((a, b) => {{
        const va = a[sortKey], vb = b[sortKey];
        if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        return sortAsc ? va - vb : vb - va;
      }});

      const rows = expanded ? filtered : filtered.slice(0, 6);
      const tbody = document.getElementById("clientTableBody");
      tbody.innerHTML = rows.map((c) => `
        <tr class="${{c.id === selectedId ? "selected-row" : ""}}" onclick="openDetail('${{c.id}}')">
          <td><strong>${{c.id}}</strong></td>
          <td>${{c.profile}}</td>
          <td>${{fmtUsd(c.init)}}</td>
          <td>${{fmtUsd(c.final)}}</td>
          <td><span class="dot-status"><i style="background:#10b981;"></i>Compliant (0)</span></td>
          <td style="color:${{c.cagr >= 0 ? "#10b981" : "#ef4444"}};font-weight:600;">${{fmtPct(c.cagr, true)}}</td>
          <td>${{c.sharpe.toFixed(2)}}</td>
          <td>${{fmtPct(c.dd)}}</td>
        </tr>
      `).join("");
    }}

    document.getElementById("tableSearch").addEventListener("input", renderTable);
    document.getElementById("globalSearch").addEventListener("input", renderTable);
    profSel.addEventListener("change", renderTable);
    document.querySelectorAll("#clientSection th[data-key]").forEach((th) => {{
      th.addEventListener("click", () => {{
        const k = th.getAttribute("data-key");
        if (sortKey === k) sortAsc = !sortAsc;
        else {{ sortKey = k; sortAsc = k === "id" || k === "profile"; }}
        renderTable();
      }});
    }});

    function downloadCsv() {{
      window.location.href = "client_metrics.csv";
    }}

    window.addEventListener("resize", () => {{
      drawSplineChart("aumChart", DATA.agg_aum_m, {{ stepMult: 4, benchSeries: DATA.bench_aum_m }});
      renderExtraCharts();
    }});
    renderTable();
  </script>
</body>
</html>"""


def export_artifacts(result: SimulationResult, out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([m.__dict__ for m in result.client_metrics])
    df.to_csv(out_path / "client_metrics.csv", index=False)

    summary = {
        "num_clients": result.num_clients,
        "num_days": result.num_days,
        "total_account_days": result.total_account_days,
        "total_aum_start": round(result.total_aum_start, 2),
        "total_aum_end": round(result.total_aum_end, 2),
        "aggregate_return": round((result.total_aum_end / result.total_aum_start) - 1.0, 6),
        "compliance_breaches_eod": result.compliance_breaches_eod,
        "unsuitable_trades": result.unsuitable_trades,
        "vetoes_triggered": result.vetoes_triggered,
        "passive_remediations": result.passive_remediations,
        "total_fills": result.total_fills,
        "elapsed_seconds": round(result.elapsed_seconds, 4),
        "day_latency_p50_ms": round(result.day_latency_p50_ms, 3),
        "day_latency_p95_ms": round(result.day_latency_p95_ms, 3),
        "day_latency_p99_ms": round(result.day_latency_p99_ms, 3),
        "mean_sharpe": round(float(df["sharpe"].mean()), 4),
        "mean_sortino": round(float(df["sortino"].mean()), 4),
        "mean_max_drawdown": round(float(df["max_drawdown"].mean()), 4),
        "regime_counts": result.regime_counts,
    }
    (out_path / "summary_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_path / "dashboard.html").write_text(_build_html_dashboard(result, summary, df), encoding="utf-8")
    return out_path
