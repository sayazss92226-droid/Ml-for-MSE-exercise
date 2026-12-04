"""MD trajectory post-processing: periodic unwrapping, RDF, MSD/diffusion fit, and plots."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import Atoms
from ase.geometry.rdf import get_rdf
from ase.io import read as ase_read

from mse_ml.config import resolve_project_path


def unwrap_trajectory(frames: list[Atoms], remove_com_drift: bool = True) -> np.ndarray:
    """Unwrap periodic atomic positions across cell boundaries and optionally subtract COM drift."""
    if not frames:
        raise ValueError("Cannot unwrap an empty trajectory.")

    scaled = np.stack([f.get_scaled_positions(wrap=False) for f in frames], axis=0)
    cells = np.stack([f.cell.array for f in frames], axis=0)

    if len(frames) == 1:
        r_unwrap = np.einsum("tni,tij->tnj", scaled, cells)
    else:
        d_frac = np.diff(scaled, axis=0)
        d_frac -= np.round(d_frac)
        unwrapped_frac = np.concatenate(
            [scaled[0:1], scaled[0:1] + np.cumsum(d_frac, axis=0)],
            axis=0,
        )
        r_unwrap = np.einsum("tni,tij->tnj", unwrapped_frac, cells)

    if remove_com_drift:
        masses = frames[0].get_masses()[:, None]
        total_mass = float(np.sum(masses))
        if total_mass > 0.0:
            com = np.sum(r_unwrap * masses[None, :, :], axis=1) / total_mass
            r_unwrap = r_unwrap - (com - com[0:1])[:, None, :]

    return r_unwrap


def compute_msd_and_diffusion(
    frames: list[Atoms],
    dt_ps: float,
    species: str | None = None,
    equilibration_ps: float = 1.0,
    max_lag_frac: float = 0.5,
    fit_start_frac: float = 0.2,
    fit_end_frac: float = 0.8,
    remove_com_drift: bool = True,
) -> dict[str, Any]:
    """Compute time-averaged MSD on unwrapped coordinates and fit 3D Einstein diffusivity."""
    if len(frames) < 4:
        raise ValueError("Need at least 4 frames to compute MSD.")
    if dt_ps <= 0.0:
        raise ValueError(f"dt_ps must be positive, got {dt_ps}.")

    r_unwrap = unwrap_trajectory(frames, remove_com_drift=remove_com_drift)
    n_frames = len(frames)
    start_idx = min(max(0, int(round(equilibration_ps / dt_ps))), max(0, n_frames - 10))
    r_prod = r_unwrap[start_idx:]

    symbols = frames[0].get_chemical_symbols()
    if species:
        sel_idx = [i for i, sym in enumerate(symbols) if sym == species]
        species_used = species if sel_idx else "all"
        if not sel_idx:
            sel_idx = list(range(len(symbols)))
    else:
        sel_idx = list(range(len(symbols)))
        species_used = "all"

    r_sel = r_prod[:, sel_idx, :]
    n_prod = len(r_sel)
    max_lag = max(2, min(n_prod - 2, int(n_prod * float(max_lag_frac))))

    msd = np.zeros(max_lag + 1, dtype=float)
    for lag in range(1, max_lag + 1):
        disp = r_sel[lag:] - r_sel[:-lag]
        msd[lag] = float(np.mean(np.sum(disp**2, axis=-1)))

    lag_times = np.arange(max_lag + 1, dtype=float) * float(dt_ps)
    i0 = max(1, int(np.floor(max_lag * float(fit_start_frac))))
    i1 = min(max_lag, max(i0 + 1, int(np.ceil(max_lag * float(fit_end_frac)))))

    t_fit = lag_times[i0 : i1 + 1]
    y_fit = msd[i0 : i1 + 1]
    slope, intercept = np.polyfit(t_fit, y_fit, 1)
    y_pred = slope * t_fit + intercept
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # 3D Einstein relation: MSD(t) = 6 * D * t; 1 A^2/ps = 1e-4 cm^2/s
    d_raw = float(slope / 6.0 * 1e-4)
    d_clamped = float(max(0.0, d_raw))

    return {
        "lag_times_ps": lag_times,
        "msd_ang2": msd,
        "fit_t_start_ps": float(lag_times[i0]),
        "fit_t_end_ps": float(lag_times[i1]),
        "slope_ang2_per_ps": float(slope),
        "intercept_ang2": float(intercept),
        "D_cm2_s": d_clamped,
        "D_raw_cm2_s": d_raw,
        "r2": float(r2),
        "max_msd_ang2": float(np.max(msd)),
        "n_selected_atoms": len(sel_idx),
        "species_used": species_used,
        "n_prod_frames": int(n_prod),
    }


def compute_rdf(
    frames: list[Atoms],
    dt_ps: float,
    rmax: float = 5.0,
    nbins: int = 150,
    equilibration_ps: float = 1.0,
) -> dict[str, Any]:
    """Compute averaged radial distribution function g(r) over production frames."""
    if not frames:
        raise ValueError("Cannot compute RDF on an empty trajectory.")

    n_frames = len(frames)
    start_idx = min(max(0, int(round(equilibration_ps / dt_ps))), max(0, n_frames - 5))
    prod_frames = frames[start_idx:]

    cell = prod_frames[0].cell.array
    vol = float(abs(np.linalg.det(cell)))
    areas = (
        float(np.linalg.norm(np.cross(cell[1], cell[2]))),
        float(np.linalg.norm(np.cross(cell[2], cell[0]))),
        float(np.linalg.norm(np.cross(cell[0], cell[1]))),
    )
    min_width = min(vol / area for area in areas)
    effective_rmax = min(float(rmax), 0.49 * min_width)

    g_r, r = get_rdf(prod_frames, rmax=effective_rmax, nbins=int(nbins))
    mask = r > 1.0
    if np.any(mask):
        r_masked = r[mask]
        g_masked = g_r[mask]
        peak_idx = int(np.argmax(g_masked))
        first_peak_r = float(r_masked[peak_idx])
        first_peak_g = float(g_masked[peak_idx])
    else:
        first_peak_r = float(r[int(np.argmax(g_r))])
        first_peak_g = float(np.max(g_r))

    return {
        "r_ang": np.asarray(r, dtype=float),
        "g_r": np.asarray(g_r, dtype=float),
        "first_peak_r_ang": first_peak_r,
        "first_peak_g": first_peak_g,
        "effective_rmax_ang": float(effective_rmax),
    }


def plot_stage3_md_analysis(
    nve_thermo_df: pd.DataFrame | None,
    nve_metrics: dict[str, Any] | None,
    nvt_results: list[dict[str, Any]],
    fig_dir: str | Path,
    equilibration_ps: float = 1.0,
) -> dict[str, str]:
    """Generate publication-style NVE conservation, NVT convergence, and RDF/MSD comparison figures."""
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    if nve_thermo_df is not None and not nve_thermo_df.empty:
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.2), sharex=True, dpi=180)
        t = nve_thermo_df["time_ps"].to_numpy()
        de_tot = (nve_thermo_df["e_tot_per_atom_eV"] - nve_thermo_df["e_tot_per_atom_eV"].iloc[0]) * 1e3
        de_pot = (nve_thermo_df["e_pot_per_atom_eV"] - nve_thermo_df["e_pot_per_atom_eV"].iloc[0]) * 1e3
        de_kin = (nve_thermo_df["e_kin_per_atom_eV"] - nve_thermo_df["e_kin_per_atom_eV"].iloc[0]) * 1e3

        axes[0].plot(t, de_pot, label=r"$\Delta E_p / N$", color="#1f77b4", alpha=0.85, linewidth=1.4)
        axes[0].plot(t, de_kin, label=r"$\Delta E_k / N$", color="#ff7f0e", alpha=0.85, linewidth=1.4)
        axes[0].plot(t, de_tot, label=r"$\Delta E_{\mathrm{tot}} / N$", color="#111111", linewidth=2.0)
        axes[0].axhline(0.0, color="#888888", linestyle="--", linewidth=0.8)
        axes[0].set_ylabel("Energy Shift (meV/atom)")
        axes[0].set_title("NVE Energy Conservation Check")
        axes[0].legend(loc="best", frameon=True)
        axes[0].grid(alpha=0.25)

        if nve_metrics:
            info_text = (
                f"Drift: {nve_metrics.get('drift_meV_per_atom_ps', 0.0):+.4f} meV/atom/ps\n"
                f"Std($E_{{tot}}$): {nve_metrics.get('std_etot_meV_per_atom', 0.0):.4f} meV/atom\n"
                f"Std($E_{{tot}}$)/Std($E_p$): {nve_metrics.get('energy_fluct_ratio', 0.0):.4f}"
            )
            axes[0].text(
                0.02,
                0.96,
                info_text,
                transform=axes[0].transAxes,
                va="top",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
            )

        temp = nve_thermo_df["temperature_K"].to_numpy()
        mean_t = float(np.mean(temp[len(temp) // 2 :]))
        axes[1].plot(t, temp, color="#2ca02c", linewidth=1.3, label="$T(t)$")
        axes[1].axhline(mean_t, color="#d62728", linestyle="--", linewidth=1.2, label=f"2nd-half mean = {mean_t:.1f} K")
        axes[1].set_xlabel("Time (ps)")
        axes[1].set_ylabel("Temperature (K)")
        axes[1].legend(loc="best", frameon=True)
        axes[1].grid(alpha=0.25)

        fig.tight_layout()
        nve_fig = out_dir / "nve_conservation.png"
        fig.savefig(nve_fig, dpi=180)
        plt.close(fig)
        saved["nve_conservation"] = str(nve_fig)

    if nvt_results:
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

        fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, dpi=180)
        for idx, item in enumerate(nvt_results):
            c = colors[idx % len(colors)]
            df_t = item["thermo_df"]
            t_target = float(item["target_temperature_K"])
            t_arr = df_t["time_ps"].to_numpy()
            de_p = (df_t["e_pot_per_atom_eV"] - df_t["e_pot_per_atom_eV"].iloc[0]) * 1e3

            axes[0].plot(t_arr, df_t["temperature_K"], color=c, alpha=0.85, linewidth=1.2, label=f"NVT {t_target:.0f} K")
            axes[0].axhline(t_target, color=c, linestyle="--", linewidth=1.0, alpha=0.7)
            axes[1].plot(t_arr, de_p, color=c, alpha=0.9, linewidth=1.3, label=f"NVT {t_target:.0f} K")

        for ax in axes:
            ax.axvspan(0.0, float(equilibration_ps), color="#dddddd", alpha=0.45, label="Equilibration" if ax is axes[0] else None)
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Temperature (K)")
        axes[0].set_title("NVT Temperature & Potential Energy Convergence")
        axes[0].legend(loc="best", frameon=True)
        axes[1].set_xlabel("Time (ps)")
        axes[1].set_ylabel("$\\Delta E_p / N$ (meV/atom)")
        axes[1].legend(loc="best", frameon=True)

        fig.tight_layout()
        conv_fig = out_dir / "nvt_thermo_convergence.png"
        fig.savefig(conv_fig, dpi=180)
        plt.close(fig)
        saved["nvt_thermo_convergence"] = str(conv_fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
        for idx, item in enumerate(nvt_results):
            c = colors[idx % len(colors)]
            t_target = float(item["target_temperature_K"])
            rdf = item["rdf"]
            msd = item["msd"]

            axes[0].plot(
                rdf["r_ang"],
                rdf["g_r"],
                color=c,
                linewidth=1.6,
                label=f"{t_target:.0f} K (peak g={rdf['first_peak_g']:.2f})",
            )

            lag_t = msd["lag_times_ps"]
            msd_y = msd["msd_ang2"]
            axes[1].plot(
                lag_t,
                msd_y,
                color=c,
                linewidth=1.8,
                label=f"{t_target:.0f} K ($D={msd['D_cm2_s']:.2e}\\ \\mathrm{{cm^2/s}}$)",
            )
            fit_mask = (lag_t >= msd["fit_t_start_ps"]) & (lag_t <= msd["fit_t_end_ps"])
            if np.any(fit_mask):
                t_seg = lag_t[fit_mask]
                y_seg = msd["slope_ang2_per_ps"] * t_seg + msd["intercept_ang2"]
                axes[1].plot(t_seg, y_seg, color=c, linestyle="--", linewidth=1.2, alpha=0.85)

        axes[0].set_xlabel("Pair Distance $r$ (Å)")
        axes[0].set_ylabel("Radial Distribution Function $g(r)$")
        axes[0].set_title("Total RDF Broadening with Temperature")
        axes[0].legend(loc="best", frameon=True)
        axes[0].grid(alpha=0.25)

        species_label = nvt_results[0]["msd"]["species_used"]
        axes[1].set_xlabel("Lag Time $\\Delta t$ (ps)")
        axes[1].set_ylabel(f"Unwrapped MSD ({species_label}) (Å$^2$)")
        axes[1].set_title(f"Unwrapped {species_label} MSD & Einstein Diffusivity Fit")
        axes[1].legend(loc="best", frameon=True)
        axes[1].grid(alpha=0.25)

        fig.tight_layout()
        rdf_msd_fig = out_dir / "nvt_rdf_msd.png"
        fig.savefig(rdf_msd_fig, dpi=180)
        plt.close(fig)
        saved["nvt_rdf_msd"] = str(rdf_msd_fig)

    return saved


def _infer_dt_ps(thermo_df: pd.DataFrame, default_dt_ps: float = 0.01) -> float:
    if len(thermo_df) >= 2 and "time_ps" in thermo_df.columns:
        dt = float(thermo_df["time_ps"].iloc[1] - thermo_df["time_ps"].iloc[0])
        if dt > 0:
            return dt
    return float(default_dt_ps)


def analyze_stage3_md(
    cfg: dict[str, Any],
    md_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Post-process Stage 3.2 NVE/NVT trajectories into RDF, unwrapped MSD/D, and PNG figures."""
    md_cfg = cfg["md"]
    analysis_cfg = cfg.get("analysis", {})
    out_dir = (
        resolve_project_path(md_dir)
        if md_dir is not None
        else resolve_project_path(md_cfg.get("output_dir", "outputs/stage3/md"))
    )

    summary_path = out_dir / "md_summary.json"
    md_summary: dict[str, Any] = {}
    if summary_path.exists():
        md_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    nve_thermo_df: pd.DataFrame | None = None
    nve_metrics: dict[str, Any] | None = md_summary.get("nve")
    if nve_metrics and nve_metrics.get("thermo_csv_path") and Path(nve_metrics["thermo_csv_path"]).exists():
        nve_thermo_df = pd.read_csv(nve_metrics["thermo_csv_path"])
    else:
        nve_csvs = sorted(out_dir.glob("*_nve*_thermo.csv"))
        if nve_csvs:
            nve_thermo_df = pd.read_csv(nve_csvs[0])

    nvt_entries: list[dict[str, Any]] = md_summary.get("nvt_runs", [])
    if not nvt_entries:
        for extxyz_path in sorted(out_dir.glob("*_nvt_*.extxyz")):
            stem = extxyz_path.stem
            csv_path = out_dir / f"{stem}_thermo.csv"
            m = re.search(r"_(\d+)K$", stem)
            target_t = float(m.group(1)) if m else 300.0
            if csv_path.exists():
                nvt_entries.append(
                    {
                        "name": stem,
                        "target_temperature_K": target_t,
                        "traj_path": str(extxyz_path),
                        "thermo_csv_path": str(csv_path),
                    }
                )

    equil_ps = float(analysis_cfg.get("equilibration_ps", 1.0))
    rdf_rmax = float(analysis_cfg.get("rdf_rmax_ang", 5.0))
    rdf_nbins = int(analysis_cfg.get("rdf_nbins", 150))
    msd_species_raw = analysis_cfg.get("msd_species", "Li")
    msd_species = str(msd_species_raw).strip() if msd_species_raw else None
    max_lag_frac = float(analysis_cfg.get("msd_max_lag_frac", 0.5))
    fit_start_frac = float(analysis_cfg.get("msd_fit_start_frac", 0.2))
    fit_end_frac = float(analysis_cfg.get("msd_fit_end_frac", 0.8))

    nvt_plot_items: list[dict[str, Any]] = []
    nvt_analysis_summary: list[dict[str, Any]] = []

    for entry in nvt_entries:
        traj_path = Path(entry["traj_path"])
        csv_path = Path(entry["thermo_csv_path"])
        if not traj_path.exists() or not csv_path.exists():
            continue

        thermo_df = pd.read_csv(csv_path)
        dt_ps = _infer_dt_ps(thermo_df)
        frames = ase_read(str(traj_path), index=":")
        if not isinstance(frames, list):
            frames = [frames]

        rdf_res = compute_rdf(
            frames,
            dt_ps=dt_ps,
            rmax=rdf_rmax,
            nbins=rdf_nbins,
            equilibration_ps=equil_ps,
        )
        msd_res = compute_msd_and_diffusion(
            frames,
            dt_ps=dt_ps,
            species=msd_species,
            equilibration_ps=equil_ps,
            max_lag_frac=max_lag_frac,
            fit_start_frac=fit_start_frac,
            fit_end_frac=fit_end_frac,
            remove_com_drift=True,
        )

        target_t = float(entry["target_temperature_K"])
        nvt_plot_items.append(
            {
                "name": entry["name"],
                "target_temperature_K": target_t,
                "thermo_df": thermo_df,
                "rdf": rdf_res,
                "msd": msd_res,
            }
        )
        nvt_analysis_summary.append(
            {
                "name": entry["name"],
                "target_temperature_K": target_t,
                "n_frames": len(frames),
                "dt_ps": dt_ps,
                "rdf_first_peak_r_ang": round(rdf_res["first_peak_r_ang"], 4),
                "rdf_first_peak_g": round(rdf_res["first_peak_g"], 4),
                "msd_species": msd_res["species_used"],
                "n_selected_atoms": msd_res["n_selected_atoms"],
                "max_msd_ang2": round(msd_res["max_msd_ang2"], 6),
                "D_cm2_s": msd_res["D_cm2_s"],
                "D_raw_cm2_s": msd_res["D_raw_cm2_s"],
                "msd_fit_r2": round(msd_res["r2"], 4),
            }
        )

    figures = plot_stage3_md_analysis(
        nve_thermo_df=nve_thermo_df,
        nve_metrics=nve_metrics,
        nvt_results=nvt_plot_items,
        fig_dir=out_dir / "figures",
        equilibration_ps=equil_ps,
    )

    analysis_summary = {
        "nve": nve_metrics,
        "nvt_analysis": nvt_analysis_summary,
        "figures": figures,
    }
    with (out_dir / "md_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2)

    return analysis_summary
