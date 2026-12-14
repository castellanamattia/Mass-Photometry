from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyphotomol import MPAnalyzer
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

# ==============================================================================
# USER CONFIGURATION — Adjust these variables to fit your data and peaks
# ==============================================================================
folder = Path(".")  # Folder containing your .csv files
window = [0, 7000]  # Histogram range [min, max] in Da
bin_size = 20  # Histogram bin width in Da
normalize = True  # True = normalize histogram to total counts; False = raw counts
max_gaussians = 6  # Cap max Gaussians per plot, or None for no cap
auto_zoom_x = True  # True = zoom x-axis per file to its data range (great for P1 calibrant)

# Peak label format: always in Da, e.g. "180 Da (73.3%)"
peak_label_format = "{mean:.0f} Da ({pct:.1f}%)"

# Calibrant detection (matched case-insensitively against filename stem)
calibrant_keywords = ("p1", "calibrant", "ref")
calibrant_smooth_bins = 1.0  # Light smoothing for calibrant peak finding
calibrant_min_separation = 80.0  # Minimum spacing between calibrant peaks (Da)
calibrant_min_height_norm = 0.005  # Min height for calibrant peaks
calibrant_min_auc_pct = 2.0  # Min AUC % kept for calibrant peaks
calibrant_max_std = 45.0  # Max Gaussian width (std, in Da) for calibrant peaks

# Anti-overfitting / noise-rejection controls (non-calibrant / dimer / VLP samples)
peak_find_smooth_bins = 2.0  # Smoothing (in bins) used ONLY to find peak centers (0 = off)
min_peak_separation_da = 250.0  # Minimum distance (Da) between distinct peak centers
min_peak_height_norm = 0.004  # Min normalized height (or min counts if normalize=False)
min_auc_pct = 5.0  # Drop fitted peaks contributing less than this % of total AUC

# PyPhotoMol guess_peaks settings
peak_min_height = 3
peak_min_distance = 6  # In bins
peak_prominence = 4

# Mass threshold & x-axis limits (Da): <= 1000 when no peak > 1000; up to 6000 when a peak > 1000 exists
mass_threshold = 1000.0
no_high_peak_x_max = 1000.0
high_peak_x_max = 6000.0

# Tolerances & width bounds BELOW mass_threshold (Da)
low_mean_tol = 40.0  # Max allowed shift (Da) from guessed peak
low_min_std = 10.0  # Min Gaussian std (Da)
low_max_std = 80.0  # Max Gaussian std (Da, overridden by calibrant_max_std for calibrant files)
low_init_std = 25.0  # Initial Gaussian std guess (Da)

# Tolerances & width bounds ABOVE mass_threshold (Da)
high_mean_tol = 300.0  # Max allowed shift (Da) from guessed peak
high_min_std = 40.0  # Min Gaussian std (Da)
high_max_std = 250.0  # Max Gaussian std (Da)
high_init_std = 140.0  # Initial Gaussian std guess (Da)

# Output & figure appearance
font_name = "Arial"
save_pdf = True
save_html = True
show_plotly = True
# ==============================================================================

csv_files = sorted(folder.glob("*.csv"), key=lambda p: p.name)
bin_width = bin_size
bins = np.arange(window[0], window[1] + bin_width, bin_width)
centers = bins[:-1] + bin_width / 2


def _is_calibrant_file(path: Path) -> bool:
  stem_lower = path.stem.lower()
  return any(kw.lower() in stem_lower for kw in calibrant_keywords)


def _sample_settings(is_calibrant: bool):
  if is_calibrant:
    return {
        "smooth_bins": float(calibrant_smooth_bins),
        "min_sep": float(calibrant_min_separation),
        "min_height": float(calibrant_min_height_norm),
        "min_auc": float(calibrant_min_auc_pct),
        "low_max_std": float(calibrant_max_std),
    }
  return {
      "smooth_bins": float(peak_find_smooth_bins),
      "min_sep": float(min_peak_separation_da),
      "min_height": float(min_peak_height_norm),
      "min_auc": float(min_auc_pct),
      "low_max_std": float(low_max_std),
  }


def _select_clean_peak_guesses(centers, y, mp_guesses, cfg):
  """Combine PyPhotoMol guesses with smoothed scipy peak finding and enforce spacing/height."""
  y_smooth = (
      gaussian_filter1d(y, sigma=cfg["smooth_bins"])
      if cfg["smooth_bins"] > 0
      else y.copy()
  )
  min_dist_bins = max(1, int(round(cfg["min_sep"] / bin_width)))
  prom = max(float(np.max(y_smooth)) * 0.06, 1e-6)
  sci_idx, _ = find_peaks(
      y_smooth,
      height=cfg["min_height"],
      distance=min_dist_bins,
      prominence=prom,
  )
  candidates = list(centers[sci_idx])

  mp_pks = np.asarray(mp_guesses, dtype=float).ravel()
  for pk in mp_pks[np.isfinite(mp_pks)]:
    idx_near = int(np.argmin(np.abs(centers - pk)))
    if y_smooth[idx_near] >= cfg["min_height"]:
      candidates.append(float(pk))

  if not candidates:
    return np.array([], dtype=float)

  def _strength(x_val):
    i_near = int(np.argmin(np.abs(centers - x_val)))
    return float(y_smooth[i_near])

  candidates.sort(key=_strength, reverse=True)
  selected = []
  for pk in candidates:
    if all(abs(pk - prev) >= cfg["min_sep"] for prev in selected):
      selected.append(pk)

  selected = sorted(selected)
  if max_gaussians is not None:
    selected = selected[: int(max_gaussians)]
  return np.array(selected, dtype=float)


def _peak_bounds_and_init(
    pk, centers, y, bin_width, window, max_x, y_peak_max, cfg
):
  if pk < mass_threshold:
    tol = float(low_mean_tol)
    min_s, max_s = float(low_min_std), cfg["low_max_std"]
    init_s = min(max(float(low_init_std), min_s), max_s)
    search_radius = max(float(bin_width), 30.0)
  else:
    tol = float(high_mean_tol)
    min_s, max_s = float(high_min_std), float(high_max_std)
    init_s = min(max(float(high_init_std), min_s), max_s)
    search_radius = max(float(bin_width) * 2.0, 60.0)

  near_mask = np.abs(centers - pk) <= search_radius
  amp_init = max(
      float(np.max(y[near_mask])) if np.any(near_mask) else 1e-3, 1e-4
  )
  p0_item = [amp_init, float(pk), init_s]
  lb_item = [0.0, max(float(window[0]), float(pk) - tol), min_s]
  ub_item = [y_peak_max, min(float(max_x), float(pk) + tol), max_s]
  return p0_item, lb_item, ub_item, tol


def _run_gaussian_fit(centers, y, pks, window, max_x, cfg):
  n_gauss = len(pks)
  if n_gauss == 0:
    return np.array([]), []

  def n_gaussian_sum(x_vals, *params):
    total = np.zeros_like(x_vals, dtype=float)
    for j in range(n_gauss):
      amp, mean, std = params[3 * j], params[3 * j + 1], params[3 * j + 2]
      total += amp * np.exp(-0.5 * ((x_vals - mean) / std) ** 2)
    return total

  p0, lb, ub, tols = [], [], [], []
  y_peak_max = max(float(np.max(y)) * 1.5, 1e-2)
  for pk in pks:
    p0_i, lb_i, ub_i, tol_i = _peak_bounds_and_init(
        pk, centers, y, bin_width, window, max_x, y_peak_max, cfg
    )
    p0.extend(p0_i)
    lb.extend(lb_i)
    ub.extend(ub_i)
    tols.append(tol_i)

  popt, _ = curve_fit(
      n_gaussian_sum, centers, y, p0=p0, bounds=(lb, ub), maxfev=40000
  )
  return popt, tols


def fit_n_gaussians(centers, y, peak_guesses, window, max_x, cfg, max_n=None):
  """Fit N Gaussians cleanly without overfitting noise or merging calibrant peaks."""
  pks = _select_clean_peak_guesses(centers, y, peak_guesses, cfg)
  if max_n is not None:
    pks = pks[: int(max_n)]

  if len(pks) == 0:
    return np.array([]), np.array([]), np.array([]), pks

  popt, tols = _run_gaussian_fit(centers, y, pks, window, max_x, cfg)

  valid_pks = []
  rejected_pks = []
  for j, (pk, tol) in enumerate(zip(pks, tols)):
    amp, mean, _ = popt[3 * j], popt[3 * j + 1], popt[3 * j + 2]
    if abs(mean - pk) <= tol and amp >= cfg["min_height"] * 0.5:
      valid_pks.append(pk)
    else:
      rejected_pks.append(pk)

  valid_arr = np.array(valid_pks, dtype=float)
  rejected_arr = np.array(rejected_pks, dtype=float)

  if 0 < len(valid_arr) < len(pks):
    popt, _ = _run_gaussian_fit(centers, y, valid_arr, window, max_x, cfg)
  elif len(valid_arr) == 0:
    return np.array([]), np.array([]), rejected_arr, valid_arr

  if cfg["min_auc"] > 0.0 and len(popt) >= 3:
    raw_aucs = np.array([
        popt[3 * j] * popt[3 * j + 2] * np.sqrt(2 * np.pi)
        for j in range(len(popt) // 3)
    ])
    total_raw = float(np.sum(raw_aucs))
    if total_raw > 0:
      raw_pcts = raw_aucs / total_raw * 100.0
      kept_pairs = [
          (valid_arr[j], pct)
          for j, pct in enumerate(raw_pcts)
          if pct >= cfg["min_auc"]
      ]
      dropped_pairs = [
          valid_arr[j]
          for j, pct in enumerate(raw_pcts)
          if pct < cfg["min_auc"]
      ]
      if dropped_pairs:
        rejected_arr = np.concatenate(
            [rejected_arr, np.array(dropped_pairs, dtype=float)]
        )
      if len(kept_pairs) > 0 and len(kept_pairs) < len(valid_arr):
        valid_arr = np.array([pair[0] for pair in kept_pairs], dtype=float)
        popt, _ = _run_gaussian_fit(centers, y, valid_arr, window, max_x, cfg)
      elif len(kept_pairs) == 0:
        return np.array([]), np.array([]), rejected_arr, np.array([])

  aucs = []
  for j in range(len(popt) // 3):
    amp, _, std = popt[3 * j], popt[3 * j + 1], popt[3 * j + 2]
    aucs.append(amp * std * np.sqrt(2 * np.pi))

  return popt, np.array(aucs, dtype=float), rejected_arr, valid_arr


n_files = len(csv_files)
if n_files == 0:
  raise FileNotFoundError(f"No .csv files found in {folder}")

vertical_spacing = (
    min(0.08, max(0.005, 0.5 / (n_files - 1))) if n_files > 1 else 0.0
)

fig = make_subplots(
    rows=n_files,
    cols=1,
    shared_xaxes=False,
    vertical_spacing=vertical_spacing,
    subplot_titles=[p.name for p in csv_files],
)

date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
output_pdf = folder / f"stacked_gaussian_fits_{date_time}.pdf"
output_html = folder / f"stacked_gaussian_fits_{date_time}.html"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [font_name]

pdf_context = PdfPages(output_pdf) if save_pdf else None
try:
  for idx, path in enumerate(csv_files, start=1):
    is_cal = _is_calibrant_file(path)
    cfg = _sample_settings(is_cal)

    model_name = f"model_{idx}"
    mp = MPAnalyzer()
    mp.import_files([str(path)], names=[model_name])
    mp.apply_to_all("count_binding_events")
    mp.apply_to_all(
        "create_histogram", use_masses=True, window=window, bin_width=bin_width
    )
    mp.apply_to_all(
        "guess_peaks",
        min_height=peak_min_height,
        min_distance=peak_min_distance,
        prominence=peak_prominence,
    )

    masses = np.asarray(mp.models[model_name].masses, dtype=float)
    masses = masses[np.isfinite(masses)]
    max_mass = float(np.max(masses)) if masses.size > 0 else float(window[1])
    min_mass = float(np.min(masses)) if masses.size > 0 else float(window[0])

    if auto_zoom_x and masses.size > 0:
      x_min_plot = max(
          float(window[0]),
          np.floor((min_mass - bin_width) / bin_width) * bin_width,
      )
      fit_bound_max = min(
          float(window[1]),
          max(
              x_min_plot + bin_width * 5,
              np.ceil((max_mass + bin_width * 2) / bin_width) * bin_width,
          ),
      )
    else:
      x_min_plot = float(window[0])
      fit_bound_max = min(
          float(window[1]),
          max(
              float(window[0]) + bin_width,
              np.ceil(max_mass / bin_width) * bin_width,
          ),
      )

    mp_pks = np.asarray(mp.get_properties("peaks_guess")[0]).ravel()
    counts, _ = np.histogram(masses, bins=bins)
    counts = counts.astype(float)
    scale = counts.sum() if (normalize and counts.sum() > 0) else 1.0
    y = counts / scale

    popt, auc_array, rejected_pks, used_pks = fit_n_gaussians(
        centers,
        y,
        mp_pks,
        window,
        max_x=fit_bound_max,
        cfg=cfg,
        max_n=max_gaussians,
    )

    fitted_means = [float(popt[i + 1]) for i in range(0, len(popt), 3)]
    has_peak_above_threshold = any(
        m > float(mass_threshold) for m in fitted_means
    )

    if has_peak_above_threshold:
      x_max_plot = min(float(window[1]), float(high_peak_x_max))
    else:
      x_max_plot = min(float(window[1]), float(no_high_peak_x_max))
    if x_max_plot <= x_min_plot:
      x_max_plot = x_min_plot + bin_width * 5

    x_fit = np.linspace(x_min_plot, x_max_plot, 1000)

    fig.add_trace(
        go.Bar(
            x=centers,
            y=y,
            width=bin_width * 0.9,
            name=f"Hist ({path.stem})",
            marker_color="gray",
            opacity=0.75,
            showlegend=True,
        ),
        row=idx,
        col=1,
    )

    if pdf_context is not None:
      fig_mpl, ax = plt.subplots(figsize=(8.5, 4.2))
      ax.bar(
          centers,
          y,
          width=bin_width * 0.9,
          color="gray",
          alpha=0.75,
          label=f"Hist ({path.stem})",
      )

    if len(popt) > 0:
      total_auc = float(np.sum(auc_array))
      auc_pct = (
          (auc_array / total_auc * 100.0)
          if total_auc > 0
          else np.zeros_like(auc_array)
      )

      for k, i in enumerate(range(0, len(popt), 3), start=1):
        amp, mean, std = popt[i], popt[i + 1], popt[i + 2]
        pct_val = float(auc_pct[k - 1])
        peak_pct_label = peak_label_format.format(mean=float(mean), pct=pct_val)
        y_comp = amp * np.exp(-0.5 * ((x_fit - mean) / std) ** 2)

        stagger_y = -18 if (k % 2 == 1) else -38
        stagger_x = -14 if (k % 3 == 0) else (14 if (k % 3 == 2) else 0)

        fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_comp,
                mode="lines",
                name=f"Row {idx} - Peak {k}: {peak_pct_label}",
                line=dict(color="black", width=1.5),
                showlegend=True,
            ),
            row=idx,
            col=1,
        )

        fig.add_annotation(
            x=mean,
            y=amp,
            text=peak_pct_label,
            showarrow=True,
            arrowhead=0,
            arrowsize=0.8,
            arrowwidth=1,
            arrowcolor="black",
            ax=stagger_x,
            ay=stagger_y,
            font=dict(family=font_name, size=10, color="black"),
            bgcolor="rgba(255, 255, 255, 0.85)",
            row=idx,
            col=1,
        )

        if pdf_context is not None:
          ax.plot(
              x_fit,
              y_comp,
              color="black",
              lw=1.5,
              label=f"Peak {k}: {peak_pct_label}",
          )
          ax.annotate(
              peak_pct_label,
              xy=(mean, amp),
              xytext=(stagger_x, -stagger_y),
              textcoords="offset points",
              ha="center",
              fontsize=9.5,
              bbox=dict(
                  boxstyle="round,pad=0.2",
                  facecolor="white",
                  edgecolor="none",
                  alpha=0.85,
              ),
          )
    else:
      auc_pct = np.array([])

    fig.update_yaxes(
        title_text="Normalized" if normalize else "Counts",
        showgrid=False,
        row=idx,
        col=1,
    )
    fig.update_xaxes(
        range=[x_min_plot, x_max_plot],
        title_text="Mass (Da)",
        showticklabels=True,
        showgrid=False,
        row=idx,
        col=1,
    )

    if pdf_context is not None:
      ax.set_title(path.name, fontsize=11)
      ax.set_xlabel("Mass (Da)")
      ax.set_ylabel("Normalized" if normalize else "Counts")
      ax.set_xlim(x_min_plot, x_max_plot)
      ax.spines["top"].set_visible(False)
      ax.spines["right"].set_visible(False)
      ax.legend(loc="upper right", frameon=True, fontsize=8.5)
      fig_mpl.tight_layout()
      pdf_context.savefig(fig_mpl)
      plt.close(fig_mpl)

    rounded_means = [round(m, 1) for m in fitted_means]
    fitted_stds = [round(float(popt[i + 2]), 1) for i in range(0, len(popt), 3)]
    print(
        f"=== {path.name} (calibrant={is_cal}, peak>{mass_threshold:.0f}="
        f"{has_peak_above_threshold}, N={len(popt) // 3} Gaussians,"
        f" x=[{x_min_plot:.0f}, {x_max_plot:.0f}]) ==="
    )
    print("MP guessed peaks:", mp_pks, "| Filtered peak guesses:", used_pks)
    print("Rejected/pruned peaks:", rejected_pks)
    print("Fitted means:", rounded_means, "| stds:", fitted_stds)
    print("AUC array (analytical):", auc_array)
    print("AUC % (analytical):", np.round(auc_pct, 2))
finally:
  if pdf_context is not None:
    pdf_context.close()
    print("Saved PDF to:", output_pdf)

fig.update_layout(
    height=max(350, 300 * n_files),
    font=dict(family=font_name),
    bargap=0.05,
)

if show_plotly:
  fig.show()

if save_html:
  fig.write_html(str(output_html))
  print("Saved interactive HTML to:", output_html)