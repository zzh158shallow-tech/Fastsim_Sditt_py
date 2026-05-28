from __future__ import annotations

import argparse
import csv
import html
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_CHECKPOINT = Path("outputs/full_case_short_run/checkpoints/checkpoint_da7bca01749cbc6c.pkl")
DEFAULT_OUTPUT_DIR = Path("outputs/full_case_short_run/figures")
WHEELSET_ORDER = ("FF", "FR", "RF", "RR")
SIDE_ORDER = ("L", "R")
COLORS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#7f7f7f",
)


@dataclass(frozen=True)
class ForceSeries:
    mileage: np.ndarray
    stage: list[str]
    labels: list[str]
    vertical_kn: dict[str, np.ndarray]
    lateral_kn: dict[str, np.ndarray]
    derailment: dict[str, np.ndarray]
    load_reduction_percent: dict[str, np.ndarray]


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    events = _load_checkpoint_events(args.checkpoint)
    if args.stage.lower() != "all":
        selected = [event for event in events if str(event.stage).lower() == args.stage.lower()]
        if selected:
            events = selected
    if not events:
        raise SystemExit("No progress events were found in the checkpoint.")

    series = _build_force_series(events, baseline_events=_load_checkpoint_events(args.checkpoint))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _write_series_csv(series, args.output_dir / "wheel_rail_force_metrics.csv")
    _write_svg_plot(
        args.output_dir / "wheel_rail_vertical_force.svg",
        "轮轨垂向力",
        "里程 / m",
        "垂向力 Q / kN",
        series.mileage,
        series.vertical_kn,
        series.labels,
    )
    _write_svg_plot(
        args.output_dir / "wheel_rail_lateral_force.svg",
        "轮轨横向力",
        "里程 / m",
        "横向力 |Y| / kN",
        series.mileage,
        series.lateral_kn,
        series.labels,
    )
    _write_svg_plot(
        args.output_dir / "derailment_coefficient.svg",
        "脱轨系数",
        "里程 / m",
        "|Y| / Q",
        series.mileage,
        series.derailment,
        series.labels,
    )
    _write_svg_plot(
        args.output_dir / "load_reduction_rate.svg",
        "减载率",
        "里程 / m",
        "减载率 / %",
        series.mileage,
        series.load_reduction_percent,
        series.labels,
    )

    print(f"wrote {args.output_dir / 'wheel_rail_force_metrics.csv'}")
    print(f"wrote {args.output_dir / 'wheel_rail_vertical_force.svg'}")
    print(f"wrote {args.output_dir / 'wheel_rail_lateral_force.svg'}")
    print(f"wrote {args.output_dir / 'derailment_coefficient.svg'}")
    print(f"wrote {args.output_dir / 'load_reduction_rate.svg'}")
    return 0


def _parse_args(argv: Iterable[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export wheel-rail force result figures from a full-case checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--stage",
        default="Cal",
        help="Stage to plot, such as Cal, Preload, or all. Defaults to Cal.",
    )
    return parser.parse_args(argv)


def _load_checkpoint_events(path: Path) -> list[object]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    data = payload.get("data", payload)
    events = list(data.get("progress_events", ()))
    return events


def _build_force_series(events: list[object], *, baseline_events: list[object]) -> ForceSeries:
    labels = _group_labels(events[0])
    mileage = np.asarray([float(event.front_mileage) for event in events], dtype=float)
    stages = [str(event.stage) for event in events]

    vertical = {label: np.zeros(len(events), dtype=float) for label in labels}
    lateral = {label: np.zeros(len(events), dtype=float) for label in labels}
    for row_index, event in enumerate(events):
        q_by_label, y_by_label = _event_group_forces(event, labels)
        for label in labels:
            vertical[label][row_index] = q_by_label[label] / 1000.0
            lateral[label][row_index] = y_by_label[label] / 1000.0

    baseline = _baseline_vertical_force(baseline_events, labels)
    derailment: dict[str, np.ndarray] = {}
    load_reduction: dict[str, np.ndarray] = {}
    for label in labels:
        q_n = vertical[label] * 1000.0
        y_n = lateral[label] * 1000.0
        derailment[label] = np.divide(y_n, q_n, out=np.zeros_like(y_n), where=np.abs(q_n) > 1.0e-9)
        q0 = baseline[label]
        load_reduction[label] = np.divide(q0 - q_n, q0, out=np.zeros_like(q_n), where=np.abs(q0) > 1.0e-9) * 100.0

    return ForceSeries(
        mileage=mileage,
        stage=stages,
        labels=labels,
        vertical_kn=vertical,
        lateral_kn=lateral,
        derailment=derailment,
        load_reduction_percent=load_reduction,
    )


def _group_labels(event: object) -> list[str]:
    labels = []
    for wheelset in WHEELSET_ORDER:
        for side in SIDE_ORDER:
            label = f"{wheelset}-{side}"
            if label not in labels:
                labels.append(label)
    event_wheelsets = {
        str(label).split("-", 1)[0]
        for label in tuple(getattr(event, "patch_force_labels", ()))
        if "-" in str(label)
    }
    return [label for label in labels if label.split("-", 1)[0] in event_wheelsets]


def _event_group_forces(event: object, labels: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    patch_labels = tuple(str(label) for label in getattr(event, "patch_force_labels", ()))
    magnitude = np.asarray(getattr(event, "patch_force_magnitude"), dtype=float).reshape(-1)
    vertical_z = np.asarray(getattr(event, "patch_vertical_force_z"), dtype=float).reshape(-1)
    lateral_abs = np.sqrt(np.maximum(np.square(magnitude) - np.square(vertical_z), 0.0))

    vertical = {label: 0.0 for label in labels}
    lateral = {label: 0.0 for label in labels}
    for index, patch_label in enumerate(patch_labels):
        if index >= vertical_z.size:
            continue
        wheelset, patch = patch_label.split("-", 1)
        side = "L" if patch.startswith("L") else "R"
        label = f"{wheelset}-{side}"
        if label not in vertical:
            continue
        vertical[label] += abs(float(vertical_z[index]))
        if index < lateral_abs.size:
            lateral[label] += abs(float(lateral_abs[index]))
    return vertical, lateral


def _baseline_vertical_force(events: list[object], labels: list[str]) -> dict[str, float]:
    preload_events = [event for event in events if str(getattr(event, "stage", "")).lower() == "preload"]
    baseline_events = preload_events[-100:] if preload_events else events[:100]
    samples = {label: [] for label in labels}
    for event in baseline_events:
        q_by_label, _ = _event_group_forces(event, labels)
        for label, value in q_by_label.items():
            if value > 1.0e-9:
                samples[label].append(value)
    return {
        label: float(np.mean(values)) if values else 0.0
        for label, values in samples.items()
    }


def _write_series_csv(series: ForceSeries, path: Path) -> None:
    fieldnames = ["index", "stage", "front_mileage"]
    for label in series.labels:
        fieldnames.extend(
            [
                f"{label}_vertical_kN",
                f"{label}_lateral_abs_kN",
                f"{label}_derailment_coeff_abs",
                f"{label}_load_reduction_percent",
            ]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, mileage in enumerate(series.mileage):
            row = {"index": index, "stage": series.stage[index], "front_mileage": f"{mileage:.9g}"}
            for label in series.labels:
                row[f"{label}_vertical_kN"] = f"{series.vertical_kn[label][index]:.9g}"
                row[f"{label}_lateral_abs_kN"] = f"{series.lateral_kn[label][index]:.9g}"
                row[f"{label}_derailment_coeff_abs"] = f"{series.derailment[label][index]:.9g}"
                row[f"{label}_load_reduction_percent"] = f"{series.load_reduction_percent[label][index]:.9g}"
            writer.writerow(row)


def _write_svg_plot(
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    x_values: np.ndarray,
    y_by_label: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    width = 1400
    height = 820
    left = 110
    right = 265
    top = 72
    bottom = 96
    plot_w = width - left - right
    plot_h = height - top - bottom

    finite_x = x_values[np.isfinite(x_values)]
    x_min = float(np.min(finite_x)) if finite_x.size else 0.0
    x_max = float(np.max(finite_x)) if finite_x.size else 1.0
    if math.isclose(x_min, x_max):
        x_min -= 0.5
        x_max += 0.5

    all_y = np.concatenate([np.asarray(y_by_label[label], dtype=float) for label in labels if label in y_by_label])
    finite_y = all_y[np.isfinite(all_y)]
    y_min = float(np.min(finite_y)) if finite_y.size else 0.0
    y_max = float(np.max(finite_y)) if finite_y.size else 1.0
    if y_min > 0.0:
        y_min = 0.0
    if math.isclose(y_min, y_max):
        y_min -= 0.5
        y_max += 0.5
    y_pad = (y_max - y_min) * 0.08
    y_min -= y_pad
    y_max += y_pad

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    x_ticks = _nice_ticks(x_min, x_max, 6)
    y_ticks = _nice_ticks(y_min, y_max, 6)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:'PingFang SC','Microsoft YaHei','Heiti SC','Arial',sans-serif;fill:#222}",
        ".title{font-size:30px;font-weight:700}.axis{font-size:18px}.tick{font-size:14px;fill:#555}.legend{font-size:16px}",
        ".grid{stroke:#d8dee6;stroke-width:1}.axis-line{stroke:#20242a;stroke-width:1.5}.series{fill:none;stroke-width:2.2}",
        "</style>",
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text class="title" x="{width / 2:.1f}" y="42" text-anchor="middle">{html.escape(title)}</text>',
    ]

    for tick in x_ticks:
        x = sx(tick)
        parts.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}"/>')
        parts.append(f'<text class="tick" x="{x:.2f}" y="{top + plot_h + 28}" text-anchor="middle">{_format_tick(tick)}</text>')
    for tick in y_ticks:
        y = sy(tick)
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}"/>')
        parts.append(f'<text class="tick" x="{left - 14}" y="{y + 5:.2f}" text-anchor="end">{_format_tick(tick)}</text>')
    if y_min <= 0.0 <= y_max:
        y0 = sy(0.0)
        parts.append(f'<line x1="{left}" y1="{y0:.2f}" x2="{left + plot_w}" y2="{y0:.2f}" stroke="#707780" stroke-width="1.4"/>')

    parts.append(f'<line class="axis-line" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    parts.append(f'<line class="axis-line" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    parts.append(f'<text class="axis" x="{left + plot_w / 2:.1f}" y="{height - 30}" text-anchor="middle">{html.escape(x_label)}</text>')
    parts.append(
        f'<text class="axis" transform="translate(34 {top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle">{html.escape(y_label)}</text>'
    )

    for index, label in enumerate(labels):
        color = COLORS[index % len(COLORS)]
        points = _downsample_xy(x_values, np.asarray(y_by_label[label], dtype=float), max_points=2600)
        if not points:
            continue
        path_data = " ".join(
            ("M" if point_index == 0 else "L") + f"{sx(x):.2f},{sy(y):.2f}"
            for point_index, (x, y) in enumerate(points)
        )
        parts.append(f'<path class="series" d="{path_data}" stroke="{color}"/>')
        lx = left + plot_w + 34
        ly = top + 24 + index * 28
        parts.append(f'<line x1="{lx}" y1="{ly - 5}" x2="{lx + 28}" y2="{ly - 5}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text class="legend" x="{lx + 38}" y="{ly}">{html.escape(label)}</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _downsample_xy(x_values: np.ndarray, y_values: np.ndarray, *, max_points: int) -> list[tuple[float, float]]:
    mask = np.isfinite(x_values) & np.isfinite(y_values)
    x = x_values[mask]
    y = y_values[mask]
    if x.size == 0:
        return []
    if x.size > max_points:
        indices = np.linspace(0, x.size - 1, max_points).astype(int)
        x = x[indices]
        y = y[indices]
    return [(float(xv), float(yv)) for xv, yv in zip(x, y)]


def _nice_ticks(v_min: float, v_max: float, count: int) -> list[float]:
    if math.isclose(v_min, v_max):
        return [v_min]
    raw_step = (v_max - v_min) / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(abs(raw_step))) if raw_step else 1.0
    residual = raw_step / magnitude
    if residual <= 1.0:
        step = magnitude
    elif residual <= 2.0:
        step = 2.0 * magnitude
    elif residual <= 5.0:
        step = 5.0 * magnitude
    else:
        step = 10.0 * magnitude
    start = math.floor(v_min / step) * step
    end = math.ceil(v_max / step) * step
    ticks = []
    value = start
    while value <= end + step * 0.5:
        ticks.append(value)
        value += step
    return ticks


def _format_tick(value: float) -> str:
    if abs(value) >= 1000.0:
        return f"{value:.0f}"
    if abs(value) >= 100.0:
        return f"{value:.1f}"
    if abs(value) >= 10.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if abs(value) >= 1.0:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    raise SystemExit(main())
