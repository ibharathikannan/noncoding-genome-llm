"use client";

import { useRef, useState } from "react";
import {
  AXIS_TEXT,
  GRID_COLOR,
  REFERENCE_COLOR,
  SERIES_COLORS,
  SURFACE_COLOR,
  Tooltip,
  formatNumber,
  niceTicks,
  paddedExtent,
} from "./shared";

export interface LineSeries {
  /** Shown in the legend and the tooltip; identity is never colour alone. */
  label: string;
  points: { x: number; y: number | null | undefined }[];
}

/** A horizontal rule at a fixed y, for a published figure to compare against. */
export interface ReferenceLine {
  y: number;
  label: string;
}

const PAD = { top: 16, right: 18, bottom: 44, left: 62 };

/**
 * Multi-series line chart with a crosshair readout.
 *
 * One y-axis, always: two measures of different scale get two charts, never a
 * second scale on the right. Series take the categorical slots in the order
 * they are passed, so a series keeps its colour when another is added.
 */
export function LineChart({
  series,
  referenceLines = [],
  xLabel,
  yLabel,
  height = 280,
  yZeroBased = false,
  formatX = (v: number) => v.toLocaleString(),
  formatY = (v: number) => formatNumber(v),
  formatValue = (v: number) => v.toFixed(4),
}: {
  series: LineSeries[];
  referenceLines?: ReferenceLine[];
  xLabel: string;
  yLabel: string;
  height?: number;
  yZeroBased?: boolean;
  formatX?: (value: number) => string;
  formatY?: (value: number) => string;
  formatValue?: (value: number) => string;
}) {
  const WIDTH = 760;
  const container = useRef<HTMLDivElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);

  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y).filter((y): y is number => y != null));

  if (xs.length === 0 || (ys.length === 0 && referenceLines.length === 0)) {
    return <p className="py-10 text-center text-sm text-muted">No data points yet.</p>;
  }

  // A reference line should widen the axis to fit, but not so far that the data
  // it is there to contextualise collapses into a flat line. One that would
  // more than double the span is pinned to the top of the plot and labelled as
  // off the axis instead — the honest rendering of "far above everything here".
  const [dataMin, dataMax] = paddedExtent(ys.length ? ys : referenceLines.map((r) => r.y), {
    zeroBased: yZeroBased,
  });
  const dataSpan = dataMax - dataMin || 1;
  const inScale = referenceLines.filter((r) => r.y <= dataMax + dataSpan && r.y >= dataMin - dataSpan);
  const offScale = referenceLines.filter((r) => !inScale.includes(r));

  const [xMin, xMax] = [Math.min(...xs), Math.max(...xs)];
  const [yMin, yMax] = paddedExtent([...ys, ...inScale.map((r) => r.y)], { zeroBased: yZeroBased });

  const plotW = WIDTH - PAD.left - PAD.right;
  const plotH = height - PAD.top - PAD.bottom;
  const sx = (x: number) => PAD.left + (xMax === xMin ? plotW / 2 : ((x - xMin) / (xMax - xMin)) * plotW);
  const sy = (y: number) => PAD.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  const xTicks = niceTicks(xMin, xMax, 6).filter((t) => t >= xMin && t <= xMax);
  const yTicks = niceTicks(yMin, yMax, 5);

  // Every series is sampled at the same steps, so one x position indexes all.
  const steps = [...new Set(xs)].sort((a, b) => a - b);
  const active = hoverX == null ? null : steps.reduce((best, s) => (Math.abs(s - hoverX) < Math.abs(best - hoverX) ? s : best), steps[0]!);

  function onMove(event: React.PointerEvent<HTMLDivElement>) {
    const box = container.current?.getBoundingClientRect();
    if (!box) return;
    // The SVG scales to the container, so map pixels back to SVG units first.
    const svgX = ((event.clientX - box.left) / box.width) * WIDTH;
    const ratio = (svgX - PAD.left) / plotW;
    if (ratio < -0.02 || ratio > 1.02) return setHoverX(null);
    setHoverX(xMin + ratio * (xMax - xMin));
  }

  const tooltipRows =
    active == null
      ? []
      : series
          .map((s, i) => {
            const point = s.points.find((p) => p.x === active);
            return point?.y == null
              ? null
              : { label: s.label, value: formatValue(point.y), color: SERIES_COLORS[i % SERIES_COLORS.length] };
          })
          .filter((row): row is { label: string; value: string; color: string } => row !== null);

  return (
    <div
      ref={container}
      className="relative"
      onPointerMove={onMove}
      onPointerLeave={() => setHoverX(null)}
      // Touch: a tap reads the nearest step rather than scrolling the chart away.
      style={{ touchAction: "pan-y" }}
    >
      <svg viewBox={`0 0 ${WIDTH} ${height}`} className="w-full" style={{ height }} role="img"
        aria-label={`${series.map((s) => s.label).join(" and ")} against ${xLabel}`}>
        {/* Horizontal grid only: it guides the eye to the value without boxing the plot in. */}
        {yTicks.map((t) => (
          <line key={t} x1={PAD.left} x2={WIDTH - PAD.right} y1={sy(t)} y2={sy(t)} stroke={GRID_COLOR} strokeWidth="1" />
        ))}

        {yTicks.map((t) => (
          <text key={t} x={PAD.left - 10} y={sy(t)} textAnchor="end" dominantBaseline="middle" fontSize="11" fill={AXIS_TEXT}>
            {formatY(t)}
          </text>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={sx(t)} y={height - PAD.bottom + 18} textAnchor="middle" fontSize="11" fill={AXIS_TEXT}>
            {formatX(t)}
          </text>
        ))}

        <text x={PAD.left + plotW / 2} y={height - 6} textAnchor="middle" fontSize="11" fill={AXIS_TEXT}>
          {xLabel}
        </text>
        <text
          x={14}
          y={PAD.top + plotH / 2}
          textAnchor="middle"
          fontSize="11"
          fill={AXIS_TEXT}
          transform={`rotate(-90 14 ${PAD.top + plotH / 2})`}
        >
          {yLabel}
        </text>

        {/* Reference annotations sit under the data, so a line never hides a point. */}
        {inScale.map((ref) => (
          <g key={ref.label}>
            <line
              x1={PAD.left}
              x2={WIDTH - PAD.right}
              y1={sy(ref.y)}
              y2={sy(ref.y)}
              stroke={REFERENCE_COLOR}
              strokeWidth="2"
              strokeDasharray="5 3"
            />
            <text x={WIDTH - PAD.right} y={sy(ref.y) - 6} textAnchor="end" fontSize="10.5" fill={REFERENCE_COLOR}>
              {ref.label}
            </text>
          </g>
        ))}

        {/* Too far above the data to plot without flattening it: pinned to the
            top edge, with an upward tick and "above this axis" so nobody reads
            the position as the value. */}
        {offScale.map((ref, i) => (
          <g key={ref.label}>
            <line
              x1={PAD.left}
              x2={WIDTH - PAD.right}
              y1={PAD.top + i * 14}
              y2={PAD.top + i * 14}
              stroke={REFERENCE_COLOR}
              strokeWidth="2"
              strokeDasharray="2 4"
              opacity="0.65"
            />
            <text
              x={WIDTH - PAD.right}
              y={PAD.top + i * 14 - 5}
              textAnchor="end"
              fontSize="10.5"
              fill={REFERENCE_COLOR}
            >
              ↑ {ref.label} — above this axis
            </text>
          </g>
        ))}

        {active != null && (
          <line x1={sx(active)} x2={sx(active)} y1={PAD.top} y2={PAD.top + plotH} stroke={AXIS_TEXT} strokeWidth="1" strokeDasharray="3 3" />
        )}

        {series.map((s, i) => {
          const color = SERIES_COLORS[i % SERIES_COLORS.length];
          const drawn = s.points.filter((p) => p.y != null) as { x: number; y: number }[];
          if (drawn.length === 0) return null;
          const path = drawn.map((p, j) => `${j === 0 ? "M" : "L"}${sx(p.x)},${sy(p.y)}`).join(" ");
          const hovered = active == null ? null : drawn.find((p) => p.x === active);
          return (
            <g key={s.label}>
              <path d={path} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              {/* A single-point series would otherwise draw nothing. */}
              {drawn.length === 1 && <circle cx={sx(drawn[0]!.x)} cy={sy(drawn[0]!.y)} r="4" fill={color} />}
              {hovered && (
                // 2px surface ring keeps the marker legible where two series cross.
                <circle cx={sx(hovered.x)} cy={sy(hovered.y)} r="4.5" fill={color} stroke={SURFACE_COLOR} strokeWidth="2" />
              )}
            </g>
          );
        })}
      </svg>

      {active != null && tooltipRows.length > 0 && (
        // The SVG scales to the container, so a percentage tracks the crosshair
        // without measuring the DOM during render.
        <Tooltip
          left={`${(sx(active) / WIDTH) * 100}%`}
          top={PAD.top + 4}
          title={`${xLabel} ${formatX(active)}`}
          rows={tooltipRows}
        />
      )}
    </div>
  );
}
