"use client";

import { useState } from "react";
import { ChartColumn, Table2 } from "lucide-react";
import { Card, Disclosure } from "@/components/ui";

/* Chart plumbing shared by every plot in the app.
 *
 * Colour comes from the tokens in globals.css, assigned by entity in a fixed
 * order (never cycled, never recoloured when a filter changes the series
 * count). A published reference value is not a series: it is an annotation,
 * drawn as a dashed violet rule with its own label.
 */

export const SERIES_COLORS: readonly string[] = [
  "var(--color-series-1)",
  "var(--color-series-2)",
  "var(--color-series-3)",
  "var(--color-series-4)",
];

export const REFERENCE_COLOR = "var(--color-reference)";
export const GRID_COLOR = "var(--color-line)";
export const SURFACE_COLOR = "var(--color-surface)";
export const AXIS_TEXT = "var(--color-muted)";

/** Nice round tick values covering [min, max], at most `count` of them. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) return [min];
  const raw = (max - min) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? 10 * magnitude;
  const ticks: number[] = [];
  for (let t = Math.ceil(min / step) * step; t <= max + step / 1e6; t += step) {
    // Re-round: repeated addition of a fractional step drifts.
    ticks.push(Number((Math.round(t / step) * step).toPrecision(12)));
  }
  return ticks;
}

/** Axis range padded to the next round tick, so the top mark is never clipped. */
export function paddedExtent(values: number[], { zeroBased = false } = {}): [number, number] {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return [0, 1];
  let min = zeroBased ? 0 : Math.min(...finite);
  let max = Math.max(...finite);
  if (min === max) {
    const pad = Math.abs(max) || 1;
    min = zeroBased ? 0 : min - pad * 0.1;
    max = max + pad * 0.1;
  } else {
    const pad = (max - min) * 0.08;
    max += pad;
    if (!zeroBased) min -= pad;
  }
  return [min, max];
}

export function formatNumber(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return "—";
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return value.toFixed(digits).replace(/\.?0+$/, "") || "0";
}

export function formatAccuracy(value: number | null | undefined, digits = 4): string {
  return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

/** A legend entry: a coloured swatch beside the series name in text ink. */
export function LegendSwatch({
  color,
  dashed = false,
  children,
}: {
  color: string;
  dashed?: boolean;
  children: React.ReactNode;
}) {
  return (
    <span className="inline-flex items-center gap-1.5 text-muted">
      {dashed ? (
        <svg width="18" height="10" viewBox="0 0 18 10" aria-hidden className="shrink-0">
          <line x1="0" y1="5" x2="18" y2="5" stroke={color} strokeWidth="2" strokeDasharray="5 3" />
        </svg>
      ) : (
        <span className="inline-block size-2.5 shrink-0 rounded-sm" style={{ background: color }} aria-hidden />
      )}
      {children}
    </span>
  );
}

/**
 * A chart in a card: heading, legend, the plot, and the same data as an HTML
 * table one click away. `note` is where a chart states its reference value —
 * every plot that has a published figure to compare against says so in words,
 * not only as a line on the axis.
 */
export function ChartCard({
  title,
  description,
  legend,
  table,
  note,
  actions,
  className = "",
  children,
}: {
  title: string;
  description?: React.ReactNode;
  legend?: React.ReactNode;
  /** The same data as an accessible table. Omit only for a plot with no data rows. */
  table?: React.ReactNode;
  note?: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  return (
    <Card className={`flex flex-col p-5 ${className}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold">{title}</h2>
          {description && <p className="mt-1 text-sm leading-relaxed text-muted">{description}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {actions}
          {table && (
            <button
              type="button"
              onClick={() => setShowTable((v) => !v)}
              aria-pressed={showTable}
              className="print-hide inline-flex shrink-0 items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:outline-2 focus-visible:outline-brand-400"
            >
              {showTable ? <ChartColumn className="size-3.5" aria-hidden /> : <Table2 className="size-3.5" aria-hidden />}
              {showTable ? "Chart" : "Table"}
            </button>
          )}
        </div>
      </div>
      {legend && !showTable && (
        <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1.5 text-xs">{legend}</div>
      )}
      <div className="mt-4 flex-1">{showTable && table ? <div className="scroll-thin overflow-x-auto">{table}</div> : children}</div>
      {/* Chart notes are provenance and caveats -- needed, but not what the
          reader came for. Folded away on screen so the chart is the chart;
          print-open forces them back for the filed PDF. */}
      {note && (
        <div className="mt-4 border-t border-line pt-3">
          <Disclosure summary="About these numbers" className="mt-0">
            {note}
          </Disclosure>
        </div>
      )}
    </Card>
  );
}

export const dataTableClass =
  "w-full text-left text-xs tabular-nums [&_td]:border-b [&_td]:border-line [&_td]:py-2 [&_td]:pr-4 " +
  "[&_th]:pb-2 [&_th]:pr-4 [&_th]:font-semibold [&_th]:text-muted [&_td:first-child]:text-ink";

/** The floating readout a hovered chart shows. Positioned by the caller. */
export function Tooltip({
  left,
  top,
  title,
  rows,
  width = 190,
}: {
  /** CSS length within the chart container — a percentage avoids measuring it. */
  left: string;
  top: number;
  title: string;
  rows: { label: string; value: string; color?: string }[];
  width?: number;
}) {
  return (
    <div
      className="pointer-events-none absolute z-10 rounded-lg border border-line bg-raised/95 p-2.5 text-xs shadow-pop backdrop-blur"
      style={{ left, top, width, transform: "translate(-50%, -100%)" }}
      role="status"
    >
      <p className="mb-1.5 font-semibold text-ink">{title}</p>
      <ul className="space-y-1">
        {rows.map((row) => (
          <li key={row.label} className="flex items-center justify-between gap-3">
            <span className="flex min-w-0 items-center gap-1.5 text-muted">
              {row.color && (
                <span className="inline-block size-2 shrink-0 rounded-sm" style={{ background: row.color }} aria-hidden />
              )}
              <span className="truncate">{row.label}</span>
            </span>
            <span className="shrink-0 font-medium text-ink tabular-nums">{row.value}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
