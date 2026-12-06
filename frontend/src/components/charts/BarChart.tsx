"use client";

import { useState } from "react";
import { REFERENCE_COLOR, SERIES_COLORS, formatNumber, niceTicks } from "./shared";

export interface BarSeries {
  label: string;
  /** One value per group, in the same order as `groups`. null renders no bar. */
  values: (number | null)[];
  /** Optional standard deviations, same order; drawn as whiskers. */
  errors?: (number | null)[];
}

/**
 * Grouped horizontal bar chart.
 *
 * Horizontal because the category labels here are words ("TATA+", "pretrained")
 * that would have to be rotated on a vertical axis. Bars start at zero, data
 * ends are 4px-rounded, and adjacent bars are separated by a 2px surface gap.
 * Values are direct-labelled rather than read off a ruler.
 */
export function GroupedBarChart({
  groups,
  series,
  max,
  referenceAt,
  formatValue = (v: number) => formatNumber(v, 3),
  /** Per-group caption under the group name, e.g. "n = 2,067". */
  groupNotes,
}: {
  groups: string[];
  series: BarSeries[];
  /** Axis maximum. Defaults to the largest value, padded. */
  max?: number;
  /** A dashed reference marker drawn across every group at this value. */
  referenceAt?: { value: number; label: string };
  formatValue?: (value: number) => string;
  groupNotes?: (string | undefined)[];
}) {
  const [hover, setHover] = useState<string | null>(null);

  const values = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const errors = series.flatMap((s) => (s.errors ?? []).filter((v): v is number => v != null));
  if (values.length === 0) return <p className="py-10 text-center text-sm text-muted">No values to plot.</p>;

  const upper = max ?? Math.max(...values, ...values.map((v, i) => v + (errors[i] ?? 0)), referenceAt?.value ?? 0) * 1.08;
  const ticks = niceTicks(0, upper, 4);
  const pct = (v: number) => `${Math.max(0, Math.min(100, (v / upper) * 100))}%`;

  return (
    <div className="space-y-5">
      {/* The value axis, once, above the groups. */}
      <div className="relative ml-[9.5rem] h-4 border-b border-line text-[10px] text-muted" aria-hidden>
        {ticks.map((t) => (
          <span key={t} className="absolute -translate-x-1/2 tabular-nums" style={{ left: pct(t) }}>
            {formatValue(t)}
          </span>
        ))}
      </div>

      {groups.map((group, gi) => (
        <div key={group} className="print-break-inside-avoid grid grid-cols-[9.5rem_1fr] items-start gap-x-2">
          <div className="pt-0.5 pr-2 text-right">
            <p className="truncate text-sm font-medium text-ink">{group}</p>
            {groupNotes?.[gi] && <p className="text-[11px] text-muted tabular-nums">{groupNotes[gi]}</p>}
          </div>

          <div className="relative space-y-1">
            {/* Grid lines inside the plot, recessive. */}
            <div className="pointer-events-none absolute inset-0" aria-hidden>
              {ticks.slice(1).map((t) => (
                <span key={t} className="absolute top-0 bottom-0 w-px bg-line" style={{ left: pct(t) }} />
              ))}
              {referenceAt && (
                <span
                  className="absolute top-0 bottom-0 w-0 border-l-2 border-dashed"
                  style={{ left: pct(referenceAt.value), borderColor: REFERENCE_COLOR }}
                />
              )}
            </div>

            {series.map((s, si) => {
              const value = s.values[gi];
              const error = s.errors?.[gi] ?? null;
              const color = SERIES_COLORS[si % SERIES_COLORS.length];
              const key = `${group}:${s.label}`;
              // Past this fraction of the axis there is no room to the right
              // of the bar for its label, so the label goes inside it.
              const inside = value != null && value / upper > 0.58;
              if (value == null) {
                return (
                  <div key={key} className="flex h-6 items-center text-[11px] text-muted">
                    <span className="pl-1">no result</span>
                  </div>
                );
              }
              return (
                <div
                  key={key}
                  tabIndex={0}
                  onPointerEnter={() => setHover(key)}
                  onPointerLeave={() => setHover(null)}
                  onFocus={() => setHover(key)}
                  onBlur={() => setHover(null)}
                  aria-label={`${group}, ${s.label}: ${formatValue(value)}${error != null ? ` plus or minus ${formatValue(error)}` : ""}`}
                  className="relative flex h-6 items-center rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-brand-400"
                >
                  <div
                    className="h-3.5 rounded-r-[4px] transition-[filter] duration-150"
                    style={{
                      width: pct(value),
                      background: color,
                      filter: hover === key ? "brightness(1.18)" : undefined,
                    }}
                  />
                  {error != null && error > 0 && (
                    // Whisker: +/- one standard deviation across folds, in the
                    // row's own coordinates so it lines up with the value axis.
                    <span
                      className="pointer-events-none absolute top-1/2 h-2.5 -translate-y-1/2 border-x-2 border-ink/60"
                      style={{
                        left: pct(Math.max(0, value - error)),
                        width: `${((Math.min(upper, value + error) - Math.max(0, value - error)) / upper) * 100}%`,
                      }}
                      aria-hidden
                    >
                      <span className="absolute top-1/2 right-0 left-0 h-0.5 -translate-y-1/2 bg-ink/40" />
                    </span>
                  )}
                  {/* A long bar leaves no room to the right of it, so its
                      label moves inside the bar's end rather than running off
                      the plot. Inside, it sits on a surface-coloured chip
                      rather than straight on the fill: white on the orange
                      series is only 3.9:1, which fails small-text contrast,
                      and ink-on-surface holds whatever colour the series is.
                      The whisker extends past the bar end, so an inside label
                      never collides with it. */}
                  <span
                    className={`pointer-events-none absolute text-xs font-medium whitespace-nowrap text-ink tabular-nums ${
                      inside ? "rounded bg-surface/95 px-1.5 py-px ring-1 ring-line/70 ring-inset" : ""
                    }`}
                    style={
                      inside
                        ? { right: `calc(100% - ${pct(value)} + 0.375rem)` }
                        : { left: `calc(${pct(value)} + 0.5rem)` }
                    }
                  >
                    {formatValue(value)}
                    {error != null && <span className="text-muted"> ± {formatValue(error)}</span>}
                    <span className="ml-1.5 text-muted">{s.label}</span>
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}
