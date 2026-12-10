/**
 * A faint base-pair ladder down the sidebar's trailing edge.
 *
 * Deliberately quiet: it sits behind the navigation at very low opacity and
 * carries no information, so it reads as texture rather than as a chart a user
 * might try to interpret. Deterministic for the same reason as
 * SequenceBackdrop -- a hash of the row index, never Math.random(), so server
 * and client markup agree and React reports no hydration mismatch.
 *
 * Static by design: the signed-out panel can afford a drifting helix, but a
 * working surface that someone reads all day should not move.
 */

const ROWS = 40;
const STEP = 26;
const AMP = 13;

/** Rung length varies with the helix phase, which is what reads as depth. */
function phaseAt(row: number): number {
  return Math.sin((row / ROWS) * Math.PI * 6);
}

export function SidebarMotif() {
  const h = ROWS * STEP;

  return (
    // The mask fades the ladder out well before the sidebar footer, so it
    // never competes with the credit text sitting there.
    <div
      className="pointer-events-none absolute inset-y-0 right-0 w-24 overflow-hidden
        [mask-image:linear-gradient(to_bottom,black_0%,black_52%,transparent_82%)]"
      aria-hidden
    >
      <svg viewBox={`0 0 60 ${h}`} preserveAspectRatio="xMidYMin slice" className="size-full" fill="none">
        <g stroke="currentColor" className="text-sidebar-ink" strokeLinecap="round">
          {Array.from({ length: ROWS }, (_, r) => {
            const p = phaseAt(r);
            const x1 = 30 - p * AMP;
            const x2 = 30 + p * AMP;
            const y = r * STEP + STEP / 2;
            return (
              <line
                key={r}
                x1={x1}
                x2={x2}
                y1={y}
                y2={y}
                strokeWidth={1.5}
                // The rungs nearest the viewer (widest) are a touch brighter,
                // which is what gives the ladder its twist.
                strokeOpacity={0.03 + Math.abs(p) * 0.045}
              />
            );
          })}
        </g>
        {/* The two backbones, fainter still. */}
        {[1, -1].map((dir) => (
          <path
            key={dir}
            d={Array.from({ length: ROWS + 1 }, (_, r) => {
              const x = 30 + dir * phaseAt(r) * AMP;
              const y = r * STEP;
              return `${r === 0 ? "M" : "L"}${x.toFixed(1)},${y}`;
            }).join(" ")}
            stroke="currentColor"
            className="text-brand-300"
            strokeOpacity={0.07}
            strokeWidth={1.5}
          />
        ))}
      </svg>
    </div>
  );
}
