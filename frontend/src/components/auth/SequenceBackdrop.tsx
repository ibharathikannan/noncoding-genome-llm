/**
 * Decorative backdrop for the signed-out panel: a faint field of bases with a
 * double helix drifting through it.
 *
 * Deterministic on purpose -- the "random" bases come from a small integer
 * hash of the cell index, not Math.random(), so the server and client render
 * identical markup and React does not report a hydration mismatch.
 */

const BASES = ["A", "C", "G", "T"] as const;

const COLS = 16;
const ROWS = 22;
const CELL = 46;

/** Cheap deterministic scatter: same index always gives the same base. */
function baseFor(i: number): string {
  const h = (i * 2654435761) >>> 0;
  return BASES[(h >>> 13) % 4];
}

/** One strand of the helix: a sine wave down the full height. */
function strand(phase: number, width: number, height: number, amp: number): string {
  const steps = 48;
  const pts: string[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const y = t * height;
    const x = width / 2 + Math.sin(t * Math.PI * 4 + phase) * amp;
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return pts.join(" ");
}

export function SequenceBackdrop() {
  const w = COLS * CELL;
  const h = ROWS * CELL;
  const helixW = 150;
  const rungs = 26;

  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden>
      {/* base field */}
      <svg
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="xMidYMid slice"
        className="absolute inset-0 size-full"
        fill="none"
      >
        <g fontFamily="ui-monospace, monospace" fontSize="13" fill="rgb(255 255 255 / 0.05)">
          {Array.from({ length: ROWS }, (_, r) =>
            Array.from({ length: COLS }, (_, c) => (
              <text key={`${r}-${c}`} x={c * CELL + 12} y={r * CELL + 26}>
                {baseFor(r * COLS + c)}
              </text>
            )),
          )}
        </g>
      </svg>

      {/* helix, drifting down the right-hand edge */}
      <svg
        viewBox={`0 0 ${helixW} 900`}
        preserveAspectRatio="xMidYMid slice"
        className="absolute -top-24 -right-10 h-[140%] w-40 motion-safe:animate-[helix-drift_26s_linear_infinite]"
        fill="none"
      >
        {Array.from({ length: rungs }, (_, i) => {
          const t = i / (rungs - 1);
          const y = t * 900;
          const x1 = helixW / 2 + Math.sin(t * Math.PI * 4) * 40;
          const x2 = helixW / 2 + Math.sin(t * Math.PI * 4 + Math.PI) * 40;
          return (
            <line
              key={i}
              x1={x1}
              y1={y}
              x2={x2}
              y2={y}
              stroke="rgb(96 165 250 / 0.16)"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          );
        })}
        <polyline
          points={strand(0, helixW, 900, 40)}
          stroke="rgb(147 197 253 / 0.30)"
          strokeWidth="2"
          strokeLinecap="round"
        />
        <polyline
          points={strand(Math.PI, helixW, 900, 40)}
          stroke="rgb(96 165 250 / 0.22)"
          strokeWidth="2"
          strokeLinecap="round"
        />
      </svg>
    </div>
  );
}
