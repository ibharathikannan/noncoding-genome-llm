"use client";

/**
 * Sequence rendering and the composition features the paper's baselines use.
 *
 * Bases are coloured by the convention readers know from genome browsers, but
 * the letter itself always carries the information -- the colour is a second
 * cue, never the only one, so the block stays readable in greyscale, in print
 * and for a colour-blind reader.
 */

export const BASE_CLASS: Record<string, string> = {
  A: "text-base-a",
  C: "text-base-c",
  G: "text-base-g",
  T: "text-base-t",
  N: "text-base-n",
};

/** FASTA header lines and whitespace stripped; everything upper-cased. */
export function cleanSequence(raw: string): string {
  return raw
    .split(/\r?\n/)
    .filter((line) => !line.trimStart().startsWith(">"))
    .join("")
    .replace(/\s+/g, "")
    .toUpperCase();
}

export const VALID_BASES = new Set(["A", "C", "G", "T", "N"]);

export function invalidBases(seq: string): string[] {
  return [...new Set([...seq].filter((c) => !VALID_BASES.has(c)))];
}

export interface Composition {
  length: number;
  gc: number;
  /** Observed/expected CpG, the second feature of the composition baseline. */
  cpgOE: number;
  counts: Record<string, number>;
}

/**
 * GC fraction and CpG observed/expected -- Eq. (1) of the paper. These two
 * numbers, plus the 64 3-mer frequencies, are the whole feature set that
 * matches a published ensemble on this benchmark.
 */
export function composition(seq: string): Composition {
  const counts: Record<string, number> = { A: 0, C: 0, G: 0, T: 0, N: 0 };
  for (const ch of seq) if (ch in counts) counts[ch] += 1;
  const length = seq.length;
  const gc = length ? (counts.G + counts.C) / length : 0;
  let cg = 0;
  for (let i = 0; i + 1 < length; i += 1) if (seq[i] === "C" && seq[i + 1] === "G") cg += 1;
  // epsilon mirrors the paper: keeps the ratio finite when a window has no C or G.
  const cpgOE = (cg * length) / (counts.C * counts.G + 1e-9);
  return { length, gc, cpgOE, counts };
}

/** The sequence as coloured monospace, wrapped in fixed-width rows. */
export function SequenceBlock({ seq, perRow = 60 }: { seq: string; perRow?: number }) {
  if (!seq) return null;
  const rows: string[] = [];
  for (let i = 0; i < seq.length; i += perRow) rows.push(seq.slice(i, i + perRow));
  const pad = String(seq.length).length;

  return (
    <div className="scroll-thin overflow-x-auto rounded-lg bg-raised p-3 ring-1 ring-line ring-inset">
      <pre className="font-mono text-[0.78rem] leading-[1.55]">
        {rows.map((row, r) => (
          <div key={r} className="whitespace-pre">
            <span className="mr-3 inline-block text-right tabular-nums text-muted select-none" style={{ width: `${pad}ch` }}>
              {r * perRow + 1}
            </span>
            {[...row].map((base, i) => (
              <span key={i} className={BASE_CLASS[base] ?? "text-ink"}>
                {base}
              </span>
            ))}
          </div>
        ))}
      </pre>
    </div>
  );
}

/** A compact A/C/G/T legend, so the colouring is explained where it is used. */
export function BaseLegend() {
  return (
    <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted">
      {(["A", "C", "G", "T"] as const).map((b) => (
        <span key={b} className="inline-flex items-center gap-1">
          <span className={`font-mono font-semibold ${BASE_CLASS[b]}`}>{b}</span>
        </span>
      ))}
      <span>— colour repeats the letter; it never carries information on its own.</span>
    </p>
  );
}
