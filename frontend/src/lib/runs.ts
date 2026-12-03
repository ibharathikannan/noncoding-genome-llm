import type { RunSummary } from "@/lib/types";

/**
 * The run a page should show when nobody has picked one.
 *
 * Runs are listed newest first, but a directory that exists before the
 * training script has written anything into it is newest of all — defaulting
 * to it would greet everyone with an empty chart. So prefer the newest run
 * that actually has eval checkpoints, and fall back to the newest of any kind
 * so a directory of only-empty runs still selects something.
 */
export function defaultRun(runs: RunSummary[] | undefined): RunSummary | undefined {
  if (!runs || runs.length === 0) return undefined;
  return runs.find((run) => run.eval_checkpoints > 0) ?? runs[0];
}

/** As `defaultRun`, but prefer a run that already has a comparison result. */
export function defaultComparisonRun(runs: RunSummary[] | undefined): RunSummary | undefined {
  return runs?.find((run) => run.has_comparison) ?? defaultRun(runs);
}

/** A run directory that exists but has nothing in it yet. */
export function isEmptyRun(run: RunSummary): boolean {
  return run.eval_checkpoints === 0 && !run.has_checkpoint && run.kmer == null;
}
