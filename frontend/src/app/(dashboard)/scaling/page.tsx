"use client";

import { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { FileText, Printer } from "lucide-react";
import { RequirePermission } from "@/components/RequirePermission";
import { Alert, Button, Card, EmptyState, PageHeader, PageLoader, Select } from "@/components/ui";
import { formatBasePairs, formatJsonValue, humanizeKey } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { defaultRun } from "@/lib/runs";
import type { ScalingBlock } from "@/lib/types";
import { p8Service } from "@/services/p8";

/* The dimensions the comparison is organised by.
 *
 * `reference` and `this_run` in scaling_decisions.json are free-form blocks
 * with different key sets, so a plain key-by-key diff would not line up. Each
 * row below names the keys from either side that describe the same dimension,
 * and the `reason` key whose prose justifies the change. Any key not claimed
 * by a row is still shown, under "Other fields", so nothing on disk is hidden
 * by this page's choice of rows. */
interface RowSpec {
  label: string;
  referenceKeys: string[];
  thisRunKeys: string[];
  reason?: string;
  /** Keys whose values read better in a unit than as a bare number. */
  format?: (key: string, value: unknown) => string;
}

const bpFormat = (key: string, value: unknown) =>
  key.endsWith("_bp") && typeof value === "number" ? formatBasePairs(value) : formatJsonValue(value);

const ROWS: RowSpec[] = [
  { label: "Hardware", referenceKeys: ["hardware"], thisRunKeys: ["hardware"] },
  {
    label: "Effective batch size",
    referenceKeys: ["effective_batch_size", "gpu_memory_MiB_per_gpu"],
    thisRunKeys: ["effective_batch_size"],
    reason: "batch_size",
  },
  {
    label: "Training length",
    referenceKeys: ["steps_per_epoch", "hours_per_epoch"],
    thisRunKeys: ["max_steps"],
    reason: "steps",
  },
  {
    label: "Corpus",
    referenceKeys: ["corpus"],
    thisRunKeys: ["corpus_windows", "corpus_bp", "training_items"],
    reason: "corpus",
    format: bpFormat,
  },
  { label: "Numerical precision", referenceKeys: [], thisRunKeys: ["precision"], reason: "precision" },
  { label: "Framework", referenceKeys: [], thisRunKeys: [], reason: "framework" },
  { label: "k-mer size", referenceKeys: [], thisRunKeys: ["kmer"] },
  { label: "MLM accuracy", referenceKeys: ["mlm_accuracy_plateau"], thisRunKeys: [] },
];

function ScalingReport() {
  const params = useSearchParams();
  const runs = useFetch(["runs"], () => p8Service.runs());
  const [selected, setSelected] = useState<string | null>(null);
  const run = selected ?? params.get("run") ?? defaultRun(runs.data)?.name ?? null;

  const scaling = useFetch(run ? ["scaling", run] : null, () => p8Service.scaling(run!));

  if (runs.error) return <Alert>{runs.error.message}</Alert>;
  if (!runs.data) return <PageLoader />;

  if (runs.data.length === 0) {
    return (
      <>
        <PageHeader title="Scaling decisions" />
        <Card>
          <EmptyState icon={FileText} title="No runs on disk">
            This page renders a run&apos;s <code>scaling_decisions.json</code>. None was found under the backend&apos;s
            configured <code>P8_RUNS_DIR</code>.
          </EmptyState>
        </Card>
      </>
    );
  }

  const decisions = scaling.data?.decisions ?? null;

  return (
    <>
      <PageHeader
        eyebrow="Documented record"
        title="Scaling decisions"
        description={
          <>
            Every reduction from the published configuration, with the reason for it. The supervisor&apos;s written
            approval requires this record, so the page is laid out to be printed and filed as it stands.
          </>
        }
        actions={
          <div className="print-hide flex flex-wrap items-center gap-2">
            {runs.data.length > 1 && (
              <Select
                aria-label="Run"
                value={run ?? ""}
                onChange={(e) => setSelected(e.target.value)}
                className="min-w-48"
              >
                {runs.data.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name}
                  </option>
                ))}
              </Select>
            )}
            <Button variant="secondary" onClick={() => window.print()}>
              <Printer className="size-4" /> Print
            </Button>
          </div>
        }
      />

      {/* Printed, the page needs to say what it is about without the sidebar. */}
      <div className="mb-6 hidden print:block">
        <p className="text-sm">
          <strong>Run:</strong> {run} · <strong>Printed:</strong> {new Date().toLocaleString()}
        </p>
      </div>

      {scaling.error && <Alert>{scaling.error.message}</Alert>}
      {!scaling.data && <PageLoader />}

      {scaling.data && !decisions && (
        <Card>
          <EmptyState icon={FileText} title="No scaling_decisions.json in this run">
            The run directory <code>{run}</code> has no <code>scaling_decisions.json</code>. The training script writes
            it alongside the history; a run from before that was added will not have one.
          </EmptyState>
        </Card>
      )}

      {decisions && (
        <div className="space-y-6">
          <ComparisonTable decisions={decisions} run={run!} />
          <OtherFields decisions={decisions} />
        </div>
      )}
    </>
  );
}

function ComparisonTable({ decisions, run }: { decisions: ScalingBlock; run: string }) {
  const { reference, this_run: thisRun, reasons } = decisions;
  const source = typeof reference.source === "string" ? reference.source : null;

  const rows = ROWS.map((spec) => ({
    spec,
    referenceValues: spec.referenceKeys.filter((k) => reference[k] != null).map((k) => [k, reference[k]] as const),
    thisRunValues: spec.thisRunKeys.filter((k) => thisRun[k] != null).map((k) => [k, thisRun[k]] as const),
    reason: spec.reason ? reasons[spec.reason] : undefined,
  })).filter((row) => row.referenceValues.length > 0 || row.thisRunValues.length > 0 || row.reason);

  return (
    <Card className="overflow-hidden">
      <div className="border-b border-line px-5 py-4 print-plain">
        <h2 className="text-sm font-semibold">Reference configuration against this run</h2>
        <p className="mt-1 text-sm text-muted">
          Left: the published setup. Middle: what <code className="text-xs">{run}</code> actually did. Right: why the
          change was made.
          {source && <> Reference figures are from {source}.</>}
        </p>
      </div>

      <div className="divide-y divide-line">
        {rows.map(({ spec, referenceValues, thisRunValues, reason }) => (
          <div
            key={spec.label}
            className="print-break-inside-avoid grid gap-x-6 gap-y-3 px-5 py-5 lg:grid-cols-[11rem_1fr_1fr_1.4fr]"
          >
            <p className="text-sm font-semibold text-ink">{spec.label}</p>

            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wider text-muted uppercase lg:hidden">Reference</p>
              {referenceValues.length === 0 ? (
                <p className="text-sm text-muted">
                  {spec.label === "Framework" ? "TensorFlow (as published)" : "not stated"}
                </p>
              ) : (
                <ul className="space-y-1 text-sm">
                  {referenceValues.map(([key, value]) => (
                    <li key={key}>
                      <span className="tabular-nums">{spec.format?.(key, value) ?? formatJsonValue(value)}</span>
                      <span className="block text-xs text-muted">{humanizeKey(key)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wider text-muted uppercase lg:hidden">This run</p>
              {thisRunValues.length === 0 ? (
                <p className="text-sm text-muted">
                  {spec.label === "Framework" ? "PyTorch" : spec.label === "MLM accuracy" ? "see the run detail" : "—"}
                </p>
              ) : (
                <ul className="space-y-1 text-sm">
                  {thisRunValues.map(([key, value]) => (
                    <li key={key}>
                      <span className="font-medium tabular-nums">
                        {spec.format?.(key, value) ?? formatJsonValue(value)}
                      </span>
                      <span className="block text-xs text-muted">{humanizeKey(key)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div>
              <p className="mb-1 text-[11px] font-semibold tracking-wider text-muted uppercase lg:hidden">Reason</p>
              {reason ? (
                <p className="text-sm leading-relaxed text-muted">{reason}</p>
              ) : (
                <p className="text-sm text-muted/70">No separate justification recorded for this row.</p>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Column headings sit at the bottom of the DOM but are shown at the top:
          on a narrow screen each cell carries its own label instead. */}
      <div className="sr-only">Columns: dimension, reference configuration, this run, reason.</div>
    </Card>
  );
}

/** Keys present on disk that no row above claimed, so the page hides nothing. */
function OtherFields({ decisions }: { decisions: ScalingBlock }) {
  const claimed = new Set(ROWS.flatMap((r) => [...r.referenceKeys, ...r.thisRunKeys]));
  claimed.add("source"); // rendered in the table's own caption
  const claimedReasons = new Set(ROWS.map((r) => r.reason).filter(Boolean) as string[]);

  const extraReference = Object.entries(decisions.reference).filter(([k]) => !claimed.has(k));
  const extraThisRun = Object.entries(decisions.this_run).filter(([k]) => !claimed.has(k));
  const extraReasons = Object.entries(decisions.reasons).filter(([k]) => !claimedReasons.has(k));

  if (extraReference.length + extraThisRun.length + extraReasons.length === 0) return null;

  return (
    <Card className="print-break-inside-avoid p-5">
      <h2 className="text-sm font-semibold">Other fields, as written</h2>
      <p className="mt-1 text-sm text-muted">
        Fields in <code className="text-xs">scaling_decisions.json</code> that the comparison above does not place in a
        row. They are shown here so this page never silently drops something the training script recorded.
      </p>
      <div className="mt-4 grid gap-6 lg:grid-cols-3">
        {[
          ["Reference", extraReference] as const,
          ["This run", extraThisRun] as const,
        ].map(([title, entries]) =>
          entries.length === 0 ? null : (
            <div key={title}>
              <p className="mb-2 text-[11px] font-semibold tracking-wider text-muted uppercase">{title}</p>
              <ul className="space-y-2 text-sm">
                {entries.map(([key, value]) => (
                  <li key={key}>
                    <span className="tabular-nums">{formatJsonValue(value)}</span>
                    <span className="block text-xs text-muted">{humanizeKey(key)}</span>
                  </li>
                ))}
              </ul>
            </div>
          ),
        )}
        {extraReasons.length > 0 && (
          <div>
            <p className="mb-2 text-[11px] font-semibold tracking-wider text-muted uppercase">Further reasons</p>
            <ul className="space-y-2.5 text-sm">
              {extraReasons.map(([key, value]) => (
                <li key={key}>
                  <span className="block text-xs font-medium text-ink">{humanizeKey(key)}</span>
                  <span className="leading-relaxed text-muted">{value}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </Card>
  );
}

export default function ScalingPage() {
  return (
    <RequirePermission permission="p8:read">
      {/* useSearchParams needs a Suspense boundary for static rendering. */}
      <Suspense fallback={<PageLoader />}>
        <ScalingReport />
      </Suspense>
    </RequirePermission>
  );
}
