"use client";

import Link from "next/link";
import { ChevronRight, FlaskConical } from "lucide-react";
import { RequirePermission } from "@/components/RequirePermission";
import { Alert, Badge, Card, EmptyState, PageHeader, Table, TableSkeleton, Td, Th } from "@/components/ui";
import { formatCount, formatDuration, formatMetric } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { isEmptyRun } from "@/lib/runs";
import { p8Service } from "@/services/p8";

function RunsTable() {
  const { data, error, loading } = useFetch(["runs"], () => p8Service.runs());

  return (
    <>
      <PageHeader
        title="Pretraining runs"
        description="Every run directory the backend can see, newest first. Each row is read from that run's own model_config.json, scaling_decisions.json and history.json."
      />

      <Card>
        {error && (
          <div className="p-4">
            <Alert>{error.message}</Alert>
          </div>
        )}
        {!data && loading && <TableSkeleton />}
        {data &&
          (data.length === 0 ? (
            <EmptyState icon={FlaskConical} title="No runs on disk">
              The backend found no run directories under its configured <code>P8_RUNS_DIR</code>. Point it at the
              training project&apos;s <code>runs/</code> directory (or mount that directory into the container) and
              reload.
            </EmptyState>
          ) : (
            <Table>
              <thead>
                <tr>
                  <Th>Run</Th>
                  <Th className="text-right">k</Th>
                  <Th className="text-right">Steps</Th>
                  <Th className="text-right">Effective batch</Th>
                  <Th className="text-right">Corpus passes</Th>
                  <Th className="text-right">Wall-clock</Th>
                  <Th className="text-right">Final train acc.</Th>
                  <Th className="text-right">Final eval acc.</Th>
                  <Th />
                </tr>
              </thead>
              <tbody>
                {data.map((run) => (
                  <tr key={run.name}>
                    <Td>
                      <Link
                        href={`/runs/${encodeURIComponent(run.name)}`}
                        className="font-medium text-ink hover:text-brand-300"
                      >
                        {run.name}
                      </Link>
                      <p className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-muted">
                        {isEmptyRun(run) ? (
                          <Badge tone="amber">directory empty — nothing written yet</Badge>
                        ) : (
                          <span>
                            {formatCount(run.eval_checkpoints)} eval checkpoint{run.eval_checkpoints === 1 ? "" : "s"}
                          </span>
                        )}
                        {run.sequence_bp != null && <span>· {formatCount(run.sequence_bp)} bp window</span>}
                        {run.has_checkpoint && <Badge tone="neutral">checkpoint</Badge>}
                        {run.has_comparison && <Badge tone="brand">comparison</Badge>}
                      </p>
                    </Td>
                    <Td className="text-right tabular-nums">{run.kmer ?? "—"}</Td>
                    <Td className="text-right tabular-nums">
                      {formatCount(run.last_step)}
                      {run.max_steps != null && run.last_step != null && run.last_step < run.max_steps && (
                        <span className="text-muted"> / {formatCount(run.max_steps)}</span>
                      )}
                    </Td>
                    <Td className="text-right tabular-nums">{run.effective_batch_size ?? "—"}</Td>
                    <Td className="text-right tabular-nums">
                      {run.corpus_passes != null ? `${run.corpus_passes.toFixed(1)}×` : "—"}
                    </Td>
                    <Td className="text-right tabular-nums text-muted">{formatDuration(run.wall_clock_s)}</Td>
                    <Td className="text-right tabular-nums">{formatMetric(run.final_train_mlm_accuracy)}</Td>
                    <Td className="text-right tabular-nums font-medium">
                      {formatMetric(run.final_eval_mlm_accuracy)}
                      {run.reference_mlm_accuracy != null && (
                        <span className="block text-xs font-normal text-muted">
                          paper {formatMetric(run.reference_mlm_accuracy, 3)}
                        </span>
                      )}
                    </Td>
                    <Td>
                      <Link
                        href={`/runs/${encodeURIComponent(run.name)}`}
                        className="flex justify-end text-muted hover:text-ink"
                        aria-label={`Open ${run.name}`}
                      >
                        <ChevronRight className="size-4" />
                      </Link>
                    </Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          ))}
      </Card>

      <p className="mt-4 text-xs leading-relaxed text-muted">
        &ldquo;Final eval acc.&rdquo; is the last held-out masked-language-model accuracy in the run&apos;s history.
        The paper figure beside it is the plateau at the same k from Supplementary Table S5, measured on 4×V100 over
        the full hg19 corpus — a different scale, shown for orientation rather than as a target.{" "}
        <strong className="font-medium text-ink">Corpus passes</strong> is steps × effective batch ÷ training items:
        read it before the accuracy column, because a run that has been over its corpus several times is not
        undertrained, however far below the reference figure it sits.
      </p>
    </>
  );
}

export default function RunsPage() {
  return (
    <RequirePermission permission="p8:read">
      <RunsTable />
    </RequirePermission>
  );
}
