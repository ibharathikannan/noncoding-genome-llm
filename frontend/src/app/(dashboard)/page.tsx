"use client";

import Link from "next/link";
import { ArrowRight, FlaskConical, Ruler, ShieldAlert, SlidersHorizontal } from "lucide-react";
import { LineChart } from "@/components/charts/LineChart";
import { ChartCard, LegendSwatch, REFERENCE_COLOR, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { Alert, Badge, Card, ChartSkeleton, EmptyState, LinkButton, PageHeader, Stat } from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { formatCount, formatDuration, formatMetric } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { defaultRun } from "@/lib/runs";
import type { RunSummary } from "@/lib/types";
import { p8Service } from "@/services/p8";

/** The landing page: where the project stands, and the newest run's curve. */
export default function OverviewPage() {
  const { user, can } = useAuth();
  const allowed = can("p8:read");

  const runs = useFetch(allowed ? ["runs"] : null, () => p8Service.runs());
  // Not simply runs.data[0]: an empty run directory sorts newest of all.
  const latestName = defaultRun(runs.data)?.name;
  const latest = useFetch(latestName ? ["run", latestName] : null, () => p8Service.run(latestName!));
  const ceiling = useFetch(allowed ? ["ceiling"] : null, () => p8Service.ceiling());

  return (
    <>
      <PageHeader
        title={`Welcome, ${user?.full_name.split(" ")[0] ?? "there"}`}
        description="P8 — a PyTorch re-implementation of LOGO (Yang et al. 2022) at reduced scale on a single 8 GB RTX 5060. This dashboard reads the training project's own run files; nothing here is copied or retyped."
      />

      {!allowed ? (
        <Card>
          <EmptyState icon={ShieldAlert} title="No access to the research pages yet">
            Your role doesn&apos;t include the <code className="rounded bg-raised px-1.5 py-0.5 text-xs">p8:read</code>{" "}
            permission. An administrator can grant it by assigning you the <strong>researcher</strong> role.
          </EmptyState>
        </Card>
      ) : (
        <div className="space-y-6">
          {runs.error && <Alert>{runs.error.message}</Alert>}

          <ProjectState runs={runs.data} loading={runs.loading} ceilingHeadline={ceiling.data?.observed_eval_mlm_accuracy} />

          {runs.data && runs.data.length === 0 && (
            <Card>
              <EmptyState icon={FlaskConical} title="No runs on disk">
                The backend found no run directories under its configured <code>P8_RUNS_DIR</code>. Point it at the
                training project&apos;s <code>runs/</code> directory, or mount that directory into the container.
              </EmptyState>
            </Card>
          )}

          {latestName && (
            <ChartCard
              title={`Latest run — ${latestName}`}
              description="Masked-language-model accuracy against training step, train and held-out eval."
              legend={
                <>
                  <LegendSwatch color={SERIES_COLORS[0]}>Train MLM accuracy</LegendSwatch>
                  <LegendSwatch color={SERIES_COLORS[1]}>Eval MLM accuracy</LegendSwatch>
                  {latest.data?.reference_mlm_accuracy != null && (
                    <LegendSwatch color={REFERENCE_COLOR} dashed>
                      Paper plateau, k={latest.data.kmer} (Table S5)
                    </LegendSwatch>
                  )}
                </>
              }
              note={
                latest.data?.reference_mlm_accuracy != null ? (
                  <>
                    The violet marker is the published plateau of{" "}
                    <strong>{formatMetric(latest.data.reference_mlm_accuracy, 3)}</strong> at k={latest.data.kmer}{" "}
                    (Supplementary Table S5), reached on 4×V100 over the full hg19 corpus. It sits far above anything
                    this run reaches, so it is pinned to the top of the axis rather than plotted inside it — drawing it
                    to scale would flatten the curve it is meant to give context to. The shape of that curve is what is
                    being read here, not its level.
                  </>
                ) : undefined
              }
              actions={
                <LinkButton href={`/runs/${encodeURIComponent(latestName)}`} variant="secondary" className="print-hide">
                  Run detail <ArrowRight className="size-3.5" />
                </LinkButton>
              }
              table={
                latest.data && (
                  <table className={dataTableClass}>
                    <thead>
                      <tr>
                        <th>Step</th>
                        <th>Train accuracy</th>
                        <th>Eval accuracy</th>
                        <th>Elapsed (s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {latest.data.history.map((point) => (
                        <tr key={point.step}>
                          <td>{formatCount(point.step)}</td>
                          <td>{formatMetric(point.train_mlm_accuracy)}</td>
                          <td>{formatMetric(point.eval_mlm_accuracy)}</td>
                          <td>{point.elapsed_s?.toFixed(1) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )
              }
            >
              {!latest.data ? (
                <ChartSkeleton />
              ) : (
                <LineChart
                  xLabel="step"
                  yLabel="MLM accuracy"
                  yZeroBased
                  formatX={(v) => formatCount(v)}
                  formatY={(v) => v.toFixed(2)}
                  series={[
                    {
                      label: "Train MLM accuracy",
                      points: latest.data.history.map((p) => ({ x: p.step, y: p.train_mlm_accuracy })),
                    },
                    {
                      label: "Eval MLM accuracy",
                      points: latest.data.history.map((p) => ({ x: p.step, y: p.eval_mlm_accuracy })),
                    },
                  ]}
                  referenceLines={
                    latest.data.reference_mlm_accuracy != null
                      ? [
                          {
                            y: latest.data.reference_mlm_accuracy,
                            label: `paper plateau ${formatMetric(latest.data.reference_mlm_accuracy, 3)}`,
                          },
                        ]
                      : []
                  }
                />
              )}
            </ChartCard>
          )}

          <div className="grid gap-6 lg:grid-cols-3">
            <NextCard
              icon={FlaskConical}
              href="/runs"
              title="Runs"
              body="Every pretraining run on disk, with its k, steps, effective batch, wall-clock and final accuracy."
            />
            <NextCard
              icon={SlidersHorizontal}
              href="/scaling"
              title="Scaling decisions"
              body="Reference against this run, each reduction with its reason. Printable for the supervisor's file."
            />
            <NextCard
              icon={Ruler}
              href="/ceiling"
              title="Local-context ceiling"
              body="What a count-based predictor reaches with no network at all, and why the paper's flat ~0.89 across k needs explaining."
            />
          </div>
        </div>
      )}
    </>
  );
}

/** The four figures that say where the project stands. A stat tile, not a chart. */
function ProjectState({
  runs,
  loading,
  ceilingHeadline,
}: {
  runs: RunSummary[] | undefined;
  loading: boolean;
  ceilingHeadline: number | undefined;
}) {
  const best = runs?.reduce<RunSummary | null>(
    (acc, run) =>
      run.final_eval_mlm_accuracy != null && (acc?.final_eval_mlm_accuracy ?? -1) < run.final_eval_mlm_accuracy
        ? run
        : acc,
    null,
  );
  const totalSteps = runs?.reduce((sum, run) => sum + (run.last_step ?? 0), 0);
  const totalTime = runs?.reduce((sum, run) => sum + (run.wall_clock_s ?? 0), 0);

  return (
    <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
      <Stat label="Runs on disk" value={loading && !runs ? "—" : formatCount(runs?.length ?? 0)} />
      <Stat
        label="Best eval MLM accuracy"
        value={formatMetric(best?.final_eval_mlm_accuracy)}
        tone="brand"
        hint={best ? `${best.name}, k=${best.kmer ?? "?"}` : undefined}
      />
      <Stat label="Steps trained" value={formatCount(totalSteps)} hint="Across every run in this directory." />
      <Stat
        label="Total GPU wall-clock"
        value={formatDuration(totalTime)}
        hint={
          ceilingHeadline != null ? (
            <>
              Above the 0.131 local-context ceiling <Badge tone="green">at {formatMetric(ceilingHeadline, 3)}</Badge>
            </>
          ) : undefined
        }
      />
    </Card>
  );
}

function NextCard({
  icon: Icon,
  href,
  title,
  body,
}: {
  icon: typeof FlaskConical;
  href: string;
  title: string;
  body: string;
}) {
  return (
    <Link
      href={href}
      className="group rounded-xl border border-line bg-surface p-5 shadow-card transition-colors hover:border-brand-700 hover:bg-raised"
    >
      <span className="flex size-10 items-center justify-center rounded-lg bg-brand-500/15 text-brand-300" aria-hidden>
        <Icon className="size-5" />
      </span>
      <h2 className="mt-4 flex items-center gap-1.5 text-sm font-semibold">
        {title}
        <ArrowRight className="size-3.5 text-muted transition-transform group-hover:translate-x-0.5" aria-hidden />
      </h2>
      <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
    </Link>
  );
}
