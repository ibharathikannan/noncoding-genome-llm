"use client";

import { use } from "react";
import { GitCompareArrows, SlidersHorizontal } from "lucide-react";
import { LineChart } from "@/components/charts/LineChart";
import { ChartCard, LegendSwatch, REFERENCE_COLOR, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { RequirePermission } from "@/components/RequirePermission";
import {
  Alert,
  Badge,
  Card,
  DefinitionList,
  LinkButton,
  PageHeader,
  PageLoader,
  Stat,
} from "@/components/ui";
import {
  formatBytes,
  formatCount,
  formatDuration,
  formatEpochSeconds,
  formatJsonValue,
  formatMetric,
  humanizeKey,
} from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { p8Service } from "@/services/p8";

function Detail({ name }: { name: string }) {
  const { data, error } = useFetch(["run", name], () => p8Service.run(name));

  if (error) return <Alert>{error.status === 404 ? `No run named "${name}".` : error.message}</Alert>;
  if (!data) return <PageLoader />;

  const steps = data.history.map((p) => p.step);
  const stepLabel = (v: number) => formatCount(v);

  return (
    <>
      <PageHeader
        eyebrow="Pretraining run"
        title={data.name}
        description={
          <>
            {data.eval_checkpoints} eval checkpoint{data.eval_checkpoints === 1 ? "" : "s"}
            {data.kmer != null && <> · k={data.kmer}</>}
            {data.stride != null && <> · stride {data.stride}</>}
            {data.sequence_bp != null && <> · {formatCount(data.sequence_bp)} bp windows</>}
          </>
        }
        actions={
          <div className="flex flex-wrap gap-2">
            <LinkButton href={`/scaling?run=${encodeURIComponent(data.name)}`} variant="secondary">
              <SlidersHorizontal className="size-4" /> Scaling decisions
            </LinkButton>
            <LinkButton href={`/comparison?run=${encodeURIComponent(data.name)}`} variant="secondary">
              <GitCompareArrows className="size-4" /> Pretrained vs random
            </LinkButton>
          </div>
        }
      />

      <div className="space-y-6">
        <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            label="Final eval MLM accuracy"
            value={formatMetric(data.final_eval_mlm_accuracy)}
            tone="brand"
            hint={
              data.reference_mlm_accuracy != null ? (
                <>
                  Paper plateau at k={data.kmer}: {formatMetric(data.reference_mlm_accuracy, 3)} (Table S5, 4×V100)
                </>
              ) : undefined
            }
          />
          <Stat label="Final train MLM accuracy" value={formatMetric(data.final_train_mlm_accuracy)} />
          <Stat
            label="Steps"
            value={formatCount(data.last_step)}
            hint={
              <>
                {data.max_steps != null && <>of {formatCount(data.max_steps)} configured</>}
                {data.corpus_passes != null && (
                  <>
                    {data.max_steps != null && " · "}
                    <strong className="font-medium text-ink">{data.corpus_passes.toFixed(1)}×</strong> over the corpus
                  </>
                )}
              </>
            }
          />
          <Stat
            label="Wall-clock"
            value={formatDuration(data.wall_clock_s)}
            hint={
              data.effective_batch_size != null ? `Effective batch ${data.effective_batch_size}` : undefined
            }
          />
        </Card>

        <ChartCard
          title="MLM accuracy"
          description="Masked-language-model accuracy against training step: the fraction of masked k-mers predicted correctly."
          legend={
            <>
              <LegendSwatch color={SERIES_COLORS[0]}>Train</LegendSwatch>
              <LegendSwatch color={SERIES_COLORS[1]}>Eval (held out)</LegendSwatch>
              {data.reference_mlm_accuracy != null && (
                <LegendSwatch color={REFERENCE_COLOR} dashed>
                  Paper plateau, k={data.kmer}
                </LegendSwatch>
              )}
            </>
          }
          note={
            data.reference_mlm_accuracy != null ? (
              <>
                Reference value: <strong>{formatMetric(data.reference_mlm_accuracy, 3)}</strong> at k={data.kmer},
                Supplementary Table S5 — the plateau on 4×V100 over the full hg19 corpus (&gt;180 million training
                records). This run trains on a small fraction of that for{" "}
                {formatCount(data.last_step)} steps, so the level is not comparable; the slope is.
                {data.corpus_passes != null && data.training_items != null && (
                  <>
                    {" "}
                    The gap is not undertraining: {formatCount(data.last_step)} steps at effective batch{" "}
                    {data.effective_batch_size} over {formatCount(data.training_items)} training items is{" "}
                    <strong>{data.corpus_passes.toFixed(1)} full passes over this run&apos;s corpus</strong>. The
                    corpus is the smaller thing here, not the training.
                  </>
                )}
              </>
            ) : undefined
          }
          table={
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
                {data.history.map((point) => (
                  <tr key={point.step}>
                    <td>{formatCount(point.step)}</td>
                    <td>{formatMetric(point.train_mlm_accuracy)}</td>
                    <td>{formatMetric(point.eval_mlm_accuracy)}</td>
                    <td>{point.elapsed_s?.toFixed(1) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          }
        >
          <LineChart
            xLabel="step"
            yLabel="MLM accuracy"
            yZeroBased
            formatX={stepLabel}
            formatY={(v) => v.toFixed(2)}
            series={[
              { label: "Train", points: data.history.map((p) => ({ x: p.step, y: p.train_mlm_accuracy })) },
              { label: "Eval (held out)", points: data.history.map((p) => ({ x: p.step, y: p.eval_mlm_accuracy })) },
            ]}
            referenceLines={
              data.reference_mlm_accuracy != null
                ? [{ y: data.reference_mlm_accuracy, label: `paper plateau ${formatMetric(data.reference_mlm_accuracy, 3)}` }]
                : []
            }
          />
        </ChartCard>

        {/* A second chart rather than a second y-axis: loss and accuracy are
            different measures on different scales. */}
        <ChartCard
          title="Masked-LM loss"
          description="Cross-entropy on the masked positions, in nats. Lower is better; there is no published per-step curve to compare against."
          legend={
            <>
              <LegendSwatch color={SERIES_COLORS[0]}>Train</LegendSwatch>
              <LegendSwatch color={SERIES_COLORS[1]}>Eval (held out)</LegendSwatch>
            </>
          }
          note={
            <>
              No reference value: the paper reports accuracy at the plateau, not a loss curve. Chance for a k=
              {data.kmer ?? "?"} vocabulary of {data.kmer ? 4 ** data.kmer : "4^k"} k-mers is about{" "}
              {data.kmer ? Math.log(4 ** data.kmer).toFixed(2) : "ln(4^k)"} nats, which is where an untrained model
              starts.
            </>
          }
          table={
            <table className={dataTableClass}>
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Train loss</th>
                  <th>Eval loss</th>
                </tr>
              </thead>
              <tbody>
                {data.history.map((point) => (
                  <tr key={point.step}>
                    <td>{formatCount(point.step)}</td>
                    <td>{formatMetric(point.train_loss)}</td>
                    <td>{formatMetric(point.eval_loss)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          }
        >
          <LineChart
            xLabel="step"
            yLabel="loss (nats)"
            formatX={stepLabel}
            formatY={(v) => v.toFixed(2)}
            series={[
              { label: "Train", points: data.history.map((p) => ({ x: p.step, y: p.train_loss })) },
              { label: "Eval (held out)", points: data.history.map((p) => ({ x: p.step, y: p.eval_loss })) },
            ]}
          />
        </ChartCard>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card className="p-6">
            <h2 className="text-sm font-semibold">Model configuration</h2>
            <p className="mt-1 text-sm text-muted">
              The <code className="text-xs">LogoConfig</code> this run was built from, as written to{" "}
              <code className="text-xs">model_config.json</code>.
            </p>
            <div className="mt-4">
              {data.model_config_json ? (
                <DefinitionList
                  rows={Object.entries(data.model_config_json).map(([key, value]) => [
                    humanizeKey(key),
                    <span key={key} className="font-mono text-xs tabular-nums">
                      {formatJsonValue(value)}
                    </span>,
                  ])}
                />
              ) : (
                <p className="text-sm text-muted">No model_config.json in this run directory.</p>
              )}
            </div>
          </Card>

          <Card className="p-6">
            <h2 className="text-sm font-semibold">Artefacts</h2>
            <p className="mt-1 text-sm text-muted">
              Files in the run directory. The checkpoint&apos;s weights are never loaded here — this backend reads its
              file metadata only.
            </p>
            <div className="mt-4">
              <DefinitionList
                rows={[
                  ["history.json", `${data.eval_checkpoints} eval checkpoint${data.eval_checkpoints === 1 ? "" : "s"}`],
                  [
                    "checkpoint.pt",
                    data.checkpoint ? (
                      <>
                        {formatBytes(data.checkpoint.bytes)}
                        <span className="block text-xs text-muted">
                          written {formatEpochSeconds(data.checkpoint.modified_at)}
                        </span>
                      </>
                    ) : (
                      <span className="text-muted">not present</span>
                    ),
                  ],
                  [
                    "Comparison results",
                    data.comparison_files.length > 0 ? (
                      <ul className="space-y-1">
                        {data.comparison_files.map((file) => (
                          <li key={file} className="font-mono text-xs">
                            {file}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <span className="text-muted">
                        none yet — written by <code className="text-xs">finetune.py --compare-random --out</code>
                      </span>
                    ),
                  ],
                  [
                    "Steps covered",
                    steps.length > 0 ? (
                      <span className="tabular-nums">
                        {formatCount(steps[0])} → {formatCount(steps[steps.length - 1])}
                      </span>
                    ) : null,
                  ],
                ]}
              />
            </div>
            {!data.has_comparison && (
              <p className="mt-4">
                <Badge tone="neutral">fine-tuning stage not run yet</Badge>
              </p>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}

export default function RunDetailPage({ params }: { params: Promise<{ name: string }> }) {
  const { name } = use(params);
  return (
    <RequirePermission permission="p8:read">
      <Detail name={decodeURIComponent(name)} />
    </RequirePermission>
  );
}
