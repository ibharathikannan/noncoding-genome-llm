"use client";

import { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Boxes, Dices, GitCompareArrows, Layers3, Snowflake, TrendingUp, Waves } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { GroupedBarChart } from "@/components/charts/BarChart";
import { ChartCard, LegendSwatch, REFERENCE_COLOR, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { RequirePermission } from "@/components/RequirePermission";
import {
  Alert,
  Badge,
  Card,
  DefinitionList,
  EmptyState,
  PageHeader,
  Takeaway,
  PageLoader,
  Select,
  Stat,
} from "@/components/ui";
import { formatCount, formatDelta, formatJsonValue, formatMetric, humanizeKey } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { defaultComparisonRun } from "@/lib/runs";
import type { PretrainedVsRandom } from "@/lib/types";
import { p8Service } from "@/services/p8";

/** The arms `finetune.py --compare-random` writes, in the order they are shown. */
/** One glyph per arm, so the stat row is scannable without reading labels. */
const ARM_ICONS: Record<string, LucideIcon> = {
  pretrained: Layers3,
  random_init: Dices,
  pretrained_frozen: Snowflake,
  cnn_1d: Waves,
  composition: Boxes,
};

const ARMS = [
  { key: "pretrained", label: "Pretrained encoder" },
  { key: "random_init", label: "Random init" },
  { key: "pretrained_frozen", label: "Pretrained, frozen" },
  { key: "cnn_1d", label: "1D CNN (scratch)" },
  { key: "composition", label: "Composition only" },
] as const;

/** The two arms the headline gain is the difference between.
 *
 * The verdict's spread must be pooled over exactly these, not over every arm
 * the file happens to carry: a noisy control that is not part of the subtraction
 * would widen the spread and make the gain look less measurable than it is.
 *
 * These are also the only two the chart draws. A five-hue categorical palette
 * on this one surface does not separate safely -- stepping a fifth slot in put
 * the orange/yellow pair at ΔE 9.8 for normal vision, under the 15 floor, so
 * two readers of the chart could not reliably tell two arms apart. The other
 * three arms are carried by the stat tiles and the table below the chart, where
 * identity is text rather than colour and nothing has to be distinguished by
 * hue at all.
 */
const GAIN_ARMS = ["pretrained", "random_init"] as const;

/** Metrics the aggregate block carries, in the order the page shows them. */
const METRICS = [
  { key: "f1", label: "F1" },
  { key: "auroc", label: "AUROC" },
  { key: "auprc", label: "AUPRC" },
  { key: "mcc", label: "MCC" },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall (Sn)" },
] as const;

function Comparison() {
  const params = useSearchParams();
  const runs = useFetch(["runs"], () => p8Service.runs());
  const [selected, setSelected] = useState<string | null>(null);
  const run = selected ?? params.get("run") ?? defaultComparisonRun(runs.data)?.name ?? null;

  const comparison = useFetch(run ? ["comparison", run] : null, () => p8Service.comparison(run!));

  if (runs.error) return <Alert>{runs.error.message}</Alert>;
  if (!runs.data) return <PageLoader />;

  const data = comparison.data;

  return (
    <>
      <PageHeader
        eyebrow="Downstream benchmark"
        title="Pretrained vs random init"
        description="Does pretraining help downstream? Every arm is cross-validated on identical folds."
        actions={
          runs.data.length > 1 && (
            <Select
              aria-label="Run"
              value={run ?? ""}
              onChange={(e) => setSelected(e.target.value)}
              className="min-w-48"
            >
              {runs.data.map((r) => (
                <option key={r.name} value={r.name}>
                  {r.name}
                  {r.has_comparison ? " — has result" : ""}
                </option>
              ))}
            </Select>
          )
        }
      />

      {comparison.error && <Alert>{comparison.error.message}</Alert>}
      {!data && !comparison.error && <PageLoader />}

      {data && (data.source_file === null ? <Waiting run={run!} data={data} /> : <Results data={data} />)}
    </>
  );
}

/** The expected state until the fine-tuning stage has been run. */
function Waiting({ run, data }: { run: string; data: PretrainedVsRandom }) {
  return (
    <div className="space-y-6">
      <Card>
        <EmptyState icon={GitCompareArrows} title="No comparison result for this run yet">
          This page renders the JSON that{" "}
          <code className="rounded bg-raised px-1.5 py-0.5 text-xs">scripts/finetune.py --compare-random --out</code>{" "}
          writes. Nothing of that shape is in the <code className="text-xs">{run}</code> run directory, so there is
          nothing to plot — the fine-tuning stage has not been run against this checkpoint.
        </EmptyState>
      </Card>

      <Card className="p-6">
        <h2 className="text-sm font-semibold">How to produce it</h2>
        <p className="mt-1.5 text-sm leading-relaxed text-muted">
          Run the fine-tuning script in the training project with both arms and an output path inside this run&apos;s
          directory. The dashboard picks the file up on the next load; no restart and no configuration change.
        </p>
        <pre className="scroll-thin mt-4 overflow-x-auto rounded-lg border border-line bg-canvas p-4 text-xs leading-relaxed">
          <code>{`python scripts/finetune.py \\
  --checkpoint runs/${run}/checkpoint.pt \\
  --compare-random \\
  --out runs/${run}/comparison.json`}</code>
        </pre>
        <p className="mt-3 text-xs leading-relaxed text-muted">
          Any <code>.json</code> file in the run directory with a <code>results</code> object is read, so the filename
          is free.
        </p>
      </Card>

      {/* The reference figures are worth showing even with no local result:
          they are what the local result will be read against. */}
      <ReferenceContext data={data} />
    </div>
  );
}

type Verdict = { kind: "clear" | "noise" | "none"; spread: number | null; hint: string };

/** Compare the gain to how much the folds disagree with each other.
 *
 * The pooled standard deviation of the two arms' per-fold F1 is the crudest
 * honest yardstick: a difference smaller than it has not been measured, it has
 * been guessed at. This deliberately refuses to report a "pass" on a gain the
 * data cannot support, because that is the number a reader will quote.
 */
function readVerdict(data: PretrainedVsRandom): Verdict {
  const gain = data.f1_gain;
  if (gain == null) return { kind: "none", spread: null, hint: "Needs both arms in the result file." };

  const stds = GAIN_ARMS.map((key) => data.arms[key]?.aggregate.f1?.std).filter(
    (s): s is number => s != null,
  );
  const spread = stds.length ? Math.sqrt(stds.reduce((sum, s) => sum + s * s, 0) / stds.length) : null;

  if (gain <= 0) {
    return {
      kind: "none",
      spread,
      hint: "Pretraining did not help on this run. Check the step count and that the checkpoint's k matches.",
    };
  }
  if (spread != null && gain < spread) {
    return {
      kind: "noise",
      spread,
      hint: `Smaller than the ${spread.toFixed(4)} spread between folds — not distinguishable from no effect.`,
    };
  }
  return { kind: "clear", spread, hint: "Larger than the spread between folds." };
}

function Results({ data }: { data: PretrainedVsRandom }) {
  const presentArms = ARMS.filter((arm) => data.arms[arm.key]);
  const chartArms = presentArms.filter((arm) => (GAIN_ARMS as readonly string[]).includes(arm.key));
  const metrics = METRICS.filter((metric) => presentArms.some((arm) => data.arms[arm.key]?.aggregate[metric.key]));
  const folds = presentArms.map((arm) => data.arms[arm.key]?.fold_count ?? 0).find((n) => n > 0);
  // A positive gain is not automatically a result. The fold-to-fold spread is
  // the yardstick: if the gain is smaller than the arms' pooled standard
  // deviation, the two arms are not distinguishable at this fold count and the
  // page must not call it a win.
  const verdict = readVerdict(data);

  return (
    <div className="space-y-6">
      <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="F1 gain from pretraining"
          icon={TrendingUp}
          value={formatDelta(data.f1_gain, 4)}
          tone={verdict.kind === "clear" ? "brand" : "ink"}
          hint={verdict.hint}
        />
        {presentArms.map((arm) => (
          <Stat
            key={arm.key}
            icon={ARM_ICONS[arm.key]}
            label={`${arm.label} F1`}
            value={formatMetric(data.arms[arm.key]?.aggregate.f1?.mean)}
            hint={
              data.arms[arm.key]?.aggregate.f1
                ? `± ${formatMetric(data.arms[arm.key]!.aggregate.f1!.std)} across folds`
                : undefined
            }
          />
        ))}
        <Stat
          label="Cross-validation"
          icon={GitCompareArrows}
          value={folds ? `${folds} folds` : "—"}
          hint={
            <>
              Result read from <code className="text-xs">{data.source_file}</code>
            </>
          }
        />
      </Card>

      {data.f1_gain != null &&
        (verdict.kind === "clear" ? (
          <Takeaway
            tone="good"
            label="Pretraining helped"
            details={
              <p>
                For scale, Supplementary Table S7 reports{" "}
                {formatDelta(
                  (data.reference_promoter_f1["TATA+"]?.pretrain_2ep ?? 0) -
                    (data.reference_promoter_f1["TATA+"]?.random_init ?? 0),
                  3,
                )}{" "}
                at 2 epochs on TATA+ at full scale — a different task size and a vastly larger pretraining corpus,
                so that is orientation rather than a like-for-like comparison.
              </p>
            }
          >
            Pretraining is worth <strong>{formatDelta(data.f1_gain, 4)}</strong> F1 over an identically shaped
            randomly initialised model — larger than the {formatMetric(verdict.spread, 4)} spread between folds.
          </Takeaway>
        ) : verdict.kind === "noise" ? (
          <Takeaway
            tone="warning"
            label="Not a win, and this page will not call it one"
            details={
              <>
                <p>
                  An effect smaller than its own measurement noise is not distinguishable from no effect at this
                  fold count, whichever way it points. Either arm could come out ahead on a different split.
                </p>
                <p>
                  Worth knowing: the paper&apos;s own gains on its two larger label sets are{" "}
                  {formatDelta(
                    (data.reference_promoter_f1["TATA-"]?.pretrain_32ep ?? 0) -
                      (data.reference_promoter_f1["TATA-"]?.random_init ?? 0),
                    3,
                  )}{" "}
                  and{" "}
                  {formatDelta(
                    (data.reference_promoter_f1["BOTH"]?.pretrain_32ep ?? 0) -
                      (data.reference_promoter_f1["BOTH"]?.random_init ?? 0),
                    3,
                  )}{" "}
                  F1 — the same order as this. The large gain the paper reports is on TATA+, its smallest set. So a
                  small gain here is consistent with the published result rather than at odds with it; what this run
                  has not done is reach the label-scarce regime where the effect is supposed to appear.
                </p>
              </>
            }
          >
            Pretraining is ahead by <strong>{formatDelta(data.f1_gain, 4)}</strong> F1, but the folds themselves
            vary by {formatMetric(verdict.spread, 4)}. The gain is smaller than the noise.
          </Takeaway>
        ) : (
          <Takeaway
            tone="warning"
            label="Pretraining did not help"
            details={
              <p>
                Before reading that as a finding, check the obvious causes: enough pretraining steps, the
                checkpoint&apos;s k matching this task&apos;s k, the encoder weights actually loading, and the task
                being learnable at all.
              </p>
            }
          >
            The pretrained arm is behind by {formatDelta(data.f1_gain, 4)} F1 on this run.
          </Takeaway>
        ))}

      <ChartCard
        title="Cross-validated metrics, pretrained vs random init"
        description="Mean across folds, with whiskers at ± one standard deviation. Bars start at zero; every metric on this axis runs 0–1. The chart draws the two arms the gain is measured between; the table carries every arm in the file."
        legend={
          <>
            {chartArms.map((arm, i) => (
              <LegendSwatch key={arm.key} color={SERIES_COLORS[i]}>
                {arm.label}
              </LegendSwatch>
            ))}
            {data.reference_promoter_f1["TATA+"] && (
              <LegendSwatch color={REFERENCE_COLOR} dashed>
                S7 TATA+ at 32ep (full scale)
              </LegendSwatch>
            )}
          </>
        }
        note={
          <>
            MCC and AUROC are reported alongside F1 on purpose: the paper reports F1 and AUROC, the supervisor&apos;s
            group reports Sn/Sp/Acc/MCC, and quoting both makes the two literatures comparable. The dashed rule is the
            published TATA+ F1 at 32 pretraining epochs, shown for scale only — it was measured on a different task
            size with a far larger pretraining corpus.
          </>
        }
        table={
          <table className={dataTableClass}>
            <thead>
              <tr>
                <th>Metric</th>
                {presentArms.map((arm) => (
                  <th key={arm.key}>{arm.label}</th>
                ))}
                <th>Difference</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((metric) => {
                const pre = data.arms.pretrained?.aggregate[metric.key];
                const rnd = data.arms.random_init?.aggregate[metric.key];
                return (
                  <tr key={metric.key}>
                    <td>{metric.label}</td>
                    {presentArms.map((arm) => {
                      const stat = data.arms[arm.key]?.aggregate[metric.key];
                      return (
                        <td key={arm.key}>
                          {stat ? `${formatMetric(stat.mean)} ± ${formatMetric(stat.std)}` : "—"}
                        </td>
                      );
                    })}
                    <td>{pre && rnd ? formatDelta(pre.mean - rnd.mean) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        }
      >
        <GroupedBarChart
          groups={metrics.map((m) => m.label)}
          max={1}
          formatValue={(v) => v.toFixed(3)}
          referenceAt={
            data.reference_promoter_f1["TATA+"]
              ? { value: data.reference_promoter_f1["TATA+"].pretrain_32ep, label: "S7 TATA+ 32ep" }
              : undefined
          }
          series={chartArms.map((arm) => ({
            label: arm.label,
            values: metrics.map((m) => data.arms[arm.key]?.aggregate[m.key]?.mean ?? null),
            errors: metrics.map((m) => data.arms[arm.key]?.aggregate[m.key]?.std ?? null),
          }))}
        />
      </ChartCard>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-6">
          <h2 className="text-sm font-semibold">Fine-tuning configuration</h2>
          <p className="mt-1 text-sm text-muted">
            The <code className="text-xs">config</code> block from{" "}
            <code className="text-xs">{data.source_file}</code>, as the script wrote it.
          </p>
          <div className="mt-4">
            {Object.keys(data.config).length > 0 ? (
              <DefinitionList
                rows={Object.entries(data.config).map(([key, value]) => [
                  humanizeKey(key),
                  <span key={key} className="font-mono text-xs break-all">
                    {formatJsonValue(value)}
                  </span>,
                ])}
              />
            ) : (
              <p className="text-sm text-muted">The result file records no configuration block.</p>
            )}
          </div>
        </Card>
        <ReferenceContext data={data} />
      </div>
    </div>
  );
}

/** Supplementary Table S7, as the yardstick this comparison is read against. */
function ReferenceContext({ data }: { data: PretrainedVsRandom }) {
  const tasks = Object.keys(data.reference_promoter_f1);
  if (tasks.length === 0) return null;

  return (
    <Card className="p-6">
      <h2 className="text-sm font-semibold">What the paper found (Table S7)</h2>
      <p className="mt-1 text-sm leading-relaxed text-muted">
        The benefit lands almost entirely on the smallest labelled set. That is why this comparison matters more than
        its absolute numbers: the question is whether a small-corpus checkpoint reproduces the <em>shape</em> of that
        effect.
      </p>
      <table className={`${dataTableClass} mt-4`}>
        <thead>
          <tr>
            <th>Set</th>
            <th>Positives</th>
            <th>Random</th>
            <th>+32ep</th>
            <th>Gain</th>
          </tr>
        </thead>
        <tbody>
          {tasks.map((task) => {
            const row = data.reference_promoter_f1[task]!;
            const gain = row.pretrain_32ep - row.random_init;
            return (
              <tr key={task}>
                <td>{task}</td>
                <td>{formatCount(row.n_positive)}</td>
                <td>{formatMetric(row.random_init, 3)}</td>
                <td>{formatMetric(row.pretrain_32ep, 3)}</td>
                <td>
                  {task === "TATA+" ? (
                    <Badge tone="brand">{formatDelta(gain, 3)}</Badge>
                  ) : (
                    <span className="text-muted">{formatDelta(gain, 3)}</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Card>
  );
}

export default function ComparisonPage() {
  return (
    <RequirePermission permission="p8:read">
      {/* useSearchParams needs a Suspense boundary for static rendering. */}
      <Suspense fallback={<PageLoader />}>
        <Comparison />
      </Suspense>
    </RequirePermission>
  );
}
