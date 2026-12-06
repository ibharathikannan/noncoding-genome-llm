"use client";

import { GroupedBarChart } from "@/components/charts/BarChart";
import { LineChart } from "@/components/charts/LineChart";
import { ChartCard, LegendSwatch, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { RequirePermission } from "@/components/RequirePermission";
import { Alert, Badge, Card, PageHeader, PageLoader, Stat, Table, Takeaway, Td, Th } from "@/components/ui";
import { Clock, Gauge, TrendingDown, TrendingUp } from "lucide-react";
import { formatCount, formatDelta, formatMetric } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { ReferenceResults } from "@/lib/types";
import { p8Service } from "@/services/p8";

const CHROMATIN_FEATURES = [
  { key: "TF", label: "Transcription-factor binding" },
  { key: "DHS", label: "DNase I hypersensitive sites" },
  { key: "HM", label: "Histone marks" },
] as const;

const PROMOTER_ARMS = [
  { key: "random_init", label: "random init" },
  { key: "pretrain_2ep", label: "+2 epochs" },
  { key: "pretrain_32ep", label: "+32 epochs" },
] as const;

function Reference() {
  const { data, error } = useFetch(["reference"], () => p8Service.reference());

  if (error) return <Alert>{error.message}</Alert>;
  if (!data) return <PageLoader />;

  const ks = Object.keys(data.parameters_by_k)
    .map(Number)
    .sort((a, b) => a - b);

  // The headline the whole project turns on: the gain on the smallest labelled
  // set against the gain on the largest.
  const tataPlus = data.promoter_f1["TATA+"];
  const both = data.promoter_f1["BOTH"];
  const smallGain = tataPlus ? tataPlus.pretrain_32ep - tataPlus.random_init : null;
  const largeGain = both ? both.pretrain_32ep - both.random_init : null;

  return (
    <>
      <PageHeader
        eyebrow="Published figures"
        title="Reference results"
        description={data.citation}
      />

      <div className="space-y-6">
        <Alert tone="info">
          Nothing on this page is a result from this project: every number is the paper&apos;s, measured on{" "}
          {data.hardware} over the full hg19 corpus.
        </Alert>

        <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            label="Gain on TATA+ (n = 2,067)"
            icon={TrendingUp}
            value={formatDelta(smallGain, 3)}
            unit="F1"
            tone="brand"
            hint="Smallest labelled set, 32 pretraining epochs vs random init."
          />
          <Stat
            label="Gain on BOTH (n = 16,455)"
            icon={TrendingDown}
            value={formatDelta(largeGain, 3)}
            unit="F1"
            hint="Largest labelled set, same comparison."
          />
          <Stat
            label="MLM accuracy plateau"
            icon={Gauge}
            value={`${formatMetric(Math.min(...ks.map((k) => data.mlm_accuracy_plateau_by_k[k]!)), 3)}–${formatMetric(
              Math.max(...ks.map((k) => data.mlm_accuracy_plateau_by_k[k]!)),
              3,
            )}`}
            hint={`Across k = ${ks[0]}–${ks[ks.length - 1]} (Table S5). Near-flat, which is the open question.`}
          />
          <Stat
            label="Cost per pretraining epoch"
            icon={Clock}
            value={`${data.hours_per_epoch_by_k[ks[0]!]}–${data.hours_per_epoch_by_k[ks[ks.length - 1]!]}`}
            unit="h"
            hint={`On ${data.hardware}.`}
          />
        </Card>

        {/* The one thing to take away, said plainly rather than left to the chart. */}
        <Takeaway
          label="The headline, in the paper's own numbers"
          details={
            <p>
              On TATA+ (n = {formatCount(tataPlus?.n_positive)}) pretraining moves F1 from{" "}
              <strong>{formatMetric(tataPlus?.random_init, 3)}</strong> to{" "}
              <strong>{formatMetric(tataPlus?.pretrain_32ep, 3)}</strong>. On the combined set (n ={" "}
              {formatCount(both?.n_positive)}) the same pretraining is worth only{" "}
              <strong>{formatDelta(largeGain, 3)}</strong>. These figures are held as constants in the backend and
              shared with the training project&apos;s own <strong>REFERENCE_RESULTS</strong>, so the two always quote
              the same numbers.
            </p>
          }
        >
          Pretraining buys <strong>{formatDelta(smallGain, 3)}</strong> F1 on the smallest labelled set and only{" "}
          <strong>{formatDelta(largeGain, 3)}</strong> on the largest. That is the label-scarcity thesis of this
          project, stated in the published results.
        </Takeaway>

        <PromoterChart data={data} />
        <ChromatinChart data={data} />
        <ModelSizeTable data={data} />
      </div>
    </>
  );
}

/** Supplementary Table S7 — promoter F1, LOGO-5-mer. */
function PromoterChart({ data }: { data: ReferenceResults }) {
  const tasks = ["TATA+", "TATA-", "BOTH"].filter((task) => data.promoter_f1[task]);

  return (
    <ChartCard
      title="Promoter identification F1 (Supplementary Table S7, LOGO-5-mer)"
      description="F1 on each promoter set, with no pretraining and after 2 and 32 pretraining epochs. Bars start at zero; the axis is F1."
      legend={PROMOTER_ARMS.map((arm, i) => (
        <LegendSwatch key={arm.key} color={SERIES_COLORS[i]}>
          {arm.label}
        </LegendSwatch>
      ))}
      note={
        <>
          Read down the TATA+ group and then the BOTH group: the same pretraining is worth{" "}
          <strong>
            {formatDelta(
              (data.promoter_f1["TATA+"]?.pretrain_32ep ?? 0) - (data.promoter_f1["TATA+"]?.random_init ?? 0),
              3,
            )}
          </strong>{" "}
          on 2,067 positives and{" "}
          <strong>
            {formatDelta((data.promoter_f1.BOTH?.pretrain_32ep ?? 0) - (data.promoter_f1.BOTH?.random_init ?? 0), 3)}
          </strong>{" "}
          on 16,455. The y-axis here is F1, so a 0.08 move near 0.9 is a large one.
        </>
      }
      table={
        <table className={dataTableClass}>
          <thead>
            <tr>
              <th>Set</th>
              <th>Positives</th>
              {PROMOTER_ARMS.map((arm) => (
                <th key={arm.key}>{arm.label}</th>
              ))}
              <th>Gain at 32ep</th>
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => {
              const row = data.promoter_f1[task]!;
              return (
                <tr key={task}>
                  <td>{task}</td>
                  <td>{formatCount(row.n_positive)}</td>
                  {PROMOTER_ARMS.map((arm) => (
                    <td key={arm.key}>{formatMetric(row[arm.key], 3)}</td>
                  ))}
                  <td>{formatDelta(row.pretrain_32ep - row.random_init, 3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      }
    >
      <GroupedBarChart
        groups={tasks}
        groupNotes={tasks.map((task) => `n = ${formatCount(data.promoter_f1[task]!.n_positive)}`)}
        max={1}
        formatValue={(v) => v.toFixed(3)}
        series={PROMOTER_ARMS.map((arm) => ({
          label: arm.label,
          values: tasks.map((task) => data.promoter_f1[task]![arm.key] ?? null),
        }))}
      />
    </ChartCard>
  );
}

/** Supplementary Table S8 — chromatin feature AUROC by pretraining epochs. */
function ChromatinChart({ data }: { data: ReferenceResults }) {
  const epochs = Object.keys(data.chromatin_auroc)
    .map(Number)
    .sort((a, b) => a - b);
  const last = epochs[epochs.length - 1]!;
  const prev = epochs[epochs.length - 2]!;

  return (
    <ChartCard
      title="Chromatin feature AUROC by pretraining epochs (Supplementary Table S8)"
      description="Downstream AUROC against the number of pretraining epochs, for three chromatin prediction tasks."
      legend={CHROMATIN_FEATURES.map((feature, i) => (
        <LegendSwatch key={feature.key} color={SERIES_COLORS[i]}>
          {feature.key} — {feature.label}
        </LegendSwatch>
      ))}
      note={
        <>
          Most of the benefit arrives by 2 epochs, and {last} epochs is flat to slightly worse than {prev} on every
          task ({CHROMATIN_FEATURES.map((f) => `${f.key} ${formatMetric(data.chromatin_auroc[String(prev)]?.[f.key], 3)}→${formatMetric(data.chromatin_auroc[String(last)]?.[f.key], 3)}`).join(", ")}).
          That is the justification for short pretraining runs in this project: more epochs stop paying.
        </>
      }
      table={
        <table className={dataTableClass}>
          <thead>
            <tr>
              <th>Pretraining epochs</th>
              {CHROMATIN_FEATURES.map((f) => (
                <th key={f.key}>{f.key} AUROC</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {epochs.map((epoch) => (
              <tr key={epoch}>
                <td>{epoch}</td>
                {CHROMATIN_FEATURES.map((f) => (
                  <td key={f.key}>{formatMetric(data.chromatin_auroc[String(epoch)]?.[f.key], 3)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <LineChart
        xLabel="pretraining epochs"
        yLabel="AUROC"
        formatX={(v) => String(Math.round(v))}
        formatY={(v) => v.toFixed(2)}
        formatValue={(v) => v.toFixed(3)}
        series={CHROMATIN_FEATURES.map((feature) => ({
          label: `${feature.key} AUROC`,
          points: epochs.map((epoch) => ({ x: epoch, y: data.chromatin_auroc[String(epoch)]?.[feature.key] ?? null })),
        }))}
      />
    </ChartCard>
  );
}

/** Supplementary Tables S1 and S5 — size, cost and plateau by k. */
function ModelSizeTable({ data }: { data: ReferenceResults }) {
  const ks = Object.keys(data.parameters_by_k)
    .map(Number)
    .sort((a, b) => a - b);

  return (
    <Card>
      <div className="border-b border-line px-5 py-4">
        <h2 className="text-sm font-semibold">Model size, cost and MLM plateau by k (Tables S1 and S5)</h2>
        <p className="mt-1 text-sm text-muted">
          A 6-mer vocabulary has {formatCount(4 ** 6)} tokens against a 3-mer&apos;s {formatCount(4 ** 3)}, and costs{" "}
          {(data.hours_per_epoch_by_k[6]! / data.hours_per_epoch_by_k[3]!).toFixed(1)}× the time per epoch — yet the
          reported MLM accuracy barely moves. That is the discrepancy the local-context ceiling page examines.
        </p>
      </div>
      <Table>
        <thead>
          <tr>
            <Th>k</Th>
            <Th className="text-right">Vocabulary</Th>
            <Th className="text-right">Parameters</Th>
            <Th className="text-right">Hours / epoch</Th>
            <Th className="text-right">MLM accuracy plateau</Th>
          </tr>
        </thead>
        <tbody>
          {ks.map((k) => (
            <tr key={k}>
              <Td className="font-medium">
                {k}
                {k === 3 && (
                  <span className="ml-2">
                    <Badge tone="brand">used here</Badge>
                  </span>
                )}
                {k === 5 && (
                  <span className="ml-2">
                    <Badge tone="violet">S7 promoter arm</Badge>
                  </span>
                )}
              </Td>
              <Td className="text-right tabular-nums text-muted">{formatCount(4 ** k)}</Td>
              <Td className="text-right tabular-nums">{formatCount(data.parameters_by_k[k])}</Td>
              <Td className="text-right tabular-nums">{data.hours_per_epoch_by_k[k]?.toFixed(1)}</Td>
              <Td className="text-right tabular-nums font-medium">
                {formatMetric(data.mlm_accuracy_plateau_by_k[k], 3)}
              </Td>
            </tr>
          ))}
        </tbody>
      </Table>
      <p className="px-5 py-3 text-xs text-muted">
        Vocabulary is 4<sup>k</sup>, shown for scale; the paper reports the parameter counts and epoch times. Hours per
        epoch are on {data.hardware}.
      </p>
    </Card>
  );
}

export default function ReferencePage() {
  return (
    <RequirePermission permission="p8:read">
      <Reference />
    </RequirePermission>
  );
}
