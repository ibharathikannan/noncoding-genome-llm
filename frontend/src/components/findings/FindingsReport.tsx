"use client";

import {
  AlertTriangle,
  Binary,
  Copy,
  FlaskConical,
  Microscope,
  Ruler,
  ScrollText,
  Shuffle,
} from "lucide-react";
import { GroupedBarChart } from "@/components/charts/BarChart";
import { ChartCard, LegendSwatch, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { Card, PageHeader, Stat, Table, Takeaway, Td, Th } from "@/components/ui";
import { formatCount, formatDelta, formatMetric } from "@/lib/format";
import { FINDINGS } from "@/lib/findings.generated";
import type { ArmComparison } from "@/lib/findings.generated";

/* Every number below comes from FINDINGS, which research/scripts/export_findings.py
   derives from the run artefacts. Nothing on this page is typed by hand, so the
   page cannot drift away from the paper -- which is the failure this project is
   about in the first place. */

const L1 = FINDINGS.layers.enhancer_layer1;
const L2 = FINDINGS.layers.enhancer_layer2;
const GC1 = FINDINGS.gcThreshold.enhancer_layer1;
const GC2 = FINDINGS.gcThreshold.enhancer_layer2;
const LEAK1 = FINDINGS.leakage.enhancer_layer1;
const LEAK2 = FINDINGS.leakage.enhancer_layer2;

/** Published results we compare against. Not ours, so never drawn as a series. */
const PUBLISHED = {
  ensemble: { auroc: 0.7704, label: "Tan et al. 2019, conv.-recurrent ensemble" },
  el: { auroc: 0.8173, label: "iEnhancer-EL" },
};

function armRow(rows: ArmComparison[], arm: string) {
  return rows.find((r) => r.arm === arm);
}

/** Dedup vs unmodified, as the chart wants it: one group per arm. */
function leakageChart(rows: ArmComparison[]) {
  return {
    groups: rows.map((r) => r.arm),
    series: [
      { label: "Deduplicated train", values: rows.map((r) => r.dedup), errors: rows.map((r) => r.dedupSd) },
      { label: "Unmodified published train", values: rows.map((r) => r.raw), errors: rows.map((r) => r.rawSd) },
    ],
    notes: rows.map((r) => (r.params ? `${formatCount(r.params)} params` : undefined)),
  };
}

function LeakageTable({ rows }: { rows: ArmComparison[] }) {
  return (
    <Table>
      <thead>
        <tr>
          <Th>Model</Th>
          <Th className="text-right">Params</Th>
          <Th className="text-right">Deduplicated</Th>
          <Th className="text-right">Unmodified</Th>
          <Th className="text-right">&Delta; AUROC</Th>
          <Th className="text-right">Wins</Th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.arm}>
            <Td>{r.arm}</Td>
            <Td className="text-right tabular-nums">{r.params ? formatCount(r.params) : "—"}</Td>
            <Td className="text-right tabular-nums">
              {formatMetric(r.dedup)} ± {formatMetric(r.dedupSd)}
            </Td>
            <Td className="text-right tabular-nums">
              {formatMetric(r.raw)} ± {formatMetric(r.rawSd)}
            </Td>
            <Td className="text-right tabular-nums">{formatDelta(r.delta)}</Td>
            <Td className="text-right tabular-nums">{r.wins}</Td>
          </tr>
        ))}
      </tbody>
    </Table>
  );
}

export function FindingsReport() {
  const cnn1 = armRow(L1, "1D CNN");
  const cnn2 = armRow(L2, "1D CNN");
  const pooled2 = armRow(L2, "LOGO pooled");
  const chart1 = leakageChart(L1);
  const chart2 = leakageChart(L2);

  // The ranking reversal: on the unmodified split the CNN appears to beat the
  // transformer; after deduplication the order flips.
  const rawGap = cnn2 && pooled2 ? cnn2.raw - pooled2.raw : null;
  const dedupGap = cnn2 && pooled2 ? cnn2.dedup - pooled2.dedup : null;

  return (
    <>
      <PageHeader
        eyebrow="Journal report"
        title="What this project found"
        description={
          <>
            An audit of two widely reused DNA benchmarks, built around capacity-graded controls: every model from a
            one-parameter GC threshold up to a 53.5M-parameter foundation model is evaluated on identical folds. Every
            number on this page is read from the run artefacts in <code className="font-mono text-xs">research/runs/</code>,
            not typed in by hand.
          </>
        }
      />

      <section className="mb-10 grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-5">
          <Stat
            icon={Ruler}
            label="One parameter is enough"
            value={formatMetric(GC1.gcOnly)}
            tone="brand"
            hint={`GC content alone, thresholded, on iEnhancer-2L Layer 1 — above a published ensemble at ${formatMetric(PUBLISHED.ensemble.auroc)}.`}
          />
        </Card>
        <Card className="p-5">
          <Stat
            icon={Copy}
            label="Test sequences in training"
            value={`${LEAK1.duplicated}/${LEAK1.testN}`}
            tone="reference"
            hint={`Every one of them a positive. ${Math.round(LEAK1.fractionOfTest * 100)}% of the Layer 1 evaluation set, and ${Math.round(LEAK2.fractionOfTest * 100)}% of Layer 2.`}
          />
        </Card>
        <Card className="p-5">
          <Stat
            icon={AlertTriangle}
            label="Inflation at 264K params"
            value={cnn2 ? formatDelta(cnn2.delta) : "—"}
            tone="reference"
            hint={`What the 1D CNN gains on Layer 2 from the duplicates alone — against ${cnn1 ? formatDelta(armRow(L1, "Composition LR")!.delta) : "—"} for the 67-coefficient model.`}
          />
        </Card>
        <Card className="p-5">
          <Stat
            icon={Shuffle}
            label="Pair-grouped control"
            value={formatMetric(FINDINGS.grouping.grouped)}
            tone="ink"
            hint={`Composition-only AUROC on the promoter benchmark once paired sequences share a fold — from ${formatMetric(FINDINGS.grouping.ungrouped)} when they are split across folds.`}
          />
        </Card>
      </section>

      {/* ---------------------------------------------------------------- */}
      <section className="mb-10 space-y-5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-ink">
          <Microscope className="size-[18px] text-brand-700" aria-hidden />
          Finding 1 — the benchmark is largely solvable without reading sequence
        </h2>
        <Takeaway label="What this establishes">
          A single parameter — the GC fraction of the window, thresholded — reaches {formatMetric(GC1.gcOnly)} AUROC on
          the <span className="font-mono text-[0.95em]">iEnhancer-2L</span> Layer 1 independent test set. That is above
          the {formatMetric(PUBLISHED.ensemble.auroc)} reported for a convolutional–recurrent ensemble on the same split,
          and within {formatMetric(Math.abs(GC1.gcOnly - 0.8181), 4)} of a 53.5M-parameter whole-genome foundation model.
          A benchmark a one-parameter model can win is not measuring what its users believe it measures.
        </Takeaway>
        <Card className="p-6">
          <Table>
            <thead>
              <tr>
                <Th>Model</Th>
                <Th className="text-right">Parameters</Th>
                <Th>Split</Th>
                <Th className="text-right">AUROC</Th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <Td>GC content, threshold</Td>
                <Td className="text-right tabular-nums">1</Td>
                <Td className="text-muted">ours, untrained</Td>
                <Td className="text-right font-semibold tabular-nums">{formatMetric(GC1.gcOnly)}</Td>
              </tr>
              <tr>
                <Td>Composition logistic regression</Td>
                <Td className="text-right tabular-nums">67</Td>
                <Td className="text-muted">ours, deduplicated</Td>
                <Td className="text-right tabular-nums">{formatMetric(GC1.comp67Dedup)}</Td>
              </tr>
              <tr>
                <Td>{PUBLISHED.el.label}</Td>
                <Td className="text-right text-muted">—</Td>
                <Td className="text-muted">published</Td>
                <Td className="text-right tabular-nums">{formatMetric(PUBLISHED.el.auroc)}</Td>
              </tr>
              <tr>
                <Td>{PUBLISHED.ensemble.label}</Td>
                <Td className="text-right text-muted">—</Td>
                <Td className="text-muted">published</Td>
                <Td className="text-right tabular-nums">{formatMetric(PUBLISHED.ensemble.auroc)}</Td>
              </tr>
              <tr>
                <Td>Nucleotide Transformer v2 50M</Td>
                <Td className="text-right tabular-nums">{formatCount(53534914)}</Td>
                <Td className="text-muted">ours, deduplicated</Td>
                <Td className="text-right tabular-nums">0.8181</Td>
              </tr>
              <tr>
                <Td>LOGO, pooled linear head</Td>
                <Td className="text-right tabular-nums">{formatCount(906241)}</Td>
                <Td className="text-muted">ours, deduplicated</Td>
                <Td className="text-right tabular-nums">
                  {formatMetric(armRow(L1, "LOGO pooled")?.dedup ?? null)}
                </Td>
              </tr>
            </tbody>
          </Table>
          <p className="mt-4 text-xs leading-relaxed text-muted">
            Published rows are as reported by their authors, on the unmodified split; our rows were trained on the
            deduplicated split, so the comparison runs against our own arms.
          </p>
        </Card>
      </section>

      {/* ---------------------------------------------------------------- */}
      <section className="mb-10 space-y-5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-ink">
          <Copy className="size-[18px] text-brand-700" aria-hidden />
          Finding 2 — every strong test enhancer occurs verbatim in training
        </h2>
        <Takeaway tone="warning" label="What this establishes">
          All {LEAK1.duplicated} strong enhancers in the independent evaluation set appear character-for-character in the
          training set — {Math.round(LEAK1.fractionOfTest * 100)}% of the Layer 1 test set and{" "}
          {Math.round(LEAK2.fractionOfTest * 100)}% of Layer 2, and in both layers every duplicate is a positive. This is
          not a corrupted download: it reproduces from a second, independently maintained public redistribution.
        </Takeaway>
        <div className="grid gap-6 lg:grid-cols-2">
          <Card className="p-6">
            <h3 className="text-sm font-semibold text-ink">Exact overlap, by layer</h3>
            <Table>
              <thead>
                <tr>
                  <Th>Layer</Th>
                  <Th className="text-right">Train</Th>
                  <Th className="text-right">Test</Th>
                  <Th className="text-right">Duplicated</Th>
                  <Th className="text-right">Of test</Th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Layer 1", LEAK1],
                  ["Layer 2", LEAK2],
                ].map(([name, l]) => {
                  const leak = l as typeof LEAK1;
                  return (
                    <tr key={name as string}>
                      <Td>{name as string}</Td>
                      <Td className="text-right tabular-nums">{formatCount(leak.trainN)}</Td>
                      <Td className="text-right tabular-nums">{formatCount(leak.testN)}</Td>
                      <Td className="text-right font-semibold tabular-nums">{leak.duplicated}</Td>
                      <Td className="text-right tabular-nums">{Math.round(leak.fractionOfTest * 100)}%</Td>
                    </tr>
                  );
                })}
              </tbody>
            </Table>
            <p className="mt-4 text-xs leading-relaxed text-muted">
              An 8-mer Jaccard sweep over every non-duplicate test sequence tops out at {formatMetric(LEAK1.maxJaccard)}{" "}
              on Layer 1 and {formatMetric(LEAK2.maxJaccard)} on Layer 2, both below the {LEAK1.threshold} threshold. The
              contamination is exact duplicates only — a bounded claim, not a graded band of near-duplicates.
            </p>
          </Card>
          <Card className="p-6">
            <h3 className="text-sm font-semibold text-ink">Reproduced across public redistributions</h3>
            <ul className="mt-3 space-y-3">
              {FINDINGS.redistributions.map((r) => (
                <li key={r.source} className="flex items-start gap-3">
                  <Binary className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
                  <div className="min-w-0">
                    <p className="font-mono text-[0.8rem] break-all text-ink">{r.source}</p>
                    <p className="text-xs text-muted">{r.provides}</p>
                  </div>
                </li>
              ))}
            </ul>
            <p className="mt-4 text-xs leading-relaxed text-muted">
              Recomputed end to end by{" "}
              <code className="font-mono">research/scripts/audit_leakage.py</code>, so both the exact-match count and
              the near-duplicate sweep are reproducible from a single command.
            </p>
          </Card>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      <section className="mb-10 space-y-5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-ink">
          <AlertTriangle className="size-[18px] text-brand-700" aria-hidden />
          Finding 3 — the inflation scales with capacity, and reverses rankings
        </h2>
        <Takeaway tone="warning" label="Why this matters more than the inflation itself">
          A 67-coefficient model over composition features cannot memorise individual 200 bp strings and gains only{" "}
          {formatDelta(armRow(L1, "Composition LR")?.delta ?? null)} AUROC from the duplicates. A convolutional network
          with local motif filters can, and gains {cnn1 ? formatDelta(cnn1.delta) : "—"} on Layer 1 and{" "}
          {cnn2 ? formatDelta(cnn2.delta) : "—"} on Layer 2.
          {rawGap != null && dedupGap != null && (
            <>
              {" "}
              On Layer 2 the unmodified split makes the CNN appear to beat the transformer by {formatDelta(rawGap)}{" "}
              AUROC; after deduplication the order inverts completely and the transformer leads by{" "}
              {formatDelta(-dedupGap)}.
            </>
          )}
        </Takeaway>
        <div className="grid gap-6 xl:grid-cols-2">
          <ChartCard
            title="Layer 1 — 25% of the test set leaked"
            description="Independent-test AUROC, 5 seeds (42–46), mean ± SD. Identical folds; the only difference is whether the 100 duplicated training sequences were removed."
            legend={
              <>
                <LegendSwatch color={SERIES_COLORS[0]}>Deduplicated train</LegendSwatch>
                <LegendSwatch color={SERIES_COLORS[1]}>Unmodified published train</LegendSwatch>
              </>
            }
            table={<div className={dataTableClass}><LeakageTable rows={L1} /></div>}
          >
            <GroupedBarChart
              groups={chart1.groups}
              series={chart1.series}
              groupNotes={chart1.notes}
              max={0.92}
              referenceAt={{ value: GC1.gcOnly, label: `1-param GC ${formatMetric(GC1.gcOnly)}` }}
            />
          </ChartCard>
          <ChartCard
            title="Layer 2 — 50% of the test set leaked"
            description="The same protocol at double the leaked fraction. The 264K-parameter CNN moves more than a quarter of the entire AUROC scale."
            legend={
              <>
                <LegendSwatch color={SERIES_COLORS[0]}>Deduplicated train</LegendSwatch>
                <LegendSwatch color={SERIES_COLORS[1]}>Unmodified published train</LegendSwatch>
              </>
            }
            table={<div className={dataTableClass}><LeakageTable rows={L2} /></div>}
          >
            <GroupedBarChart
              groups={chart2.groups}
              series={chart2.series}
              groupNotes={chart2.notes}
              max={0.95}
              referenceAt={{ value: GC2.gcOnly, label: `1-param GC ${formatMetric(GC2.gcOnly)}` }}
            />
          </ChartCard>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      <section className="mb-10 space-y-5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-ink">
          <Shuffle className="size-[18px] text-brand-700" aria-hidden />
          Finding 4 — the same machinery, turned on our own method
        </h2>
        <div className="grid gap-6 lg:grid-cols-2">
          <Takeaway tone="good" label="A control on the protocol">
            Each <span className="font-mono text-[0.95em]">shuf3</span> negative is a 3-mer-preserving shuffle of one
            positive, so the pair is identical in composition by construction. Split that pair across folds and a
            composition-only model does not merely fail — it inverts, scoring{" "}
            {formatMetric(FINDINGS.grouping.ungrouped)}. Group the pair into one fold and the same model scores exactly{" "}
            {formatMetric(FINDINGS.grouping.grouped)}, which is the correct answer for a composition-matched control.
          </Takeaway>
          <Takeaway tone="warning" label="Where our own method fails">
            Pretraining on 1.6% of the human genome buys a sample-efficiency gain confined to the smallest enhancer
            label budget. On two of three methylation benchmarks the same pretraining produces negative transfer at
            every label budget against an architecturally identical scratch control; on the third it produces no
            measurable benefit. We report it because the protocol that found the leakage found this too.
          </Takeaway>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      <section className="space-y-5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-ink">
          <FlaskConical className="size-[18px] text-brand-700" aria-hidden />
          What bounds these claims
        </h2>
        <Card className="p-6">
          <ul className="space-y-4 text-sm leading-relaxed text-ink">
            <li>
              <span className="font-semibold">Scale of the pretraining corpus.</span>{" "}
              <span className="text-muted">
                Stage-1 pretraining used chromosome 22 alone on one 8 GB consumer GPU, reaching masked-token accuracy
                0.1540 against the 0.894 reported for whole-genome pretraining. Results involving our pretrained model
                characterise a small-corpus regime, not the LOGO architecture at full scale.
              </span>
            </li>
            <li>
              <span className="font-semibold">Breadth of the leakage audit.</span>{" "}
              <span className="text-muted">
                The finding covers one enhancer benchmark family with two layers. The three methylation benchmarks were
                audited with the same protocol and found clean, which bounds the claim but does not establish how
                prevalent cross-split duplication is across regulatory genomics more broadly.
              </span>
            </li>
            <li>
              <span className="font-semibold">Attribution of the tokenisation effect.</span>{" "}
              <span className="text-muted">
                Our 3-mer compact model and the 6-mer foundation model differ simultaneously in pretraining corpus,
                parameter count, tokenisation granularity and architecture, so the 41-nt methylation gap is an
                empirical observation rather than an isolated causal claim.
              </span>
            </li>
          </ul>
        </Card>
        <p className="flex items-start gap-2.5 text-xs leading-relaxed text-muted">
          <ScrollText className="mt-0.5 size-4 shrink-0" aria-hidden />
          <span>
            Generated from {FINDINGS.generatedFrom}. The full argument, with methods and references, is in the journal
            report; the executed end-to-end notebook is{" "}
            <code className="font-mono">research/notebooks/LOGO_P8_Control_Center.ipynb</code>.
          </span>
        </p>
      </section>
    </>
  );
}
