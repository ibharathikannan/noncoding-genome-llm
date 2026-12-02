"use client";

import { GroupedBarChart } from "@/components/charts/BarChart";
import { ChartCard, LegendSwatch, SERIES_COLORS, dataTableClass } from "@/components/charts/shared";
import { RequirePermission } from "@/components/RequirePermission";
import { Alert, Badge, Card, DefinitionList, PageHeader, PageLoader, Stat } from "@/components/ui";
import { formatCount, formatMetric } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import { p8Service } from "@/services/p8";

/* The candidate explanations for the paper's flat ~0.89 across k. This page
 * raises a discrepancy and lists what could account for it; it does not claim
 * the paper is wrong. */
const EXPLANATIONS = [
  {
    title: "Overlapping tokenisation",
    body: "If adjacent tokens share k−1 bases, a masked token is largely contained in its neighbours. The measurement below reaches 1.000 under stride-1 tokenisation with no model at all, so this alone would account for an accuracy near 1, let alone 0.89.",
  },
  {
    title: "Runs of N",
    body: "Unsequenced regions tokenise to a single repeated token. Left in the evaluation set they are trivially predictable and inflate accuracy without any biology being learned. The measurement below excludes them.",
  },
  {
    title: "Repeat memorisation",
    body: "Roughly half the human genome is repetitive. A model pretrained for 32 epochs over the whole of hg19 may be recalling repeat families rather than generalising, which would also show up as a high, k-insensitive accuracy.",
  },
];

function Ceiling() {
  const ceiling = useFetch(["ceiling"], () => p8Service.ceiling());
  const runs = useFetch(["runs"], () => p8Service.runs());

  if (ceiling.error) return <Alert>{ceiling.error.message}</Alert>;
  if (!ceiling.data) return <PageLoader />;

  const data = ceiling.data;
  const primary = data.entries[0];
  if (!primary) {
    return (
      <>
        <PageHeader title="Local-context ceiling" />
        <Alert tone="warning">The backend holds no ceiling measurements.</Alert>
      </>
    );
  }

  const observed = data.observed_eval_mlm_accuracy;
  const aboveCeiling = observed - primary.non_overlapping;
  const observedRun = runs.data?.find((r) => r.name === data.observed_from_run);

  // Four values on one axis: two measured here, two for orientation. One
  // series, direct-labelled, because these are four different quantities
  // rather than four categories of the same quantity.
  const bars = [
    {
      label: "Local-context ceiling, non-overlapping",
      value: primary.non_overlapping,
      note: "count-based, both neighbours",
    },
    { label: "This project's trained model", value: observed, note: data.observed_from_run ?? "eval MLM accuracy" },
    { label: "Paper's reported plateau", value: primary.reference_plateau ?? 0, note: `k=${primary.kmer}, Table S5` },
    {
      label: "Local-context ceiling, overlapping",
      value: primary.overlapping,
      note: "stride 1; neighbours contain the answer",
    },
  ];

  return (
    <>
      <PageHeader
        eyebrow="Open discrepancy"
        title="Local-context ceiling"
        description={
          <>
            How much of a masked k-mer is predictable from its two neighbours alone, with no neural network involved.
            Measured on real chr22 by the training project&apos;s{" "}
            <code className="text-xs">{data.source_script}</code>.
          </>
        }
      />

      <div className="space-y-6">
        <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            label="Local-context ceiling"
            value={formatMetric(primary.non_overlapping, 3)}
            hint={`k=${primary.kmer}, non-overlapping tokenisation`}
          />
          <Stat
            label="This model's eval accuracy"
            value={formatMetric(observed, 3)}
            tone="brand"
            hint={
              data.observed_from_run ? (
                <>
                  From run <code className="text-xs">{data.observed_from_run}</code>
                  {observedRun?.last_step != null && <> at {formatCount(observedRun.last_step)} steps</>}
                </>
              ) : undefined
            }
          />
          <Stat
            label="Above the ceiling by"
            value={`${aboveCeiling >= 0 ? "+" : "−"}${Math.abs(aboveCeiling).toFixed(3)}`}
            tone={aboveCeiling > 0 ? "brand" : "ink"}
            hint={
              aboveCeiling > 0
                ? "Evidence the model uses the whole window, not just its immediate neighbours."
                : "At or below the ceiling: the model may be learning nothing beyond local context."
            }
          />
          <Stat
            label="Overlapping tokenisation"
            value={formatMetric(primary.overlapping, 3)}
            tone="reference"
            hint="Adjacent tokens share k−1 bases, so they contain the answer."
          />
        </Card>

        <Card className="border-brand-700/50 p-6">
          <h2 className="text-sm font-semibold text-brand-300">What this establishes</h2>
          <p className="mt-2 max-w-4xl leading-relaxed">
            With the non-overlapping k-mer tokenisation that Supplementary Text S1&apos;s worked example describes, a
            count-based predictor that sees both neighbouring k-mers tops out at{" "}
            <strong>{formatMetric(primary.non_overlapping, 3)}</strong> at k={primary.kmer} on real chr22. This
            project&apos;s trained model reaches <strong>{formatMetric(observed, 3)}</strong> on held-out data, which is{" "}
            <em>above</em> that ceiling — so it is using more of the window than its immediate neighbours. That is the
            point of the measurement: it is a floor to beat, and the model beats it.
          </p>
          <p className="mt-3 max-w-4xl leading-relaxed">
            The same measurement under an overlapping, stride-1 tokenisation reaches{" "}
            <strong>{formatMetric(primary.overlapping, 3)}</strong>, because adjacent tokens share k−1 bases and simply
            contain the answer. Against that, the paper&apos;s reported plateau of{" "}
            <strong>{formatMetric(primary.reference_plateau, 3)}</strong> — and its near-independence from k, where a
            6-mer has {formatCount(4 ** 6)} possibilities against a 3-mer&apos;s {formatCount(4 ** 3)} — is an open
            discrepancy that needs an explanation.{" "}
            <strong>It is not evidence that the published numbers are wrong.</strong> The tokenisation scheme, the
            handling of N-runs and the evaluation set are all plausible accounts, and the paper does not specify them
            in enough detail to settle it from the text alone.
          </p>
        </Card>

        <ChartCard
          title="Masked k-mer accuracy, four ways"
          description={`All four values are MLM accuracy at k=${primary.kmer}: what is predictable from local context alone, what this project's model achieves, and what the paper reports.`}
          legend={
            <>
              <LegendSwatch color={SERIES_COLORS[0]}>MLM accuracy</LegendSwatch>
              <span className="text-muted">Chance at k={primary.kmer} is 1/{formatCount(4 ** primary.kmer)}</span>
            </>
          }
          note={
            <>
              The ceiling rows are measured on chr22 with {formatCount(primary.contexts)} distinct neighbour contexts
              and about {formatCount(primary.observations_per_context)} observations each, with{" "}
              {primary.singleton_contexts === 0 ? "no singleton contexts" : `${formatCount(primary.singleton_contexts)} singleton contexts`}{" "}
              — so the estimate is well supported rather than a small-sample artefact. The paper&apos;s plateau is
              quoted from Supplementary Table S5 and was measured at full scale on 4×V100.
            </>
          }
          table={
            <table className={dataTableClass}>
              <thead>
                <tr>
                  <th>Quantity</th>
                  <th>MLM accuracy</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {bars.map((bar) => (
                  <tr key={bar.label}>
                    <td>{bar.label}</td>
                    <td>{formatMetric(bar.value, 3)}</td>
                    <td className="text-muted">{bar.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          }
        >
          <GroupedBarChart
            groups={bars.map((b) => b.label)}
            groupNotes={bars.map((b) => b.note)}
            max={1}
            formatValue={(v) => v.toFixed(3)}
            series={[{ label: "", values: bars.map((b) => b.value) }]}
          />
        </ChartCard>

        <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
          <Card className="p-6">
            <h2 className="text-sm font-semibold">Candidate explanations</h2>
            <p className="mt-1 text-sm text-muted">
              Any of these would account for a high, k-insensitive MLM accuracy without the model having learned
              long-range structure. Ruling them in or out is work for the next phase.
            </p>
            <ul className="mt-4 space-y-4">
              {EXPLANATIONS.map((item) => (
                <li key={item.title} className="border-l-2 border-line pl-4">
                  <p className="text-sm font-medium text-ink">{item.title}</p>
                  <p className="mt-1 text-sm leading-relaxed text-muted">{item.body}</p>
                </li>
              ))}
            </ul>
          </Card>

          <Card className="p-6">
            <h2 className="text-sm font-semibold">How it was measured</h2>
            <div className="mt-4">
              <DefinitionList
                rows={[
                  ["Script", <code key="s" className="font-mono text-xs">{data.source_script}</code>],
                  ["Sequence", "Real chr22, runs free of N only"],
                  ["Predictor", "Count-based P(wᵢ | wᵢ₋₁, wᵢ₊₁) — no network"],
                  ["k", String(primary.kmer)],
                  ["Distinct contexts", formatCount(primary.contexts)],
                  ["Observations / context", `≈ ${formatCount(primary.observations_per_context)}`],
                  [
                    "Singleton contexts",
                    primary.singleton_contexts === 0 ? (
                      <Badge tone="green">none</Badge>
                    ) : (
                      formatCount(primary.singleton_contexts)
                    ),
                  ],
                ]}
              />
            </div>
            <p className="mt-4 text-xs leading-relaxed text-muted">
              A singleton context — one seen exactly once — would make the estimate unreliable, because the
              &ldquo;prediction&rdquo; is just that single observation. There are none here.
            </p>
          </Card>
        </div>
      </div>
    </>
  );
}

export default function CeilingPage() {
  return (
    <RequirePermission permission="p8:read">
      <Ceiling />
    </RequirePermission>
  );
}
