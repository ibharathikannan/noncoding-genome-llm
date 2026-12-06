"use client";

import { useEffect, useState } from "react";
import { Dna, Loader2, TriangleAlert } from "lucide-react";
import { RequirePermission } from "@/components/RequirePermission";
import { GroupedBarChart } from "@/components/charts/BarChart";
import { ChartCard, dataTableClass } from "@/components/charts/shared";
import { Alert, Badge, Button, Card, Disclosure, PageHeader, Stat, Textarea } from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { formatCount, formatMetric } from "@/lib/format";
import { useFetch } from "@/lib/hooks";
import type { PredictResponse } from "@/lib/types";
import { p8Service } from "@/services/p8";

/** A real chr22 promoter the model scores correctly, taken from its held-out
 *  split rather than its training data.
 *
 *  Deliberately not the first promoter in the file: the model calls only 85% of
 *  real held-out promoters correctly, so an arbitrary one has a fair chance of
 *  being scored below the threshold, and a demo whose own example fails teaches
 *  the reader nothing about the pipeline. The 85% is stated on the page so the
 *  example is not mistaken for typical accuracy.
 */
const EXAMPLE = `>FAM118A_1 — EPDnew promoter, chr22, held out of this model's training split
CGCGGGGCCGTTGGTTTCGGGACGGAACGTTCACGCGGCTGGGGCGGGCGCGCGGGGGAA
GGGTTTGCGGCGGCGCCGCTGCCGGCTAACGCGGAGGGGCGCCTGGAGGCGGCGTGGCGT
CCGCTCTGGCTCCGACTCCGGCTCTCGCTCTCGCTTCTAGCCCGCGTGCCTGCGCAGTCC
CCTCCCCGAGAACCATCCCCTTGCCCCGCCCAGCGTCAGGGGTGCGCGGCCGCCGAGAGA
CCCCGGAGGCGTAGCCGGCTGCGGAGGCGAAGAGGTGGCAGCGCGAGCTGGGACCAGCGT`;

function PredictPanel() {
  const { can } = useAuth();
  const [sequence, setSequence] = useState("");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const status = useModelStatus();
  const model = status.data;
  const ready = model?.status === "ready";

  async function run() {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      setResult(await p8Service.predict(sequence));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed");
    } finally {
      setRunning(false);
    }
  }

  const validation = (model?.validation ?? {}) as Record<string, number | string | undefined>;

  return (
    <>
      <PageHeader
        title="Promoter prediction"
        description="Score a DNA sequence with the chr22 promoter classifier, served from Hugging Face."
      />

      <div className="space-y-6">
        <ModelCard status={status} />

        <Card className="p-6">
          <label htmlFor="sequence" className="text-sm font-medium">
            DNA sequence
          </label>
          <p className="mt-1 text-xs text-muted">
            A, C, G, T or N. A FASTA header line is fine and is stripped. The model scores{" "}
            {model?.window_bp ?? 300} bp windows, so anything longer is scored window by window.
          </p>
          <Textarea
            id="sequence"
            rows={8}
            spellCheck={false}
            className="mt-3 font-mono text-xs"
            placeholder="Paste a sequence, or load the example below."
            value={sequence}
            onChange={(e) => setSequence(e.target.value)}
          />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <Button onClick={run} disabled={!sequence.trim() || running || !ready || !can("p8:predict")}>
              {running ? <Loader2 className="size-3.5 animate-spin" /> : <Dna className="size-3.5" />}
              {running ? "Scoring…" : "Run prediction"}
            </Button>
            <Button variant="secondary" onClick={() => setSequence(EXAMPLE)} disabled={running}>
              Load example
            </Button>
            <span className="text-xs text-muted">
              {sequence.replace(/^>.*$/gm, "").replace(/\s/g, "").length} bases
            </span>
            {!can("p8:predict") && (
              <Badge tone="amber">Your role does not include p8:predict</Badge>
            )}
          </div>
          {error && (
            <div className="mt-4">
              <Alert>{error}</Alert>
            </div>
          )}
        </Card>

        {result && <Result result={result} />}

        <Card className="p-6">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <TriangleAlert className="size-4 text-warning" aria-hidden />
            What this model is, and what it is not
          </h2>
          <p className="mt-2 text-[0.9375rem] leading-relaxed text-ink">
            Most of what looks like skill here is base composition:{" "}
            <strong>logistic regression on GC content alone scores 0.80</strong> on this task, against the
            model&apos;s {formatMetric(Number(validation.f1), 3)}. This is not a genomics tool, and a score from it
            is not evidence about any real sequence.
          </p>
          <Disclosure summary="The full caveat">
            <p>
              The classifier was fine-tuned on <strong>745 EPDnew promoters from chromosome 22</strong> against an
              equal number of chr22 background windows, starting from an encoder pretrained on chr22 alone. On its
              held-out split it reaches an F1 of <strong>{formatMetric(Number(validation.f1), 3)}</strong> and calls{" "}
              <strong>85%</strong> of real held-out promoters correctly — so expect roughly one in seven to come
              back below the threshold.
            </p>
            <p>
              Read that F1 as an upper bound rather than a measurement. It comes from a single split whose stopping
              epoch was chosen on that same split, which flatters any model. It has never been evaluated on a
              standard benchmark.
            </p>
            <p>
              The cross-validated comparison on the{" "}
              <a href="/comparison" className="text-brand-700 hover:underline">
                pretrained vs random page
              </a>{" "}
              is the measurement that matters; this page is the artefact that measurement describes.
            </p>
          </Disclosure>
        </Card>
      </div>
    </>
  );
}

/** Poll only while the model is still coming up, then stop. */
function useModelStatus() {
  const result = useFetch(["model-status"], () => p8Service.modelStatus());
  const settling = result.data != null && result.data.status !== "ready" && result.data.status !== "disabled";
  const { reload } = result;
  useEffect(() => {
    if (!settling) return;
    const timer = setTimeout(reload, 3000);
    return () => clearTimeout(timer);
  }, [settling, reload, result.data?.status]);
  return result;
}

/** Where the model came from and whether it is up. Mirrors the backend loader's own state. */
function ModelCard({ status }: { status: ReturnType<typeof useModelStatus> }) {
  const { data, error } = status;

  const tone =
    data?.status === "ready" ? "green" : data?.status === "error" ? "red" : "amber";
  const label =
    data?.status === "ready"
      ? "Ready"
      : data?.status === "loading"
        ? "Loading from Hugging Face…"
        : data?.status === "disabled"
          ? "Disabled (SKIP_MODEL_LOAD)"
          : data?.status === "error"
            ? "Unavailable"
            : "Not loaded";

  return (
    <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
      <Stat
        label="Model"
        value={<Badge tone={tone}>{label}</Badge>}
        hint={data?.source ?? data?.repo_id ?? undefined}
      />
      <Stat
        label="Parameters"
        value={data?.parameters ? formatCount(data.parameters) : "—"}
        hint={data?.kmer ? `k=${data.kmer}, ${data.window_bp} bp window` : undefined}
      />
      {/* A pinned HF_REVISION is a full 40-character sha, which overruns the
          stat column and collides with the next tile. Show the short form git
          itself would, and keep the whole sha on hover and for copying. */}
      <Stat
        label="Revision"
        value={
          data?.revision ? (
            <span title={data.revision} className="font-mono text-[0.8em]">
              {data.revision.length > 12 ? data.revision.slice(0, 7) : data.revision}
            </span>
          ) : (
            "—"
          )
        }
        hint={data?.repo_id ? `Hugging Face · ${data.repo_id}` : "no Hugging Face repository configured"}
      />
      <Stat
        label="Held-out F1"
        value={formatMetric(Number((data?.validation as Record<string, number> | null)?.f1))}
        tone="ink"
        hint="One split, and the stopping epoch was chosen on it — so this overstates. See the comparison page."
      />
      {(error || data?.error) && (
        <div className="sm:col-span-2 lg:col-span-4">
          <Alert>{data?.error ?? error?.message}</Alert>
        </div>
      )}
    </Card>
  );
}

function Result({ result }: { result: PredictResponse }) {
  const positive = result.probability >= 0.5;
  return (
    <>
      <Card className="grid gap-6 p-6 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Prediction"
          value={<Badge tone={positive ? "green" : "neutral"}>{result.prediction}</Badge>}
          hint={`Threshold 0.50 on ${result.labels[1]}`}
        />
        <Stat label="Probability" value={formatMetric(result.probability, 3)} tone="brand" hint="Highest-scoring window." />
        <Stat label="Sequence" value={`${formatCount(result.sequence_bp)} bp`} hint={`${result.windows.length} window${result.windows.length === 1 ? "" : "s"} of ${result.window_bp} bp`} />
        <Stat label="Inference" value={`${(result.inference_seconds * 1000).toFixed(0)} ms`} hint="CPU." />
      </Card>

      {result.windows.length > 1 && (
        <ChartCard
          title="Score along the sequence"
          description={`Promoter probability for each ${result.window_bp} bp window, in order along the sequence.`}
          note="The axis is probability, zero to one, with the 0.5 decision threshold marked. A long sequence is scored window by window rather than truncated, so a single high window is visible rather than hidden."
          table={
            <table className={dataTableClass}>
              <thead>
                <tr>
                  <th>Window</th>
                  <th>Start</th>
                  <th>End</th>
                  <th>Probability</th>
                </tr>
              </thead>
              <tbody>
                {result.windows.map((w, i) => (
                  <tr key={w.start}>
                    <td>{i + 1}</td>
                    <td>{formatCount(w.start)}</td>
                    <td>{formatCount(w.end)}</td>
                    <td>{formatMetric(w.probability, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          }
        >
          <GroupedBarChart
            groups={result.windows.map((w) => `${formatCount(w.start)}–${formatCount(w.end)} bp`)}
            groupNotes={result.windows.map((_, i) => `window ${i + 1}`)}
            series={[{ label: "Promoter probability", values: result.windows.map((w) => w.probability) }]}
            max={1}
            referenceAt={{ value: 0.5, label: "decision threshold 0.50" }}
            formatValue={(v) => v.toFixed(2)}
          />
        </ChartCard>
      )}
    </>
  );
}

export default function PredictPage() {
  return (
    <RequirePermission permission="p8:read">
      <PredictPanel />
    </RequirePermission>
  );
}
