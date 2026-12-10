"use client";

import { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Copy, Hash, Ruler } from "lucide-react";
import { Alert, Badge, Button, Card, Stat, Table, Takeaway, Td, Textarea, Th } from "@/components/ui";
import { BaseLegend, SequenceBlock, cleanSequence, composition, invalidBases } from "@/components/sequence/Sequence";
import { formatCount, formatDelta, formatMetric } from "@/lib/format";
import { FINDINGS } from "@/lib/findings.generated";
import { LEAKAGE_INDEX } from "@/lib/leakage-index.generated";

const LAYERS = [
  { key: "enhancer_layer1", label: "Layer 1", task: "enhancer vs non-enhancer" },
  { key: "enhancer_layer2", label: "Layer 2", task: "strong vs weak enhancer" },
] as const;

/**
 * Hash a sequence the same way research/scripts/export_leakage_index.py did,
 * so a browser lookup answers exactly the question the audit script answers.
 * SubtleCrypto is async, hence the state dance in the component.
 */
async function sequenceHash(seq: string, chars: number): Promise<string> {
  const bytes = new TextEncoder().encode(seq);
  const buf = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(buf)]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("")
    .slice(0, chars);
}

interface Verdict {
  layer: string;
  inTraining: boolean;
  trainN: number;
}

export function LeakageDemo() {
  const [raw, setRaw] = useState("");
  const [verdicts, setVerdicts] = useState<Verdict[] | null>(null);
  const [checking, setChecking] = useState(false);

  const seq = useMemo(() => cleanSequence(raw), [raw]);
  const bad = useMemo(() => invalidBases(seq), [seq]);
  const comp = useMemo(() => (seq ? composition(seq) : null), [seq]);

  // The GC threshold is the entire 1-parameter model: above it, call enhancer.
  // Layer 1 positives are GC-richer than its negatives, so the rule is simply
  // "more GC than the split's operating point".
  const gcReference = FINDINGS.gcThreshold.enhancer_layer1;

  async function check() {
    if (!seq) return;
    setChecking(true);
    try {
      const h = await sequenceHash(seq, LEAKAGE_INDEX.hashChars);
      setVerdicts(
        LAYERS.map(({ key, label }) => {
          const t = LEAKAGE_INDEX.tasks[key];
          return { layer: label, inTraining: t.trainHashes.includes(h), trainN: t.trainN };
        }),
      );
    } finally {
      setChecking(false);
    }
  }

  function load(which: "exampleDuplicate" | "exampleClean") {
    const s = LEAKAGE_INDEX.tasks.enhancer_layer1[which];
    if (s) {
      setRaw(s);
      setVerdicts(null);
    }
  }

  const anyLeak = verdicts?.some((v) => v.inTraining) ?? false;
  const l1 = FINDINGS.layers.enhancer_layer1;
  const l2 = FINDINGS.layers.enhancer_layer2;
  const cnn2 = l2.find((r) => r.arm === "1D CNN");
  const comp1 = l1.find((r) => r.arm === "Composition LR");

  return (
    <div className="space-y-6">
      <Takeaway tone="warning" label="What this tool is for">
        This is not an enhancer predictor. It answers the question the audit asked: is the sequence you are about to
        evaluate already sitting in the benchmark&apos;s training set? For{" "}
        <span className="font-mono text-[0.95em]">iEnhancer-2L</span>, for every one of the{" "}
        {LEAKAGE_INDEX.tasks.enhancer_layer1.duplicatedPositives} strong enhancers in the independent test set, the
        answer is yes.
      </Takeaway>

      <Card className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-ink">Check a sequence</h3>
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => load("exampleDuplicate")}>
              Load a leaked test sequence
            </Button>
            <Button variant="secondary" onClick={() => load("exampleClean")}>
              Load a clean one
            </Button>
          </div>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-muted">
          Paste DNA — A, C, G, T or N. A FASTA header line is fine and is stripped. Nothing leaves your browser: the
          check is a lookup against {formatCount(LEAKAGE_INDEX.tasks.enhancer_layer1.trainHashes.length)} truncated
          hashes of the training sequences, shipped with the page.
        </p>
        <div className="mt-4">
          <Textarea
            value={raw}
            onChange={(e) => {
              setRaw(e.target.value);
              setVerdicts(null);
            }}
            rows={5}
            spellCheck={false}
            className="font-mono text-xs"
            placeholder=">optional FASTA header&#10;GATTACA..."
            aria-label="DNA sequence"
          />
        </div>
        {bad.length > 0 && (
          <div className="mt-3">
            <Alert tone="warning">
            Not a DNA sequence: found {bad.map((c) => `"${c}"`).join(", ")}. Only A, C, G, T and N are scored.
            </Alert>
          </div>
        )}
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button onClick={check} disabled={!seq || bad.length > 0 || checking}>
            {checking ? "Checking…" : "Check against the training set"}
          </Button>
          {seq && (
            <span className="text-xs text-muted">
              {formatCount(seq.length)} bp — the benchmark&apos;s windows are 200 bp
            </span>
          )}
        </div>
      </Card>

      {verdicts && (
        <Card className={`border-l-4 p-6 ${anyLeak ? "border-l-critical" : "border-l-good"}`}>
          <div className="flex items-start gap-3">
            {anyLeak ? (
              <AlertTriangle className="mt-0.5 size-5 shrink-0 text-critical" aria-hidden />
            ) : (
              <CheckCircle2 className="mt-0.5 size-5 shrink-0 text-good" aria-hidden />
            )}
            <div className="min-w-0 flex-1">
              <p className="font-semibold text-ink">
                {anyLeak
                  ? "This exact sequence is in the training set."
                  : "This sequence is not in either training split."}
              </p>
              <p className="mt-1 text-sm leading-relaxed text-muted">
                {anyLeak
                  ? "Any model evaluated on it is being asked to recall an example it was fitted on, not to generalise. A model with enough capacity to memorise a 200 bp string scores it correctly for the wrong reason."
                  : "A score on this sequence is a genuine out-of-sample measurement — for this benchmark, at least."}
              </p>
              <Table>
                <thead>
                  <tr>
                    <Th>Split</Th>
                    <Th className="text-right">Training sequences</Th>
                    <Th>Verdict</Th>
                  </tr>
                </thead>
                <tbody>
                  {verdicts.map((v) => (
                    <tr key={v.layer}>
                      <Td>{v.layer}</Td>
                      <Td className="text-right tabular-nums">{formatCount(v.trainN)}</Td>
                      <Td>
                        {v.inTraining ? (
                          <Badge tone="red">verbatim match</Badge>
                        ) : (
                          <Badge tone="green">not present</Badge>
                        )}
                      </Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </div>
          </div>
        </Card>
      )}

      {comp && comp.length > 0 && bad.length === 0 && (
        <Card className="p-6">
          <h3 className="text-sm font-semibold text-ink">What a one-parameter model sees</h3>
          <p className="mt-2 text-sm leading-relaxed text-muted">
            These are the composition features of Eq. (1) — the entire input to the baselines that match published deep
            architectures on this benchmark. No model is run here; the arithmetic is the whole point.
          </p>
          <div className="mt-5 grid gap-6 sm:grid-cols-3">
            <Stat
              icon={Ruler}
              label="GC content"
              value={formatMetric(comp.gc, 4)}
              tone="brand"
              hint={`The single parameter that reaches ${formatMetric(gcReference.gcOnly)} AUROC on Layer 1 — above a published ensemble at 0.7704.`}
            />
            <Stat
              icon={Hash}
              label="CpG observed/expected"
              value={formatMetric(comp.cpgOE, 4)}
              hint="The second composition feature. With the 64 3-mer frequencies, this is the full 67-coefficient model."
            />
            <Stat
              icon={Copy}
              label="Length"
              value={formatCount(comp.length)}
              unit="bp"
              hint={
                comp.length === 200
                  ? "Matches the benchmark's window exactly."
                  : "The benchmark's windows are 200 bp; composition is scale-free, but published numbers assume 200."
              }
            />
          </div>
          <div className="mt-5 space-y-2">
            <SequenceBlock seq={seq.slice(0, 600)} />
            {seq.length > 600 && (
              <p className="text-xs text-muted">Showing the first 600 of {formatCount(seq.length)} bp.</p>
            )}
            <BaseLegend />
          </div>
        </Card>
      )}

      <Card className="p-6">
        <h3 className="text-sm font-semibold text-ink">Why the duplicates matter, by model capacity</h3>
        <p className="mt-2 text-sm leading-relaxed text-muted">
          The same {LEAKAGE_INDEX.tasks.enhancer_layer1.duplicatedInTest} duplicated training rows are worth very
          different amounts depending on whether a model can memorise a 200 bp string. Five seeds, identical folds, the
          only difference being whether the duplicates were removed.
        </p>
        <Table>
          <thead>
            <tr>
              <Th>Model</Th>
              <Th className="text-right">Parameters</Th>
              <Th className="text-right">Layer 1 Δ</Th>
              <Th className="text-right">Layer 2 Δ</Th>
            </tr>
          </thead>
          <tbody>
            {l1.map((row) => {
              const other = l2.find((r) => r.arm === row.arm);
              return (
                <tr key={row.arm}>
                  <Td>{row.arm}</Td>
                  <Td className="text-right tabular-nums">{row.params ? formatCount(row.params) : "—"}</Td>
                  <Td className="text-right tabular-nums">{formatDelta(row.delta)}</Td>
                  <Td className="text-right tabular-nums">{other ? formatDelta(other.delta) : "—"}</Td>
                </tr>
              );
            })}
          </tbody>
        </Table>
        <p className="mt-4 text-xs leading-relaxed text-muted">
          A {comp1?.params ?? 68}-parameter composition model cannot store a sequence and moves{" "}
          {formatDelta(comp1?.delta ?? null)} on Layer 1. The {formatCount(cnn2?.params ?? 263937)}-parameter
          convolutional network moves {formatDelta(cnn2?.delta ?? null)} on Layer 2 — more than a quarter of the entire
          AUROC scale, from the duplicates alone.
        </p>
      </Card>
    </div>
  );
}
