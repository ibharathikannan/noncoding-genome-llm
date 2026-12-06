"use client";

import { useEffect, useRef, useState } from "react";

/**
 * Stage 1, animated: the mask walks along a reading frame and the hidden k-mer
 * comes back.
 *
 * The sequence and its three frames are Supplementary Text S1's own worked
 * example, so nothing here is invented -- and deliberately *no* probabilities
 * are shown. A confidence number on a login page would be fabricated, and the
 * one habit this project is built on is that every figure on screen comes from
 * a file. What is animated is the mechanism, not a result.
 */

const WINDOW = "TGAATGATTTG";

/** The k reading frames of one window. Within a frame, k-mers do not overlap. */
const FRAMES: string[][] = [
  ["TGA", "ATG", "ATT"],
  ["GAA", "TGA", "TTT"],
  ["AAT", "GAT", "TTG"],
];

/** Which (frame, token) the mask sits on, in order. */
const STOPS: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 0],
  [0, 2],
  [1, 0],
  [2, 1],
];

type Phase = "masked" | "revealed";

const MASKED_MS = 1500;
const REVEALED_MS = 1900;

export function MaskedPredictionDemo() {
  const [stop, setStop] = useState(0);
  const [phase, setPhase] = useState<Phase>("masked");
  const [animate, setAnimate] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  // Respect the user's motion preference: with reduced motion the card holds
  // one masked position and never cycles.
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const apply = () => setAnimate(!mq.matches);
    apply();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, []);

  useEffect(() => {
    if (!animate) return;
    timer.current = setTimeout(
      () => {
        if (phase === "masked") {
          setPhase("revealed");
        } else {
          setPhase("masked");
          setStop((s) => (s + 1) % STOPS.length);
        }
      },
      phase === "masked" ? MASKED_MS : REVEALED_MS,
    );
    return () => clearTimeout(timer.current);
  }, [animate, phase, stop]);

  const [activeFrame, activeToken] = STOPS[stop];
  const answer = FRAMES[activeFrame][activeToken];

  return (
    <div className="rounded-2xl border border-sidebar-line bg-sidebar-hover/60 p-3.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-sidebar-ink/80">Masked k-mer prediction</span>
        <span className="flex items-center gap-1.5 text-sidebar-muted">
          <span
            className={`size-1.5 rounded-full bg-brand-400 ${animate ? "animate-pulse" : ""}`}
            aria-hidden
          />
          k = 3, 1-stride
        </span>
      </div>

      <p className="mt-3 font-mono text-[0.95rem] tracking-[0.3em] text-sidebar-ink/90">{WINDOW}</p>

      <div className="mt-3 space-y-1.5" aria-hidden>
        {FRAMES.map((tokens, f) => (
          <div key={f} className="flex items-center gap-1.5">
            <span className="w-10 shrink-0 text-[10px] text-sidebar-muted/70">frame {f + 1}</span>
            {tokens.map((tok, t) => {
              const isActive = f === activeFrame && t === activeToken;
              const hidden = isActive && phase === "masked";
              const justBack = isActive && phase === "revealed";
              return (
                <span
                  key={t}
                  className={`rounded px-2 py-1 font-mono text-[11px] tracking-wider transition-colors duration-500 ${
                    hidden
                      ? "bg-brand-600 font-semibold text-white"
                      : justBack
                        ? "bg-brand-500/25 font-semibold text-sidebar-ink ring-1 ring-brand-400/60"
                        : "bg-sidebar-active/70 text-sidebar-ink/80"
                  }`}
                >
                  {hidden ? "[MASK]" : tok}
                </span>
              );
            })}
          </div>
        ))}
      </div>

      {/* One polite live region rather than announcing every chip. */}
      <p className="sr-only" aria-live="polite">
        {phase === "masked"
          ? `Frame ${activeFrame + 1}, token ${activeToken + 1} is masked.`
          : `Frame ${activeFrame + 1}, token ${activeToken + 1} was ${answer}.`}
      </p>

      <p className="mt-3.5 border-t border-sidebar-line pt-3 text-[11px] leading-relaxed text-sidebar-muted">
        One window, three frames of <em className="not-italic text-sidebar-ink/80">non-overlapping</em> k-mers.
        Training hides a token and asks for it back — and because the frames do not overlap, no neighbour
        contains the answer.
      </p>
    </div>
  );
}
