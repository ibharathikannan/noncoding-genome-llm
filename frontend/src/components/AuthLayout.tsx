import { Dna, FlaskConical, SlidersHorizontal } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { MaskedPredictionDemo } from "@/components/auth/MaskedPredictionDemo";
import { SequenceBackdrop } from "@/components/auth/SequenceBackdrop";
import { Logo } from "@/components/Logo";
import { APP_NAME } from "@/lib/config";

const POINTS: { icon: LucideIcon; title: string; text: string }[] = [
  {
    icon: Dna,
    title: "Pretraining needs no labels",
    text: "Masked k-mer prediction over unlabelled chromosome 22, so the corpus is not limited by what has been annotated.",
  },
  {
    icon: SlidersHorizontal,
    title: "Every reduction documented",
    text: "Four V100s to one 8 GB laptop GPU — each change recorded against the published setting, with its reason.",
  },
  {
    icon: FlaskConical,
    title: "Controls before conclusions",
    text: "A 67-parameter baseline on base composition runs beside every model, because a benchmark can be won without reading sequence at all.",
  },
];

/** Two-column shell for the signed-out pages: brand panel on the left, `children` (the form) on the right. */
export function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <main className="grid min-h-screen lg:grid-cols-[1.1fr_1fr]">
      <section
        className="relative hidden max-h-screen flex-col justify-between gap-5 overflow-y-auto bg-sidebar px-10 py-7 text-sidebar-muted lg:flex"
        style={{
          backgroundImage:
            "radial-gradient(60rem 30rem at 85% -10%, rgb(59 130 246 / 0.22), transparent 60%)",
        }}
      >
        <SequenceBackdrop />
        <Logo className="relative text-sidebar-ink" />
        <div className="relative max-w-md space-y-5">
          <div>
            <h2 className="text-[1.6rem] leading-tight font-semibold tracking-tight text-sidebar-ink">
              Reading the 98% of the genome that codes for nothing.
            </h2>
            <p className="mt-3 leading-relaxed">
              {APP_NAME}. A lightweight DNA language model rebuilt in PyTorch on one consumer GPU, with the
              controls needed to tell whether pretraining actually helped.
            </p>
          </div>
          <MaskedPredictionDemo />
          <ul className="space-y-3">
            {POINTS.map(({ icon: Icon, title, text }) => (
              <li key={title} className="flex gap-3.5">
                <span
                  className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-sidebar-hover text-brand-300 ring-1 ring-sidebar-line ring-inset"
                  aria-hidden
                >
                  <Icon className="size-[18px]" />
                </span>
                <p className="text-sm leading-relaxed">
                  <span className="font-medium text-sidebar-ink">{title}.</span> {text}
                </p>
              </li>
            ))}
          </ul>
        </div>
        <p className="relative max-w-md text-xs leading-relaxed text-sidebar-muted/80">
          Reference figures are quoted from Yang et al. 2022, Nucleic Acids Research 50(14):e81. Runs here are at
          reduced scale and are not a reproduction of the published results.
        </p>
      </section>

      <section className="flex items-center justify-center bg-surface p-6 sm:p-12">{children}</section>
    </main>
  );
}
