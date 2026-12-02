import { Cpu, Ruler, SlidersHorizontal } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { Logo } from "@/components/Logo";

const POINTS: { icon: LucideIcon; title: string; text: string }[] = [
  {
    icon: Cpu,
    title: "Runs at reduced scale",
    text: "Pretraining curves from a single 8 GB RTX 5060, next to the paper's 4×V100 figures.",
  },
  {
    icon: SlidersHorizontal,
    title: "Every reduction documented",
    text: "Reference against this run, with the reason for each change, printable for the file.",
  },
  {
    icon: Ruler,
    title: "Claims checked, not assumed",
    text: "Including what a count-based predictor can reach without a network at all.",
  },
];

/**
 * A decorative MLM-accuracy curve. Illustration only — it is not the real run
 * data, and it is labelled as such, because the whole point of this app is
 * that the numbers on screen come from files on disk.
 */
function CurveIllustration() {
  const line = "0,96 40,78 80,72 120,70 160,69 200,66 240,60 280,50 320,40 360,28 400,20";
  return (
    <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
      <div className="flex items-center justify-between text-xs text-muted">
        <span className="font-medium text-ink/80">MLM accuracy</span>
        <span>Illustration</span>
      </div>
      <svg viewBox="0 0 400 120" className="mt-3 h-28 w-full" fill="none" aria-hidden>
        <defs>
          <linearGradient id="auth-area" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.3" />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[30, 60, 90].map((y) => (
          <line key={y} x1="0" x2="400" y1={y} y2={y} stroke="white" strokeOpacity="0.07" />
        ))}
        <polygon points={`0,120 ${line} 400,120`} fill="url(#auth-area)" />
        <polyline points={line} stroke="#22d3ee" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        <line x1="0" x2="400" y1="12" y2="12" stroke="#9887ef" strokeWidth="2" strokeDasharray="5 3" />
        <text x="398" y="8" textAnchor="end" fontSize="9" fill="#9887ef">
          paper plateau
        </text>
      </svg>
    </div>
  );
}

/** Two-column shell for the signed-out pages: brand panel on the left, `children` (the form) on the right. */
export function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <main className="grid min-h-screen lg:grid-cols-[1.1fr_1fr]">
      <section
        className="relative hidden flex-col justify-between overflow-hidden bg-sidebar p-12 text-muted lg:flex"
        style={{
          backgroundImage:
            "radial-gradient(60rem 30rem at 85% -10%, rgb(6 182 212 / 0.18), transparent 60%), linear-gradient(rgb(255 255 255 / 0.03) 1px, transparent 1px), linear-gradient(90deg, rgb(255 255 255 / 0.03) 1px, transparent 1px)",
          backgroundSize: "auto, 44px 44px, 44px 44px",
        }}
      >
        <Logo className="text-ink" />
        <div className="max-w-md space-y-8">
          <div>
            <h2 className="text-[2rem] leading-tight font-semibold tracking-tight text-ink">
              A LOGO re-implementation, under observation.
            </h2>
            <p className="mt-3 leading-relaxed">
              Pretraining runs, scaling decisions and published baselines for P8 — a lightweight DNA language model
              rebuilt in PyTorch on one consumer GPU.
            </p>
          </div>
          <CurveIllustration />
          <ul className="space-y-4">
            {POINTS.map(({ icon: Icon, title, text }) => (
              <li key={title} className="flex gap-3.5">
                <span
                  className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-white/[0.06] text-brand-300 ring-1 ring-white/10 ring-inset"
                  aria-hidden
                >
                  <Icon className="size-[18px]" />
                </span>
                <p className="text-sm leading-relaxed">
                  <span className="font-medium text-ink">{title}.</span> {text}
                </p>
              </li>
            ))}
          </ul>
        </div>
        <p className="max-w-md text-xs leading-relaxed text-muted/80">
          Reference figures are quoted from Yang et al. 2022, Nucleic Acids Research 50(14):e81. Runs here are at
          reduced scale and are not a reproduction of the published results.
        </p>
      </section>

      <section className="flex items-center justify-center bg-surface p-6 sm:p-12">{children}</section>
    </main>
  );
}
