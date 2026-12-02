"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { CircleAlert, CircleCheck, Eye, EyeOff, Info, Loader2 } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { beginActivity, endActivity } from "@/lib/activity";

// Small, dependency-free UI kit used across the app. Tailwind classes only —
// swap for shadcn/ui or MUI later without touching page logic.

type ButtonVariant = "primary" | "secondary" | "danger" | "ghost";

const buttonBase =
  "inline-flex min-h-10 items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium whitespace-nowrap " +
  "transition-[background-color,border-color,box-shadow,color] duration-150 " +
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand-400 " +
  "disabled:cursor-not-allowed disabled:opacity-50";

const buttonVariants: Record<ButtonVariant, string> = {
  primary: "bg-brand-500 text-canvas font-semibold shadow-sm hover:bg-brand-400 active:bg-brand-600",
  secondary: "border border-line bg-raised text-ink shadow-card hover:border-brand-700 hover:bg-sidebar-active",
  danger: "bg-critical text-canvas font-semibold shadow-sm hover:brightness-110",
  ghost: "text-muted hover:bg-raised hover:text-ink",
};

export function Button({
  variant = "primary",
  loading = false,
  className = "",
  children,
  disabled,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; loading?: boolean }) {
  return (
    <button
      className={`${buttonBase} ${buttonVariants[variant]} ${className}`}
      disabled={disabled || loading}
      {...props}
    >
      {loading && <Loader2 className="size-4 animate-spin" aria-hidden />}
      {children}
    </button>
  );
}

export function LinkButton({
  href,
  variant = "primary",
  className = "",
  children,
}: {
  href: string;
  variant?: ButtonVariant;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <Link href={href} className={`${buttonBase} ${buttonVariants[variant]} ${className}`}>
      {children}
    </Link>
  );
}

const fieldControl =
  "w-full min-h-10 rounded-lg border border-line bg-raised px-3 py-2 text-sm text-ink shadow-card " +
  "placeholder:text-muted/70 hover:border-brand-700 " +
  "focus:border-brand-500 focus:outline-none focus:ring-4 focus:ring-brand-500/20 " +
  "disabled:cursor-not-allowed disabled:bg-surface disabled:text-muted disabled:shadow-none";

export function Input(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return <input {...props} className={`${fieldControl} ${props.className ?? ""}`} />;
}

export function Textarea(props: React.TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...props} className={`${fieldControl} ${props.className ?? ""}`} />;
}

/** A password field with a show/hide toggle. Same props as <Input>. */
export function PasswordInput(props: Omit<React.InputHTMLAttributes<HTMLInputElement>, "type">) {
  const [visible, setVisible] = useState(false);
  return (
    <div className="relative">
      <Input {...props} type={visible ? "text" : "password"} className={`pr-11 ${props.className ?? ""}`} />
      <button
        type="button"
        onClick={() => setVisible((v) => !v)}
        aria-label={visible ? "Hide password" : "Show password"}
        aria-pressed={visible}
        className="absolute top-1/2 right-1.5 flex size-8 -translate-y-1/2 items-center justify-center rounded-md text-muted transition-colors hover:bg-sidebar-active hover:text-ink"
      >
        {visible ? <EyeOff className="size-4" aria-hidden /> : <Eye className="size-4" aria-hidden />}
      </button>
    </div>
  );
}

export function Select(props: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return <select {...props} className={`${fieldControl} ${props.className ?? ""}`} />;
}

export function Field({
  label,
  htmlFor,
  hint,
  children,
}: {
  label: string;
  htmlFor: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <label htmlFor={htmlFor} className="block text-sm font-medium text-ink">
        {label}
      </label>
      {children}
      {hint && <p className="text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function Card({ className = "", children }: { className?: string; children: React.ReactNode }) {
  return (
    <div className={`print-plain rounded-xl border border-line bg-surface shadow-card ${className}`}>{children}</div>
  );
}

type BadgeTone = "neutral" | "brand" | "green" | "amber" | "red" | "violet";
const badgeTones: Record<BadgeTone, string> = {
  neutral: "bg-raised text-muted ring-line",
  brand: "bg-brand-500/15 text-brand-300 ring-brand-500/30",
  green: "bg-good/15 text-good ring-good/30",
  amber: "bg-warning/15 text-warning ring-warning/30",
  red: "bg-critical/15 text-critical ring-critical/30",
  violet: "bg-reference/15 text-reference ring-reference/30",
};

export function Badge({ tone = "neutral", children }: { tone?: BadgeTone; children: React.ReactNode }) {
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${badgeTones[tone]}`}
    >
      {children}
    </span>
  );
}

export function Alert({
  tone = "error",
  children,
}: {
  tone?: "error" | "success" | "info" | "warning";
  children: React.ReactNode;
}) {
  const tones = {
    error: { box: "border-critical/30 bg-critical/10 text-ink", icon: "text-critical", Icon: CircleAlert },
    success: { box: "border-good/30 bg-good/10 text-ink", icon: "text-good", Icon: CircleCheck },
    info: { box: "border-brand-500/30 bg-brand-500/10 text-ink", icon: "text-brand-300", Icon: Info },
    warning: { box: "border-warning/30 bg-warning/10 text-ink", icon: "text-warning", Icon: CircleAlert },
  }[tone];
  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={`flex gap-3 rounded-lg border px-4 py-3 text-sm ${tones.box}`}
    >
      <tones.Icon className={`mt-0.5 size-4 shrink-0 ${tones.icon}`} aria-hidden />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

/**
 * Placeholder shown while a page or form has nothing to render yet. It draws
 * nothing itself: while mounted it registers as pending work, so the shared
 * <LoadingOverlay> (blur + circle loader) covers the screen.
 */
export function PageLoader() {
  useEffect(() => {
    beginActivity();
    return endActivity;
  }, []);
  return <div className="min-h-[60vh]" aria-hidden />;
}

/** Friendly placeholder for a list or section with nothing to show yet. */
export function EmptyState({
  icon: Icon,
  title,
  action,
  children,
}: {
  icon: LucideIcon;
  title: string;
  action?: React.ReactNode;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center px-6 py-12 text-center">
      <span className="flex size-12 items-center justify-center rounded-xl bg-raised text-muted" aria-hidden>
        <Icon className="size-6" />
      </span>
      <h2 className="mt-4 text-sm font-semibold">{title}</h2>
      {children && <p className="mt-1.5 max-w-md text-sm leading-relaxed text-muted">{children}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-md bg-raised ${className}`} aria-hidden />;
}

/** Placeholder rows shown while a list loads (keeps the layout from jumping). */
export function TableSkeleton({ rows = 5 }: { rows?: number }) {
  return (
    <div role="status" aria-label="Loading" className="divide-y divide-line">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="flex items-center gap-4 px-4 py-4">
          <Skeleton className="size-9 rounded-full" />
          <div className="flex-1 space-y-2">
            <Skeleton className="h-4 w-40" />
            <Skeleton className="h-3 w-56" />
          </div>
          <Skeleton className="h-5 w-16 rounded-full" />
          <Skeleton className="h-5 w-16 rounded-full" />
        </div>
      ))}
    </div>
  );
}

/** Placeholder block shown while a chart's data loads. */
export function ChartSkeleton({ className = "h-64" }: { className?: string }) {
  return (
    <div role="status" aria-label="Loading chart" className={`flex items-end gap-2 ${className}`}>
      {[45, 70, 55, 85, 60, 95, 75].map((height, i) => (
        <div key={i} className="flex h-full flex-1 items-end">
          <div className="w-full animate-pulse rounded-md bg-raised" style={{ height: `${height}%` }} aria-hidden />
        </div>
      ))}
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
  eyebrow,
}: {
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  /** Small label above the title, e.g. the paper table a page renders. */
  eyebrow?: string;
}) {
  return (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div className="min-w-0">
        {eyebrow && (
          <p className="mb-1.5 text-[11px] font-semibold tracking-wider text-brand-300 uppercase">{eyebrow}</p>
        )}
        <h1 className="text-[1.65rem] leading-tight font-semibold tracking-tight text-ink">{title}</h1>
        {description && <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-muted">{description}</p>}
      </div>
      {actions}
    </div>
  );
}

export function Table({ children }: { children: React.ReactNode }) {
  return (
    <div className="scroll-thin overflow-x-auto">
      <table className="w-full text-left text-sm [&_tbody_tr]:transition-colors [&_tbody_tr:hover]:bg-raised/60 [&_tbody_tr:last-child_td]:border-b-0">
        {children}
      </table>
    </div>
  );
}

export function Th({ children, className = "" }: { children?: React.ReactNode; className?: string }) {
  return (
    <th
      className={`border-b border-line bg-raised/70 px-4 py-3 text-[11px] font-semibold tracking-wider text-muted uppercase ${className}`}
    >
      {children}
    </th>
  );
}

export function Td({
  children,
  className = "",
  colSpan,
}: {
  children?: React.ReactNode;
  className?: string;
  colSpan?: number;
}) {
  return (
    <td colSpan={colSpan} className={`border-b border-line px-4 py-3.5 align-middle ${className}`}>
      {children}
    </td>
  );
}

const AVATAR_TONES = [
  "bg-brand-500/20 text-brand-200",
  "bg-series-3/20 text-series-3",
  "bg-warning/20 text-warning",
  "bg-reference/20 text-reference",
  "bg-series-1/20 text-series-1",
  "bg-critical/20 text-critical",
];

function initials(name: string) {
  return (
    name
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((part) => part[0]!.toUpperCase())
      .join("") || "?"
  );
}

/** Initials in a soft circle. The tint is derived from the name, so a person keeps the same colour everywhere. */
export function Avatar({
  name,
  size = "md",
  className = "",
}: {
  name: string;
  size?: "sm" | "md" | "lg";
  className?: string;
}) {
  const hash = [...name].reduce((sum, ch) => (sum * 31 + ch.charCodeAt(0)) >>> 0, 7);
  const box = size === "sm" ? "size-8 text-xs" : size === "lg" ? "size-11 text-base" : "size-9 text-sm";
  return (
    <span
      className={`flex shrink-0 items-center justify-center rounded-full font-semibold ${box} ${AVATAR_TONES[hash % AVATAR_TONES.length]} ${className}`}
      aria-hidden
    >
      {initials(name)}
    </span>
  );
}

/**
 * A labelled figure: the number large, its unit and caption small. Used where a
 * single value is the answer and a chart would be noise.
 */
export function Stat({
  label,
  value,
  unit,
  hint,
  tone = "ink",
}: {
  label: string;
  value: React.ReactNode;
  unit?: string;
  hint?: React.ReactNode;
  tone?: "ink" | "brand" | "reference";
}) {
  const valueTone = { ink: "text-ink", brand: "text-brand-300", reference: "text-reference" }[tone];
  return (
    <div className="print-break-inside-avoid">
      <p className="text-[11px] font-semibold tracking-wider text-muted uppercase">{label}</p>
      <p className={`mt-1.5 text-2xl leading-none font-semibold tabular-nums ${valueTone}`}>
        {value}
        {unit && <span className="ml-1 text-sm font-normal text-muted">{unit}</span>}
      </p>
      {hint && <p className="mt-1.5 text-xs leading-relaxed text-muted">{hint}</p>}
    </div>
  );
}

/** A short definition list. `rows` with a null value render an em dash. */
export function DefinitionList({
  rows,
  className = "",
}: {
  rows: [string, React.ReactNode][];
  className?: string;
}) {
  return (
    <dl className={`grid grid-cols-[minmax(7rem,auto)_1fr] gap-x-4 gap-y-2.5 text-sm ${className}`}>
      {rows.map(([term, value]) => (
        <div key={term} className="col-span-2 grid grid-cols-subgrid">
          <dt className="text-muted">{term}</dt>
          <dd className="min-w-0 break-words">{value ?? <span className="text-muted">—</span>}</dd>
        </div>
      ))}
    </dl>
  );
}
