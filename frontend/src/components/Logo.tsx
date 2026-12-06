import { APP_NAME, APP_NAME_SHORT } from "@/lib/config";

/** Brand mark: a double-helix glyph in a rounded tile + the app name. */
export function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <span className="flex size-8 items-center justify-center rounded-lg bg-brand-600 text-white shadow-sm ring-1 ring-white/15 ring-inset">
        <svg viewBox="0 0 24 24" className="size-[19px]" fill="none" aria-hidden>
          <path
            d="M8 3c0 4.5 8 4.5 8 9s-8 4.5-8 9"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          />
          <path
            d="M16 3c0 4.5-8 4.5-8 9s8 4.5 8 9"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          />
          <path d="M9.4 7h5.2M9.4 17h5.2M8 12h8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </span>
      <span className="text-[1.05rem] font-semibold tracking-tight" title={APP_NAME}>
        {APP_NAME_SHORT}
      </span>
    </span>
  );
}
