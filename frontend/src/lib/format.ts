const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const calendarDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeZone: "UTC" });

export function formatDateTime(iso: string | null | undefined): string {
  return iso ? dateTime.format(new Date(iso)) : "—";
}

export function formatDate(isoDate: string | null | undefined): string {
  return isoDate ? calendarDate.format(new Date(isoDate)) : "—";
}

/** A POSIX timestamp in seconds, as the backend reports file mtimes. */
export function formatEpochSeconds(seconds: number | null | undefined): string {
  return seconds == null ? "—" : dateTime.format(new Date(seconds * 1000));
}

/** 1234567 -> "1,234,567". */
export function formatCount(value: number | null | undefined): string {
  return value == null ? "—" : value.toLocaleString(undefined, { maximumFractionDigits: 0 });
}

/** A model metric, at the four decimals these are reported to. */
export function formatMetric(value: number | null | undefined, digits = 4): string {
  return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

/** A signed difference, so a gain always carries its sign: "+0.0810". */
export function formatDelta(value: number | null | undefined, digits = 4): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)}`;
}

/** 541 -> "9m 01s"; 59.2 -> "59.2s". Wall-clock, as the runs report it. */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds - minutes * 60);
  if (minutes < 60) return `${minutes}m ${String(rest).padStart(2, "0")}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${String(minutes - hours * 60).padStart(2, "0")}m`;
}

/** 11302337 -> "11.3 MB" (decimal MB, as `ls` style tooling reports). */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["kB", "MB", "GB"];
  let value = bytes / 1000;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${value.toFixed(1)} ${units[unit]}`;
}

/** 34886000 -> "34.9 Mbp". Base pairs, the unit the corpus is measured in. */
export function formatBasePairs(bp: number | null | undefined): string {
  if (bp == null) return "—";
  if (bp >= 1e9) return `${(bp / 1e9).toFixed(2)} Gbp`;
  if (bp >= 1e6) return `${(bp / 1e6).toFixed(1)} Mbp`;
  if (bp >= 1e3) return `${(bp / 1e3).toFixed(1)} kbp`;
  return `${bp} bp`;
}

/** A snake_case key from a JSON file, as a human label: "batch_size" -> "Batch size". */
export function humanizeKey(key: string): string {
  const spaced = key.replace(/_/g, " ").trim();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

/**
 * A value read straight out of one of the run's JSON files, for display.
 * These blocks are free-form on purpose, so anything may turn up here.
 */
export function formatJsonValue(value: unknown): string {
  if (value == null) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return value.toLocaleString();
    // Keep small learning rates readable rather than rounding them to zero.
    return Math.abs(value) < 1e-4 ? value.toExponential(1) : String(Number(value.toPrecision(6)));
  }
  if (Array.isArray(value)) return value.map(formatJsonValue).join(", ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}
