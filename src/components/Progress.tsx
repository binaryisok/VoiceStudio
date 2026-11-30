/** The thin progress bar, exposed to assistive tech as a progressbar. */
export function Progress({ value, label, large = false }: { value: number; label: string; large?: boolean }) {
  const pct = Math.max(0, Math.min(100, Math.round(value)));
  return (
    <div
      className={`bar${large ? " lg" : ""}`}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
    >
      <div style={{ width: `${pct}%` }} />
    </div>
  );
}
