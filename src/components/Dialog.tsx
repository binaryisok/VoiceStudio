import { useEffect, useId, useRef, type ReactNode } from "react";

/**
 * A modal that behaves like a native dialog for keyboard and screen-reader
 * users: focus moves in and stays in, Escape closes, and focus returns to
 * whatever opened it.
 */
export function Dialog({
  title,
  children,
  onClose,
  alert = false,
}: {
  title: string;
  children: ReactNode;
  onClose: () => void;
  /** Use role="alertdialog" for confirmations. */
  alert?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const close = useRef(onClose);
  close.current = onClose;

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    const box = ref.current;
    const focusable = () =>
      box
        ? Array.from(
            box.querySelectorAll<HTMLElement>(
              'button:not([disabled]), input:not([disabled]), select, textarea, a[href], [tabindex]:not([tabindex="-1"])',
            ),
          )
        : [];
    // Prefer an element marked data-autofocus, else the first control.
    (box?.querySelector<HTMLElement>("[data-autofocus]") ?? focusable()[0])?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close.current();
      } else if (e.key === "Tab") {
        const items = focusable();
        if (!items.length) return;
        const first = items[0]!;
        const last = items[items.length - 1]!;
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  return (
    <div
      className="modal-bg"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={ref}
        className="modal"
        role={alert ? "alertdialog" : "dialog"}
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <h2 id={titleId}>{title}</h2>
        {children}
      </div>
    </div>
  );
}

/** A yes/no confirmation. The safe choice (Cancel) has focus first. */
export function ConfirmDialog({
  title,
  message,
  confirmLabel,
  busy = false,
  danger = false,
  onConfirm,
  onCancel,
}: {
  title: string;
  message: ReactNode;
  confirmLabel: string;
  busy?: boolean;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <Dialog title={title} onClose={onCancel} alert>
      <p className="lead">{message}</p>
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button className="btn" type="button" data-autofocus onClick={onCancel}>
          Cancel
        </button>
        <button
          className={`btn ${danger ? "dark danger-solid" : "dark"}`}
          type="button"
          disabled={busy}
          aria-busy={busy}
          onClick={onConfirm}
        >
          {confirmLabel}
        </button>
      </div>
    </Dialog>
  );
}
