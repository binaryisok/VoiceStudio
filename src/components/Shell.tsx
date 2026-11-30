import type { MouseEvent, ReactNode } from "react";
import { runningCount, useApp } from "../lib/app";
import { go, type Route } from "../lib/route";

const TITLES: Record<string, string> = {
  clone: "Voice Cloning Studio",
  generate: "Generate",
  library: "Voice Library",
  jobs: "Jobs",
  job: "Job",
  settings: "Settings",
};

const NAV: { page: string; label: string; icon: string }[] = [
  {
    page: "clone",
    label: "Voice Cloning",
    icon: "M19 11a7 7 0 01-14 0m7 7v4m-4 0h8M12 14a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z",
  },
  {
    page: "generate",
    label: "Generate",
    icon: "M11 5L6 9H2v6h4l5 4V5zM15.5 8.5a5 5 0 010 7M19 5a10 10 0 010 14",
  },
  {
    page: "library",
    label: "Voice Library",
    icon: "M12 6.25v13m0-13C10.8 5.5 9.2 5 7.5 5S4.2 5.5 3 6.25v13C4.2 18.5 5.75 18 7.5 18s3.3.5 4.5 1.25m0-13C13.2 5.5 14.75 5 16.5 5s3.3.5 4.5 1.25v13C19.8 18.5 18.25 18 16.5 18s-3.3.5-4.5 1.25",
  },
  {
    page: "jobs",
    label: "Jobs",
    icon: "M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z",
  },
  {
    page: "settings",
    label: "Settings",
    icon: "M10.3 4.3c.4-1.8 2.9-1.8 3.4 0a1.7 1.7 0 002.6 1c1.5-.9 3.3.8 2.4 2.4a1.7 1.7 0 001 2.6c1.8.4 1.8 2.9 0 3.4a1.7 1.7 0 00-1 2.6c.9 1.5-.8 3.3-2.4 2.4a1.7 1.7 0 00-2.6 1c-.4 1.8-2.9 1.8-3.4 0a1.7 1.7 0 00-2.6-1c-1.5.9-3.3-.8-2.4-2.4a1.7 1.7 0 00-1-2.6c-1.8-.4-1.8-2.9 0-3.4a1.7 1.7 0 001-2.6c-.9-1.5.8-3.3 2.4-2.4a1.7 1.7 0 002.6-1z",
  },
];

const isActive = (route: Route, page: string): boolean =>
  route.page === page || (route.page === "job" && page === "jobs");

/** Hash links drive the router, so move focus without changing the URL. */
function skipToContent(e: MouseEvent<HTMLAnchorElement>): void {
  e.preventDefault();
  document.getElementById("content")?.focus();
}

export function Shell({ route, children }: { route: Route; children: ReactNode }) {
  const app = useApp();
  const connected = !!app.status?.connected;
  const running = runningCount(app.jobs);
  const engineKind = app.bootError ? "bad" : app.ready ? "ok" : "run";
  const engineLabel = app.bootError ? "Engine offline" : app.ready ? "Engine ready" : "Starting…";

  return (
    <>
      <a className="skip-link" href="#content" onClick={skipToContent}>
        Skip to content
      </a>
      <aside className="sidebar">
        <div>
          <div className="brand">
            <svg viewBox="0 0 32 32" aria-hidden="true">
              <rect width="32" height="32" rx="8" fill="#18181B" />
              <path
                d="M7 16h2M11 11v10M15 7v18M19 10v12M23 13v6M26 16h0"
                stroke="#DECFA8"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </svg>
            <span className="brand-name">
              Voice<span>Studio</span>
            </span>
            <span className="badge-pro">Pro</span>
          </div>
          <div className="engine-chip">
            <span className="row" style={{ gap: 6 }}>
              <span className={`dot ${engineKind}`} />
              <span>{engineLabel}</span>
            </span>
            <span>{app.settings.defaultGpu} GPU</span>
          </div>
          <nav aria-label="Main">
            {NAV.map((item) => (
              <a
                key={item.page}
                href={`#/${item.page}`}
                className={isActive(route, item.page) ? "active" : ""}
                aria-current={isActive(route, item.page) ? "page" : undefined}
              >
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d={item.icon} strokeLinecap="round" strokeLinejoin="round" />
                  {item.page === "settings" && <path d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />}
                </svg>
                {item.label}
                {item.page === "jobs" && (
                  <span className={`count ${running ? "" : "hidden"}`}>{running}</span>
                )}
              </a>
            ))}
          </nav>
        </div>
        <div className="account-card">
          <h4>
            <span className={`dot ${app.status === null ? "run" : connected ? "ok" : "bad"}`} />{" "}
            Google Colab
          </h4>
          <p>
            {app.status === null
              ? "Checking connection…"
              : connected
                ? (app.status.email ?? "Signed in")
                : "Not connected."}
          </p>
          {connected ? (
            <button className="btn sm" style={{ width: "100%" }} type="button" onClick={() => go("#/settings")}>
              Account settings
            </button>
          ) : (
            <button
              className="btn dark sm"
              style={{ width: "100%" }}
              type="button"
              disabled={app.connecting}
              onClick={() => void app.connect()}
            >
              Connect Google account
            </button>
          )}
        </div>
      </aside>

      <main>
        <header className="topbar">
          <div className="chips">
            <span className="chip">
              <span className="dot run" style={{ background: "#f59e0b", boxShadow: "none", animation: "none" }} />
              <span>{TITLES[route.page] ?? "VoiceStudio"}</span>
            </span>
            <span className={`tag ${connected ? "ok" : "bad"}`}>
              Colab: {app.status === null ? "–" : connected ? "connected" : "signed out"}
            </span>
            <span className="tag">GPU: {app.settings.defaultGpu}</span>
          </div>
          <div className="row">
            <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
              {app.quota
                ? `${app.quota.paidComputeUnits.toFixed(1)} units · ${app.quota.statusText}`
                : ""}
            </span>
            <button
              className="btn sm"
              type="button"
              title="Show Colab compute-unit balance"
              onClick={() => void app.loadQuota()}
            >
              Compute units
            </button>
          </div>
        </header>
        <div className="content" id="content" tabIndex={-1}>
          {children}
        </div>
      </main>

      <div className="toast-wrap" role="status" aria-live="polite">
        {app.toasts.map((t) => (
          <div key={t.id} className={`toast${t.bad ? " bad" : ""}`} role={t.bad ? "alert" : undefined}>
            {t.text}
          </div>
        ))}
      </div>

      {app.connecting && (
        <div className="modal-bg">
          <div className="modal" role="dialog" aria-modal="true" aria-label="Connect Google">
            <h2>Connect your Google account</h2>
            <p className="lead">
              Finish signing in in your browser. VoiceStudio keeps the sign-in in your OS keychain
              and never sees your password.
            </p>
            <div className="alert info">Waiting for Google…</div>
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button className="btn" type="button" onClick={app.cancelConnect}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
