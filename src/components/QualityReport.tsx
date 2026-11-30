import type { QualityReport } from "../types";

export type Grade = "good" | "fair" | "poor";

// Rough bands: ECAPA cosine similarity of the same speaker is usually above
// 0.7; synthetic speech with a WER under 10% is easy to follow.
export function gradeSimilarity(value: number): Grade {
  return value >= 0.75 ? "good" : value >= 0.6 ? "fair" : "poor";
}

export function gradeErrorRate(value: number): Grade {
  return value <= 0.1 ? "good" : value <= 0.25 ? "fair" : "poor";
}

const TAG: Record<Grade, string> = { good: "ok", fair: "run", poor: "bad" };

function Metric({ label, value, grade, hint }: { label: string; value: string; grade: Grade | null; hint: string }) {
  return (
    <div style={{ marginTop: 10 }}>
      <div className="row between">
        <span style={{ fontSize: 12.5 }}>{label}</span>
        <span className="row" style={{ gap: 6 }}>
          <span className="mono" style={{ fontSize: 13, fontWeight: 600 }}>
            {value}
          </span>
          {grade && <span className={`tag ${TAG[grade]}`}>{grade}</span>}
        </span>
      </div>
      <div style={{ fontSize: 11, color: "var(--faint)" }}>{hint}</div>
    </div>
  );
}

/** The quality report card on the job page. */
export function QualityReportCard({ report }: { report: QualityReport }) {
  const sim = report.speakerSimilarity;
  const rate = report.errorRate;
  const unit = report.errorUnit === "character" ? "CER" : "WER";
  return (
    <div className="card" style={{ padding: 20 }} aria-label="Quality report">
      <b style={{ fontSize: 13 }}>Quality report</b>
      <Metric
        label="Speaker similarity"
        value={sim == null ? "–" : sim.toFixed(2)}
        grade={sim == null ? null : gradeSimilarity(sim)}
        hint={`Cosine similarity to ${report.referenceClips} training clip${report.referenceClips === 1 ? "" : "s"}${
          report.speakerModel ? ` (${report.speakerModel})` : ""
        }. 1.00 = identical.`}
      />
      <Metric
        label={unit === "CER" ? "Character error rate" : "Word error rate"}
        value={rate == null ? "–" : `${(rate * 100).toFixed(1)}%`}
        grade={rate == null ? null : gradeErrorRate(rate)}
        hint={`Whisper${report.asrModel ? ` ${report.asrModel}` : ""} transcript vs. the expected text. Lower is better.`}
      />
      {report.transcript != null && (
        <details style={{ marginTop: 10, fontSize: 12 }}>
          <summary>Transcripts</summary>
          <dl className="kv" style={{ marginTop: 6 }}>
            <dt>Expected</dt>
            <dd>{report.referenceText ?? "–"}</dd>
            <dt>Heard</dt>
            <dd>{report.transcript || "(nothing)"}</dd>
          </dl>
        </details>
      )}
      {report.errors.map((e) => (
        <div key={e} className="alert bad" style={{ marginTop: 10, fontSize: 12 }}>
          {e}
        </div>
      ))}
    </div>
  );
}
