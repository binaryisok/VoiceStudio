import {
  batchCounts,
  batchProgress,
  cancelBatch,
  type Batch,
  type BatchItem,
  type BatchItemState,
} from "../lib/batch";
import { fmtAgo } from "../lib/format";
import { SamplePlayer } from "./AudioArtifact";
import { Progress } from "./Progress";

const ITEM_TAG: Record<BatchItemState, string> = {
  waiting: "",
  submitting: "run",
  queued: "run",
  provisioning: "run",
  uploading: "run",
  running: "run",
  downloading: "run",
  stopping: "run",
  completed: "ok",
  failed: "bad",
  error: "bad",
  cancelled: "",
  skipped: "",
};

/** One batch: a header with overall progress and a row per line of text. */
export function BatchList({ batch }: { batch: Batch }) {
  const { ok, failed, done, total } = batchCounts(batch);
  const pct = Math.round(batchProgress(batch) * 100);
  const summary = batch.running
    ? `${done} of ${total} done`
    : batch.cancelled
      ? `Stopped · ${ok} of ${total} generated`
      : `Finished · ${ok} of ${total} generated${failed ? `, ${failed} failed` : ""}`;
  return (
    <section className="card batch" aria-label={`${batch.name}, ${summary}`}>
      <div className="row between">
        <div>
          <h3 className="batch-title">
            {batch.name}{" "}
            <span className={`tag ${batch.running ? "run" : failed ? "bad" : "ok"}`}>
              {batch.running ? "running" : batch.cancelled ? "stopped" : "done"}
            </span>
          </h3>
          <div className="mono note" aria-live="polite">
            {summary} · started {fmtAgo(batch.createdAt)}
          </div>
        </div>
        {batch.running && !batch.cancelled && (
          <button className="btn sm danger" type="button" onClick={() => cancelBatch(batch.id)}>
            Stop batch
          </button>
        )}
      </div>
      <Progress value={pct} label={`${batch.name} progress`} />
      <ol className="batch-items">
        {batch.items.map((item) => (
          <BatchRow key={item.index} item={item} />
        ))}
      </ol>
    </section>
  );
}

function BatchRow({ item }: { item: BatchItem }) {
  const pct = Math.round(item.progress * 100);
  const live = ITEM_TAG[item.state] === "run";
  return (
    <li className="batch-item">
      <span className="mono idx" aria-hidden="true">
        {item.index + 1}
      </span>
      {item.jobId && item.audio ? (
        <SamplePlayer jobId={item.jobId} name={item.audio} label={`line ${item.index + 1}`} />
      ) : (
        <span className="play placeholder" aria-hidden="true" />
      )}
      <div className="meta">
        <div className="text" title={item.text}>
          {item.text}
        </div>
        {item.error && (
          <div className="note bad" role="alert">
            {item.error}
          </div>
        )}
      </div>
      <span className={`tag ${ITEM_TAG[item.state]}`}>
        <span className="sr-only">Line {item.index + 1}: </span>
        {item.state}
        {live && item.state !== "submitting" ? ` ${pct}%` : ""}
      </span>
      {item.jobId && (
        <a className="btn sm" href={`#/job/${item.jobId}`} aria-label={`Job of line ${item.index + 1}`}>
          Job
        </a>
      )}
    </li>
  );
}
