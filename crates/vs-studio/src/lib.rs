//! VoiceStudio logic on top of `vs-engine`: framework definitions, the job
//! manager and the voice library.

pub mod colab_runner;
pub mod frameworks;
pub mod job;
pub mod manager;
pub mod names;
pub mod remote;
pub mod runner;

pub use colab_runner::ColabRunner;
pub use job::{Artifact, Job, JobState, QualityReport, StepState, StepStatus};
pub use manager::{CreateJob, EventSink, InputSource, JobEvent, JobManager, JobOptions, LogChunk};
pub use runner::{ExecOutcome, LineSink, Provisioned, Runner};

/// Re-exported so the shell reports one engine version.
pub use vs_engine::VERSION as ENGINE_VERSION;

#[cfg(test)]
mod tests {
    #[test]
    fn engine_version_is_exposed() {
        assert!(!super::ENGINE_VERSION.is_empty());
    }
}
