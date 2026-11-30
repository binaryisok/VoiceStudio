//! Framework definitions. A framework declares tasks (train / infer); each
//! task lists its pipeline steps (some optional), tunable parameters and
//! inputs. The UI renders forms from this description, and a validated job
//! becomes one self-contained Python script that runs on the Colab VM.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use serde::Serialize;
use serde_json::{Map, Value};
use vs_engine::{Error, Result};

use crate::remote;

mod dataprep;
mod f5_tts;
mod kokoro;
mod rvc;
mod seed_vc;
mod xtts;

/// GPUs a job can ask for, as the UI shows them.
pub const GPU_CHOICES: &[&str] = &["T4", "L4", "G4", "A100", "H100"];

const MAX_TEXT_CHARS: usize = 20_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ParamKind {
    Int,
    Float,
    Bool,
    Select,
    Text,
    Textarea,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    #[serde(rename = "type")]
    pub kind: ParamKind,
    pub default: Value,
    pub help: &'static str,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    pub options: Option<Vec<&'static str>>,
    pub advanced: bool,
}

impl Param {
    pub fn new(key: &'static str, label: &'static str, kind: ParamKind, default: Value) -> Self {
        Self {
            key,
            label,
            kind,
            default,
            help: "",
            min: None,
            max: None,
            step: None,
            options: None,
            advanced: false,
        }
    }

    pub fn help(mut self, help: &'static str) -> Self {
        self.help = help;
        self
    }

    pub fn range(mut self, min: f64, max: f64) -> Self {
        self.min = Some(min);
        self.max = Some(max);
        self
    }

    pub fn step(mut self, step: f64) -> Self {
        self.step = Some(step);
        self
    }

    pub fn options(mut self, options: &[&'static str]) -> Self {
        self.options = Some(options.to_vec());
        self
    }

    pub fn advanced(mut self) -> Self {
        self.advanced = true;
        self
    }

    /// Validate a value from the UI and convert it to this parameter's type.
    /// A missing or null value gives the default.
    pub fn coerce(&self, value: Option<&Value>) -> Result<Value> {
        let value = match value {
            None | Some(Value::Null) => return Ok(self.default.clone()),
            Some(value) => value,
        };
        match self.kind {
            ParamKind::Int => {
                let number = self.number(value)?;
                if number.fract() != 0.0 || number.abs() > 9e15 {
                    return Err(Error::invalid(format!("{} must be a whole number.", self.label)));
                }
                self.in_range(number)?;
                Ok(Value::from(number as i64))
            }
            ParamKind::Float => {
                let number = self.number(value)?;
                self.in_range(number)?;
                Ok(Value::from(number))
            }
            ParamKind::Bool => Ok(Value::Bool(match value {
                Value::Bool(flag) => *flag,
                Value::String(text) => {
                    matches!(text.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
                }
                Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
                _ => false,
            })),
            ParamKind::Select => {
                let text = text_of(value);
                if let Some(options) = &self.options {
                    if !options.contains(&text.as_str()) {
                        return Err(Error::invalid(format!(
                            "{}: '{text}' is not one of {options:?}.",
                            self.label
                        )));
                    }
                }
                Ok(Value::String(text))
            }
            ParamKind::Text | ParamKind::Textarea => {
                let text = text_of(value);
                if text.chars().count() > MAX_TEXT_CHARS {
                    return Err(Error::invalid(format!("{}: text is too long.", self.label)));
                }
                Ok(Value::String(text))
            }
        }
    }

    fn number(&self, value: &Value) -> Result<f64> {
        let parsed = match value {
            Value::Number(number) => number.as_f64(),
            Value::String(text) => text.trim().parse::<f64>().ok(),
            _ => None,
        };
        match parsed {
            Some(number) if number.is_finite() => Ok(number),
            _ => Err(Error::invalid(format!("{} must be a number.", self.label))),
        }
    }

    fn in_range(&self, number: f64) -> Result<()> {
        if let Some(min) = self.min {
            if number < min {
                return Err(Error::invalid(format!("{} must be >= {min}.", self.label)));
            }
        }
        if let Some(max) = self.max {
            if number > max {
                return Err(Error::invalid(format!("{} must be <= {max}.", self.label)));
            }
        }
        Ok(())
    }
}

fn text_of(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Step {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub optional: bool,
    /// Whether an optional step is on unless the user turns it off.
    pub default: bool,
}

impl Step {
    pub fn new(id: &'static str, label: &'static str, description: &'static str) -> Self {
        Self { id, label, description, optional: false, default: true }
    }

    pub fn optional(mut self, default: bool) -> Self {
        self.optional = true;
        self.default = default;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputKind {
    /// An audio file chosen by the user.
    Audio,
    /// A trained voice from the library, or a `.zip` model.
    Voice,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Input {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: InputKind,
    pub required: bool,
    pub help: &'static str,
}

impl Input {
    pub fn new(
        key: &'static str,
        label: &'static str,
        kind: InputKind,
        help: &'static str,
    ) -> Self {
        Self { key, label, kind, required: true, help }
    }

    pub fn optional(mut self) -> Self {
        self.required = false;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Task {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// Embedded scripts (see `remote::source`), placed after `common.py`.
    #[serde(skip)]
    pub scripts: &'static [&'static str],
    pub steps: Vec<Step>,
    pub params: Vec<Param>,
    pub inputs: Vec<Input>,
    pub recommended_gpu: &'static str,
    pub eta: &'static str,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Framework {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub homepage: &'static str,
    pub tasks: Vec<Task>,
}

/// A validated job request: the task, the steps that will run and the
/// coerced parameters.
#[derive(Clone, Debug)]
pub struct Plan<'a> {
    pub task: &'a Task,
    pub steps: Vec<String>,
    pub params: Map<String, Value>,
}

impl Framework {
    pub fn task(&self, task_id: &str) -> Result<&Task> {
        self.tasks
            .iter()
            .find(|task| task.id == task_id)
            .ok_or_else(|| Error::invalid(format!("{} has no task '{task_id}'.", self.name)))
    }

    /// Check a request. `steps = None` runs the default steps. Required steps
    /// always run, optional steps only when selected.
    pub fn normalize(
        &self,
        task_id: &str,
        steps: Option<&[String]>,
        params: &Map<String, Value>,
    ) -> Result<Plan<'_>> {
        let task = self.task(task_id)?;
        let enabled: BTreeSet<&str> = match steps {
            Some(ids) => ids.iter().map(String::as_str).collect(),
            None => task.steps.iter().filter(|step| step.default).map(|step| step.id).collect(),
        };
        let known: BTreeSet<&str> = task.steps.iter().map(|step| step.id).collect();
        let unknown: Vec<&str> = enabled.difference(&known).copied().collect();
        if !unknown.is_empty() {
            return Err(Error::invalid(format!("Unknown steps: {unknown:?}.")));
        }
        let chosen = task
            .steps
            .iter()
            .filter(|step| !step.optional || enabled.contains(step.id))
            .map(|step| step.id.to_owned())
            .collect();

        let param_keys: BTreeSet<&str> = task.params.iter().map(|param| param.key).collect();
        let extra: Vec<&str> =
            params.keys().map(String::as_str).filter(|key| !param_keys.contains(key)).collect();
        if !extra.is_empty() {
            return Err(Error::invalid(format!("Unknown parameters: {extra:?}.")));
        }
        let mut clean = Map::new();
        for param in &task.params {
            clean.insert(param.key.to_owned(), param.coerce(params.get(param.key))?);
        }
        Ok(Plan { task, steps: chosen, params: clean })
    }

    /// The complete Python program for a job. `config` reaches the script as
    /// a JSON string literal parsed on the VM, so user text is always data.
    pub fn build_script(&self, task_id: &str, config: &Value) -> Result<String> {
        let task = self.task(task_id)?;
        let mut body = Vec::new();
        for name in task.scripts {
            let source = remote::source(name)
                .ok_or_else(|| Error::internal(format!("Missing embedded script {name}.")))?;
            body.push(source);
        }
        let json_text = ascii_json(config);
        let literal = serde_json::to_string(&json_text)?;
        let header = format!(
            "# @title VoiceStudio: {} / {}\n\
             # Generated by VoiceStudio. Runs on a Google Colab VM.\n\
             import json as _vs_json\n\
             CONFIG = _vs_json.loads({literal})\n",
            self.name, task.label
        );
        let body = body.join("\n");
        Ok([header.as_str(), remote::COMMON, body.as_str(), "\nvs_main()\n"].join("\n"))
    }
}

/// Compact JSON with every non-ASCII character written as a `\uXXXX` escape.
fn ascii_json(value: &Value) -> String {
    let text = value.to_string();
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units).iter() {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// Every framework VoiceStudio can run.
pub fn all() -> &'static [Framework] {
    static ALL: OnceLock<Vec<Framework>> = OnceLock::new();
    ALL.get_or_init(|| {
        vec![
            f5_tts::definition(),
            rvc::definition(),
            kokoro::definition(),
            xtts::definition(),
            seed_vc::definition(),
        ]
    })
}

pub fn get(id: &str) -> Result<&'static Framework> {
    all().iter().find(|framework| framework.id == id).ok_or_else(|| {
        let available: Vec<&str> = all().iter().map(|framework| framework.id).collect();
        Error::invalid(format!("Unknown framework '{id}'. Available: {available:?}."))
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn params(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn registry_lists_every_framework() {
        let ids: Vec<&str> = all().iter().map(|framework| framework.id).collect();
        assert_eq!(ids, ["f5_tts", "rvc", "kokoro", "xtts_v2", "seed_vc"]);
        assert!(get("nope").is_err());
        for framework in all() {
            assert_eq!(framework.tasks.len(), 2);
            for task in &framework.tasks {
                for script in task.scripts {
                    assert!(remote::source(script).is_some(), "{script}");
                }
            }
        }
    }

    #[test]
    fn json_description_is_camel_case() {
        let value = serde_json::to_value(get("f5_tts").unwrap()).unwrap();
        let train = &value["tasks"][0];
        assert_eq!(train["id"], "train");
        assert_eq!(train["recommendedGpu"], "A100");
        assert!(train.get("scripts").is_none());
        let epochs = &train["params"][0];
        assert_eq!(epochs["key"], "epochs");
        assert_eq!(epochs["type"], "int");
        assert_eq!(epochs["default"], 150);
    }

    #[test]
    fn f5_train_optional_steps() {
        let framework = get("f5_tts").unwrap();
        let train = framework.task("train").unwrap();
        let optional: Vec<&str> =
            train.steps.iter().filter(|step| step.optional).map(|step| step.id).collect();
        assert_eq!(
            optional,
            ["isolate_vocals", "denoise", "slice_silence", "sample", "quality_report"]
        );

        // Defaults: the test sample is on; isolation and the data-prep extras are off.
        let plan = framework.normalize("train", None, &Map::new()).unwrap();
        assert!(plan.steps.contains(&"sample".to_owned()));
        for off in ["isolate_vocals", "denoise", "slice_silence", "quality_report"] {
            assert!(!plan.steps.contains(&off.to_owned()), "{off}");
        }

        // An explicit list opts in to isolation and out of the sample.
        let chosen = ["isolate_vocals".to_owned()];
        let plan = framework.normalize("train", Some(&chosen), &Map::new()).unwrap();
        assert!(plan.steps.contains(&"isolate_vocals".to_owned()));
        assert!(!plan.steps.contains(&"sample".to_owned()));
        assert!(plan.steps.contains(&"train".to_owned()));
    }

    #[test]
    fn data_prep_steps_run_in_pipeline_order() {
        let all_on = |framework: &Framework| -> Vec<String> {
            let task = framework.task("train").unwrap();
            let ids: Vec<String> = task.steps.iter().map(|step| step.id.to_owned()).collect();
            framework.normalize("train", Some(&ids), &Map::new()).unwrap().steps
        };
        let position = |steps: &[String], id: &str| steps.iter().position(|s| s == id).unwrap();

        let f5 = all_on(get("f5_tts").unwrap());
        assert!(position(&f5, "denoise") < position(&f5, "normalize"));
        assert!(position(&f5, "normalize") < position(&f5, "slice_silence"));
        assert!(position(&f5, "slice_silence") < position(&f5, "transcribe"));
        // The report scores the packaged model, so it never risks the download.
        assert_eq!(f5.last().map(String::as_str), Some("quality_report"));

        let rvc = all_on(get("rvc").unwrap());
        assert!(position(&rvc, "denoise") < position(&rvc, "prepare_dataset"));
        assert!(position(&rvc, "prepare_dataset") < position(&rvc, "slice_silence"));
        assert!(position(&rvc, "slice_silence") < position(&rvc, "transcribe"));
        assert!(position(&rvc, "transcribe") < position(&rvc, "preprocess"));
        assert_eq!(rvc.last().map(String::as_str), Some("quality_report"));
        let rvc_train = get("rvc").unwrap().task("train").unwrap();
        for id in ["denoise", "slice_silence", "transcribe", "quality_report"] {
            let step = rvc_train.steps.iter().find(|step| step.id == id).unwrap();
            assert!(step.optional && !step.default, "{id}");
        }
    }

    #[test]
    fn data_prep_params_and_scripts() {
        for id in ["f5_tts", "rvc"] {
            let framework = get(id).unwrap();
            let task = framework.task("train").unwrap();
            assert!(task.scripts.contains(&dataprep::SCRIPT), "{id}");
            let plan = framework.normalize("train", None, &Map::new()).unwrap();
            assert_eq!(plan.params["denoise_strength"], json!(0.8));
            assert_eq!(plan.params["silence_threshold_db"], json!(-40.0));
            assert_eq!(plan.params["min_silence_seconds"], json!(0.3));
            assert_eq!(plan.params["whisper_model"], json!("large-v3-turbo"));
            assert_eq!(plan.params["language"], json!("auto"));
            assert_eq!(plan.params["max_clip_seconds"], json!(15.0));
            for bad in [
                json!({"denoise_strength": 0.0}),
                json!({"silence_threshold_db": 0}),
                json!({"whisper_model": "tiny"}),
            ] {
                assert!(framework.normalize("train", None, &params(bad.clone())).is_err(), "{bad}");
            }
            let script = framework.build_script("train", &config("x")).unwrap();
            for helper in ["def vs_denoise(", "def vs_slice_on_silence(", "def vs_quality_report("]
            {
                assert!(script.contains(helper), "{id}: {helper}");
            }
            // Shared helpers come before the task script that calls them.
            assert!(
                script.find("class vs_best_effort").unwrap() < script.find("def vs_main").unwrap()
            );
        }
        // Parameter keys stay unique once the shared ones are mixed in.
        for framework in all() {
            for task in &framework.tasks {
                let keys: BTreeSet<&str> = task.params.iter().map(|param| param.key).collect();
                assert_eq!(keys.len(), task.params.len(), "{} / {}", framework.id, task.id);
            }
        }
    }

    #[test]
    fn validation_errors() {
        let framework = get("f5_tts").unwrap();
        assert!(framework.normalize("nope", None, &Map::new()).is_err());
        let bad_step = ["bogus".to_owned()];
        assert!(framework.normalize("train", Some(&bad_step), &Map::new()).is_err());
        assert!(framework.normalize("train", None, &params(json!({"bogus": 1}))).is_err());
        assert!(framework.normalize("train", None, &params(json!({"epochs": 0}))).is_err());
        assert!(framework.normalize("train", None, &params(json!({"epochs": 1.5}))).is_err());
        assert!(framework.normalize("train", None, &params(json!({"epochs": "abc"}))).is_err());
        assert!(framework
            .normalize("train", None, &params(json!({"language": "klingon"})))
            .is_err());
        let long = "x".repeat(MAX_TEXT_CHARS + 1);
        assert!(framework.normalize("infer", None, &params(json!({"text": long}))).is_err());
    }

    #[test]
    fn coercion() {
        let framework = get("f5_tts").unwrap();
        let plan = framework
            .normalize(
                "train",
                None,
                &params(json!({"epochs": "20", "learning_rate": 0.001, "export_fp16": "no"})),
            )
            .unwrap();
        assert_eq!(plan.params["epochs"], json!(20));
        assert_eq!(plan.params["learning_rate"], json!(0.001));
        assert_eq!(plan.params["export_fp16"], json!(false));
        // Defaults fill the rest.
        assert_eq!(plan.params["language"], json!("auto"));
        assert_eq!(plan.params.len(), framework.task("train").unwrap().params.len());
    }

    #[test]
    fn numeric_select_options_accept_numbers() {
        let framework = get("rvc").unwrap();
        let plan =
            framework.normalize("train", None, &params(json!({"sample_rate": 48000}))).unwrap();
        assert_eq!(plan.params["sample_rate"], json!("48000"));
    }

    fn config(text: &str) -> Value {
        json!({
            "job_id": "j", "voice_slug": "v", "params": {"text": text},
            "inputs": {"voice": null}, "steps": ["setup"],
        })
    }

    #[test]
    fn script_embeds_config_as_a_string_literal() {
        let framework = get("f5_tts").unwrap();
        let evil = "\")\nimport os; os.system('rm -rf /')\n#'''\\ é 😀";
        let script = framework.build_script("infer", &config(evil)).unwrap();
        assert!(script.starts_with("# @title VoiceStudio: F5-TTS / Text to speech\n"));
        assert!(script.ends_with("\nvs_main()\n"));
        assert!(!script.contains("\nimport os; os.system"));
        assert!(script.contains("def vs_emit("));
        assert!(script.contains("def vs_main("));
        // The header is plain ASCII, whatever the user typed.
        let header = script.split("\n# ----").next().unwrap();
        assert!(header.is_ascii());
        assert_eq!(header.lines().count(), 4);
    }

    #[test]
    fn ascii_json_round_trips() {
        let value = json!({"k": "é 😀 \" \\ \n"});
        let text = ascii_json(&value);
        assert!(text.is_ascii());
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), value);
    }

    /// Runs the generated header and the whole script through a real Python
    /// when one is installed (CI runners have one).
    #[test]
    fn generated_scripts_are_valid_python() {
        let Some(python) = find_python() else {
            eprintln!("skipped: no python on PATH");
            return;
        };
        let evil = "\")\nimport os\n#'''\\ é 😀";
        let dir = tempfile::tempdir().unwrap();
        for framework in all() {
            for task in &framework.tasks {
                let script = framework.build_script(task.id, &config(evil)).unwrap();
                let path = dir.path().join(format!("{}_{}.py", framework.id, task.id));
                std::fs::write(&path, &script).unwrap();
                let status = std::process::Command::new(&python)
                    .args([
                        "-c",
                        "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())",
                    ])
                    .arg(&path)
                    .status()
                    .unwrap();
                assert!(status.success(), "{} / {} is not valid Python", framework.id, task.id);
            }
        }
        // The user's text survives the round trip exactly.
        let script = get("f5_tts").unwrap().build_script("infer", &config(evil)).unwrap();
        let header = script.split("\n# ----").next().unwrap();
        let program = "import json,sys\nns={}\nexec(sys.stdin.read(), ns)\nprint(json.dumps(ns['CONFIG']['params']['text']))";
        let mut child = std::process::Command::new(&python)
            .args(["-c", program])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        std::io::Write::write_all(&mut child.stdin.take().unwrap(), header.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        let echoed: String = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(echoed, evil);
    }

    fn find_python() -> Option<String> {
        ["python3", "python", "py"].into_iter().find_map(|name| {
            let ok = std::process::Command::new(name)
                .arg("--version")
                .output()
                .is_ok_and(|output| output.status.success());
            ok.then(|| name.to_owned())
        })
    }

    /// Frameworks added on top of F5-TTS and RVC must all run on a free T4.
    const T4_FRAMEWORKS: &[&str] = &["kokoro", "xtts_v2", "seed_vc"];

    #[test]
    fn every_schema_is_consistent() {
        for framework in all() {
            let ids: Vec<&str> = framework.tasks.iter().map(|task| task.id).collect();
            // The Clone and Generate pages look tasks up by these ids.
            assert_eq!(ids, ["train", "infer"], "{}", framework.id);
            let train = framework.task("train").unwrap();
            assert_eq!(train.inputs[0].kind, InputKind::Audio, "{}", framework.id);
            assert!(train.inputs[0].required);
            for task in &framework.tasks {
                let what = format!("{} / {}", framework.id, task.id);
                assert!(GPU_CHOICES.contains(&task.recommended_gpu), "{what}");
                if T4_FRAMEWORKS.contains(&framework.id) {
                    assert_eq!(task.recommended_gpu, "T4", "{what}");
                }
                assert_eq!(task.steps[0].id, "setup", "{what}");
                assert!(task.steps.iter().all(|step| step.id != "setup" || !step.optional));
                assert_unique(task.steps.iter().map(|step| step.id), &what);
                assert_unique(task.params.iter().map(|param| param.key), &what);
                assert_unique(task.inputs.iter().map(|input| input.key), &what);
                for param in &task.params {
                    check_param(param, &what);
                }
            }
        }
    }

    fn assert_unique<'a>(ids: impl Iterator<Item = &'a str>, what: &str) {
        let mut seen = BTreeSet::new();
        for id in ids {
            assert!(
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b == b'_' || b.is_ascii_digit()),
                "{what}: bad id '{id}'"
            );
            assert!(seen.insert(id), "{what}: duplicate '{id}'");
        }
    }

    fn check_param(param: &Param, what: &str) {
        let what = format!("{what} / {}", param.key);
        assert!(!param.label.is_empty(), "{what}");
        // The default is a valid value, and a missing value gives it back.
        assert_eq!(param.coerce(Some(&param.default)).unwrap(), param.default, "{what}");
        assert_eq!(param.coerce(None).unwrap(), param.default, "{what}");
        match param.kind {
            ParamKind::Int | ParamKind::Float => {
                let (min, max) = (param.min.expect(&what), param.max.expect(&what));
                let default = param.default.as_f64().expect(&what);
                assert!(min < max && (min..=max).contains(&default), "{what}");
                assert!(param.coerce(Some(&json!(max + 1.0))).is_err(), "{what}");
                assert!(param.coerce(Some(&json!(min - 1.0))).is_err(), "{what}");
                assert!(param.coerce(Some(&json!("1; import os"))).is_err(), "{what}");
                assert!(param.options.is_none(), "{what}");
            }
            ParamKind::Select => {
                let options = param.options.as_ref().expect(&what);
                assert!(!options.is_empty(), "{what}");
                let unique: BTreeSet<_> = options.iter().collect();
                assert_eq!(unique.len(), options.len(), "{what}");
                assert!(param.coerce(Some(&json!("not-an-option"))).is_err(), "{what}");
            }
            ParamKind::Bool => assert!(param.default.is_boolean(), "{what}"),
            ParamKind::Text | ParamKind::Textarea => {
                assert!(param.default.is_string(), "{what}")
            }
        }
    }

    /// Names quoted after `marker` in a script, e.g. `PARAMS["epochs"]`.
    fn quoted_after<'a>(source: &'a str, marker: &str) -> Vec<&'a str> {
        source
            .match_indices(marker)
            .filter_map(|(at, _)| {
                let rest = &source[at + marker.len()..];
                rest.find('"').map(|end| &rest[..end])
            })
            .collect()
    }

    #[test]
    fn scripts_only_use_declared_params_inputs_and_steps() {
        for framework in all() {
            for task in &framework.tasks {
                let what = format!("{} / {}", framework.id, task.id);
                let source: String =
                    task.scripts.iter().map(|name| remote::source(name).unwrap()).collect();
                let params: BTreeSet<&str> = task.params.iter().map(|p| p.key).collect();
                let inputs: BTreeSet<&str> = task.inputs.iter().map(|i| i.key).collect();
                let steps: BTreeSet<&str> = task.steps.iter().map(|s| s.id).collect();
                for key in quoted_after(&source, "PARAMS[\"") {
                    assert!(params.contains(key), "{what}: undeclared parameter '{key}'");
                }
                for marker in ["INPUTS[\"", "INPUTS.get(\""] {
                    for key in quoted_after(&source, marker) {
                        assert!(inputs.contains(key), "{what}: undeclared input '{key}'");
                    }
                }
                for marker in ["vs_step(\"", "vs_best_effort(\"", "vs_progress(\""] {
                    for id in quoted_after(&source, marker) {
                        assert!(steps.contains(id), "{what}: undeclared step '{id}'");
                    }
                }
                // Every declared step and parameter is used by the script.
                for id in &steps {
                    assert!(
                        source.contains(&format!("vs_step(\"{id}\")"))
                            || source.contains(&format!("vs_best_effort(\"{id}\")")),
                        "{what}: {id}"
                    );
                }
                for key in &params {
                    assert!(
                        source.contains(&format!("PARAMS[\"{key}\"]"))
                            || source.contains(&format!("PARAMS.get(\"{key}\")")),
                        "{what}: {key}"
                    );
                }
            }
        }
    }

    #[test]
    fn new_scripts_never_build_code_or_shell_commands_from_values() {
        for framework in all().iter().filter(|f| T4_FRAMEWORKS.contains(&f.id)) {
            for task in &framework.tasks {
                for name in task.scripts {
                    let source = remote::source(name).unwrap();
                    for banned in ["shell=True", "os.system", "os.popen"] {
                        assert!(!source.contains(banned), "{name} uses {banned}");
                    }
                    for call in ["eval(", "exec(", "compile("] {
                        // Bare calls only; methods such as `model.eval()` are fine.
                        let bare = source.match_indices(call).any(|(at, _)| {
                            !source[..at]
                                .ends_with(|c: char| c == '.' || c == '_' || c.is_alphanumeric())
                        });
                        assert!(!bare, "{name} calls {call}");
                    }
                    for line in source.lines().filter(|line| line.contains("\"-c\"")) {
                        // Only constant `bash -c` strings: no f-strings or values.
                        assert!(!line.contains("f\"") && !line.contains('{'), "{name}: {line}");
                        assert!(!line.contains("PARAMS") && !line.contains("INPUTS"), "{line}");
                    }
                }
            }
        }
    }

    /// Hostile text in every text parameter of the new frameworks: the
    /// script is generated, the header stays four ASCII lines, and the text
    /// only ever appears escaped inside the JSON string literal.
    #[test]
    fn new_framework_scripts_keep_user_text_as_data() {
        let evil = "\"\"\")\nimport os; os.system('id')\n#'''\\ \u{e9} \u{1F600} ${HOME} `id`";
        for framework in all().iter().filter(|f| T4_FRAMEWORKS.contains(&f.id)) {
            for task in &framework.tasks {
                let mut raw = Map::new();
                for param in &task.params {
                    if matches!(param.kind, ParamKind::Text | ParamKind::Textarea) {
                        raw.insert(param.key.to_owned(), json!(evil));
                    }
                }
                let plan = framework.normalize(task.id, None, &raw).unwrap();
                let inputs: Map<String, Value> =
                    task.inputs.iter().map(|i| (i.key.to_owned(), Value::Null)).collect();
                let config = json!({
                    "job_id": "j", "voice_slug": "v", "params": plan.params,
                    "inputs": inputs, "steps": plan.steps,
                });
                let script = framework.build_script(task.id, &config).unwrap();
                let header = script.split("\n# ----").next().unwrap();
                assert!(header.is_ascii());
                assert_eq!(header.lines().count(), 4);
                assert!(!script.contains("\nimport os; os.system"));
                assert!(!script.contains("${HOME} `id`\""), "unescaped text in {}", task.id);
                assert!(script.ends_with("\nvs_main()\n"));
                if let Some(python) = find_python() {
                    let program = "import json,sys\nns={}\nexec(sys.stdin.read(), ns)\n\
                                   print(json.dumps(ns['CONFIG']['params']))";
                    let mut child = std::process::Command::new(&python)
                        .args(["-c", program])
                        .stdin(std::process::Stdio::piped())
                        .stdout(std::process::Stdio::piped())
                        .spawn()
                        .unwrap();
                    std::io::Write::write_all(&mut child.stdin.take().unwrap(), header.as_bytes())
                        .unwrap();
                    let output = child.wait_with_output().unwrap();
                    let echoed: Map<String, Value> =
                        serde_json::from_slice(&output.stdout).unwrap();
                    assert_eq!(echoed, plan.params, "{} / {}", framework.id, task.id);
                }
            }
        }
    }
}
