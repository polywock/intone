//! Threshold checks: what each one measures ([`CheckId`]), where it applies ([`Scope`]), and how
//! the noise floor holds it ([`Tier`], [`Class`]).

use crate::intent::IntentMetric;
use crate::run::MatrixCase;
use crate::thresholds::Op;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A per-render metric held to a limit, per render and pooled over renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RenderMetric {
    NullDb,
    NullWindowDb,
    LsdDbMean,
    LsdDbP95,
    F0CentsP50,
    F0CentsP95,
    F0VoicingMismatch,
    LoudnessLu,
    LengthFrames,
}

/// A count the noise floor budgets per class ([`crate::noise_floor::apply`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Budget {
    /// Inputs where a failure of the class is tolerated.
    Inputs,
    /// Of those, inputs where the reference never fails the class.
    UnseenInputs,
}

/// What a check measures; displayed, parsed and serialized as `section.metric`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CheckId {
    /// `notes` exit codes differ.
    NotesExitCodeMismatch,
    /// `notes` succeeded without a readable detection document.
    NotesUnreadable,
    NotesCacheInconsistent,
    DetectionFlips,
    /// Agreement coverage, of one input or pooled.
    DetectionCoverage,
    /// Pooled onset error, median.
    DetectionOnsetMsP50,
    DetectionOnsetMsP95,
    DetectionOffsetMsP95,
    /// Pooled pitch-centre error, median.
    DetectionPitchCentsP50,
    DetectionPitchCentsP95,
    /// Pooled decision flips per reference note.
    DetectionFlipsFraction,
    /// A tempo found by one build only.
    ContextPresenceMismatch,
    ContextTuningCents,
    ContextBpmRatioDeviation,
    /// Beat time difference, 95th percentile.
    ContextBeatMsP95,
    ContextKeyMismatch,
    ContextKeyMismatches,
    RenderExitCodeMismatch,
    RenderUnmeasurable,
    Render(RenderMetric),
    /// A percentile (50 or 95) of a metric over the renders held to the thresholds.
    RenderPooled(RenderMetric, u8),
    /// The identity render against its input: null residual over the file.
    IdentityInputNullDb,
    /// Null residual of the worst window.
    IdentityInputNullWindowDb,
    IdentityInputLengthFrames,
    IdentityInputUnmeasurable,
    /// Metric `metric` of the intent check of render case `case`.
    Intent {
        case: MatrixCase,
        metric: IntentMetric,
    },
    /// One synthetic input the reference scores and the candidate does not.
    TruthUnscored,
    /// Note F-measure lost on one synthetic input.
    TruthNoteFDrop,
    /// Mean note F-measure lost.
    TruthMeanNoteFDrop,
    /// Pooled pitch error p95 gained.
    TruthPitchP95Increase,
    /// Mean sibilant IoU lost.
    TruthSibilantIouDrop,
    /// Mean tuning error gained.
    TruthTuningErrorIncrease,
    /// A noise-floor budget of class `class`.
    NoiseFloor {
        class: Class,
        budget: Budget,
    },
}

/// How a check is held to the noise floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tier {
    /// Its absolute limit: exit codes, unreadable notes, cache, unmeasurable renders, ground truth.
    Hard,
    /// A discrete decision (key, tuning, tempo, notes), or a check following one: per input it may
    /// disagree only where the reference does.
    Decision,
    /// A continuous measure: its absolute limit, except where the reference exceeds it within the
    /// noise floor.
    Quality,
}

/// A decision of the detection that decision checks follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Group {
    Key,
    /// Peak of a whole-cent histogram.
    Tuning,
    Tempo,
    /// Note splits, merges, boundaries and flags.
    Notes,
}

/// What the noise floor is kept by: a decision group, or the check itself for a quality check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// The checks that follow one decision.
    Group(Group),
    Render(RenderMetric),
    /// One intent check that follows no decision.
    Intent {
        case: MatrixCase,
        metric: IntentMetric,
    },
}

impl Class {
    /// The tier of this class's checks.
    pub(crate) fn tier(self) -> Tier {
        match self {
            Class::Group(_) => Tier::Decision,
            Class::Render(_) | Class::Intent { .. } => Tier::Quality,
        }
    }
}

/// The checks without fields, for [`CheckId::from_str`].
const PLAIN: [CheckId; 29] = {
    use CheckId::*;
    [
        NotesExitCodeMismatch,
        NotesUnreadable,
        NotesCacheInconsistent,
        DetectionFlips,
        DetectionCoverage,
        DetectionOnsetMsP50,
        DetectionOnsetMsP95,
        DetectionOffsetMsP95,
        DetectionPitchCentsP50,
        DetectionPitchCentsP95,
        DetectionFlipsFraction,
        ContextPresenceMismatch,
        ContextTuningCents,
        ContextBpmRatioDeviation,
        ContextBeatMsP95,
        ContextKeyMismatch,
        ContextKeyMismatches,
        RenderExitCodeMismatch,
        RenderUnmeasurable,
        IdentityInputNullDb,
        IdentityInputNullWindowDb,
        IdentityInputLengthFrames,
        IdentityInputUnmeasurable,
        TruthUnscored,
        TruthNoteFDrop,
        TruthMeanNoteFDrop,
        TruthPitchP95Increase,
        TruthSibilantIouDrop,
        TruthTuningErrorIncrease,
    ]
};

impl CheckId {
    /// The section of the name.
    fn section(self) -> &'static str {
        use CheckId::*;
        match self {
            NotesExitCodeMismatch | NotesUnreadable | NotesCacheInconsistent => "notes",
            DetectionFlips
            | DetectionCoverage
            | DetectionOnsetMsP50
            | DetectionOnsetMsP95
            | DetectionOffsetMsP95
            | DetectionPitchCentsP50
            | DetectionPitchCentsP95
            | DetectionFlipsFraction => "detection",
            ContextPresenceMismatch
            | ContextTuningCents
            | ContextBpmRatioDeviation
            | ContextBeatMsP95
            | ContextKeyMismatch
            | ContextKeyMismatches => "context",
            RenderExitCodeMismatch | RenderUnmeasurable | Render(_) | RenderPooled(..) => "render",
            IdentityInputNullDb | IdentityInputNullWindowDb | IdentityInputLengthFrames | IdentityInputUnmeasurable => {
                "identity"
            }
            Intent { .. } => "intent",
            TruthUnscored
            | TruthNoteFDrop
            | TruthMeanNoteFDrop
            | TruthPitchP95Increase
            | TruthSibilantIouDrop
            | TruthTuningErrorIncrease => "truth",
            NoiseFloor { .. } => "noise_floor",
        }
    }

    pub(crate) fn is_truth(self) -> bool {
        self.section() == "truth"
    }

    /// Tier of the check at `scope`, and the classes its noise floor is kept by (none if hard).
    /// Pooled checks are handled by [`crate::noise_floor::apply`] on their own.
    pub(crate) fn classify(self, scope: &Scope) -> (Tier, Vec<Class>) {
        use CheckId::*;
        let decision = |g: &[Group]| (Tier::Decision, g.iter().map(|&g| Class::Group(g)).collect());
        let hard = (Tier::Hard, Vec::new());
        if *scope == Scope::Pooled {
            return hard;
        }
        match self {
            NotesExitCodeMismatch
            | NotesUnreadable
            | NotesCacheInconsistent
            | RenderExitCodeMismatch
            | RenderUnmeasurable
            | TruthUnscored
            | TruthNoteFDrop
            | TruthMeanNoteFDrop
            | TruthPitchP95Increase
            | TruthSibilantIouDrop
            | TruthTuningErrorIncrease
            // An unedited render must null against its input, whatever the reference does.
            | IdentityInputNullDb
            | IdentityInputNullWindowDb
            | IdentityInputLengthFrames
            | IdentityInputUnmeasurable
            // Made only pooled.
            | DetectionOnsetMsP50
            | DetectionOnsetMsP95
            | DetectionOffsetMsP95
            | DetectionPitchCentsP50
            | DetectionPitchCentsP95
            | DetectionFlipsFraction
            | ContextKeyMismatches
            | RenderPooled(..)
            | NoiseFloor { .. } => hard,
            ContextKeyMismatch => decision(&[Group::Key]),
            ContextTuningCents => decision(&[Group::Tuning]),
            // The tempo map, and what quantizing to it does.
            ContextBpmRatioDeviation | ContextBeatMsP95 | ContextPresenceMismatch => decision(&[Group::Tempo]),
            DetectionFlips | DetectionCoverage => decision(&[Group::Notes]),
            Intent { case, metric } => match case.intent() {
                Some(crate::intent::Intent::Quantize) => decision(&[Group::Tempo]),
                // Pitch correction snaps to the detected key, around the detected tuning.
                Some(crate::intent::Intent::Center) => decision(&[Group::Key, Group::Tuning]),
                _ => (Tier::Quality, vec![Class::Intent { case, metric }]),
            },
            Render(m) => (Tier::Quality, vec![Class::Render(m)]),
        }
    }
}

impl fmt::Display for CheckId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use CheckId::*;
        let metric = match self {
            Render(m) => return write!(f, "render.{m}"),
            RenderPooled(m, q) => return write!(f, "render.{m}.pooled_p{q}"),
            Intent { case, metric } => return write!(f, "intent.{case}.{metric}"),
            NoiseFloor { class, budget } => return write!(f, "noise_floor.{class}.{budget}"),
            NotesExitCodeMismatch | RenderExitCodeMismatch => "exit_code_mismatch",
            NotesUnreadable => "unreadable",
            NotesCacheInconsistent => "cache_inconsistent",
            DetectionFlips => "flips",
            DetectionCoverage => "coverage",
            DetectionOnsetMsP50 => "onset_ms_p50",
            DetectionOnsetMsP95 => "onset_ms_p95",
            DetectionOffsetMsP95 => "offset_ms_p95",
            DetectionPitchCentsP50 => "pitch_cents_p50",
            DetectionPitchCentsP95 => "pitch_cents_p95",
            DetectionFlipsFraction => "flips_fraction",
            ContextPresenceMismatch => "presence_mismatch",
            ContextTuningCents => "tuning_cents",
            ContextBpmRatioDeviation => "bpm_ratio_deviation",
            ContextBeatMsP95 => "beat_ms_p95",
            ContextKeyMismatch => "key_mismatch",
            ContextKeyMismatches => "key_mismatches",
            RenderUnmeasurable => "unmeasurable",
            IdentityInputNullDb => "input_null_db",
            IdentityInputNullWindowDb => "input_null_window_db",
            IdentityInputLengthFrames => "input_length_frames",
            IdentityInputUnmeasurable => "input_unmeasurable",
            TruthUnscored => "unscored",
            TruthNoteFDrop => "note_f_drop",
            TruthMeanNoteFDrop => "mean_note_f_drop",
            TruthPitchP95Increase => "pitch_p95_increase",
            TruthSibilantIouDrop => "sibilant_iou_drop",
            TruthTuningErrorIncrease => "tuning_error_increase",
        };
        write!(f, "{}.{metric}", self.section())
    }
}

impl FromStr for CheckId {
    type Err = String;

    fn from_str(s: &str) -> Result<CheckId, String> {
        let with_fields = match s.split_once('.') {
            Some(("render", rest)) => match rest.split_once(".pooled_p") {
                Some((m, q)) => m.parse().ok().zip(q.parse().ok()).map(|(m, q)| CheckId::RenderPooled(m, q)),
                None => rest.parse().ok().map(CheckId::Render),
            },
            Some(("intent", rest)) => rest.split_once('.').and_then(|(case, metric)| {
                Some(CheckId::Intent { case: case.parse().ok()?, metric: metric.parse().ok()? })
            }),
            Some(("noise_floor", rest)) => rest.rsplit_once('.').and_then(|(class, budget)| {
                Some(CheckId::NoiseFloor { class: class.parse().ok()?, budget: budget.parse().ok()? })
            }),
            _ => None,
        };
        with_fields.or_else(|| PLAIN.into_iter().find(|c| c.to_string() == s)).ok_or_else(|| format!("no check {s:?}"))
    }
}

impl fmt::Display for Class {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Class::Group(g) => g.fmt(f),
            Class::Render(m) => CheckId::Render(m).fmt(f),
            Class::Intent { case, metric } => CheckId::Intent { case, metric }.fmt(f),
        }
    }
}

impl FromStr for Class {
    type Err = String;

    fn from_str(s: &str) -> Result<Class, String> {
        if let Ok(g) = s.parse() {
            return Ok(Class::Group(g));
        }
        match s.parse() {
            Ok(CheckId::Render(m)) => Ok(Class::Render(m)),
            Ok(CheckId::Intent { case, metric }) => Ok(Class::Intent { case, metric }),
            _ => Err(format!("no class {s:?}")),
        }
    }
}

/// Reads a value from its name, as its [`FromStr`] parses it.
fn from_name<'de, D: Deserializer<'de>, T: FromStr<Err = String>>(d: D) -> Result<T, D::Error> {
    String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
}

impl Serialize for CheckId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for CheckId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<CheckId, D::Error> {
        from_name(d)
    }
}

impl Serialize for Class {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Class {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Class, D::Error> {
        from_name(d)
    }
}

crate::named_by_serde!(RenderMetric, Budget, Group);

/// The name of [`Scope::Pooled`].
const POOLED: &str = "pooled";

/// Where a check applies, serialized as `pooled`, the input's id, or `input / case`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Scope {
    /// Every input, pooled.
    Pooled,
    Input(String),
    Render {
        input: String,
        case: String,
    },
}

impl Scope {
    /// The input of a per-input or per-render scope.
    pub(crate) fn input(&self) -> Option<&str> {
        match self {
            Scope::Pooled => None,
            Scope::Input(input) | Scope::Render { input, .. } => Some(input),
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scope::Pooled => f.write_str(POOLED),
            Scope::Input(input) => f.write_str(input),
            Scope::Render { input, case } => write!(f, "{input} / {case}"),
        }
    }
}

impl Serialize for Scope {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// One threshold check.
#[derive(Clone, Debug, Serialize)]
#[expect(clippy::struct_field_names, reason = "`check` is a serialized report field")]
pub(crate) struct Check {
    pub(crate) check: CheckId,
    pub(crate) scope: Scope,
    pub(crate) value: f64,
    pub(crate) limit: f64,
    /// Side of the limit the value must stay on.
    pub(crate) op: Op,
    pub(crate) pass: bool,
    /// Distance past the limit; orders failures (0 when passing).
    pub(crate) severity: f64,
    /// Fails its absolute limit but passes within the reference's noise floor.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) tolerated: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) note: String,
}

/// `check @ scope: value op limit (note)`.
impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} @ {}: {:.4} {} {:.4}", self.check, self.scope, self.value, self.op, self.limit)?;
        if !self.note.is_empty() {
            write!(f, " ({})", self.note)?;
        }
        Ok(())
    }
}

/// Orders failures first, worst first.
pub(crate) fn sort_checks(checks: &mut [Check]) {
    checks.sort_by(|a, b| a.pass.cmp(&b.pass).then(b.severity.total_cmp(&a.severity)));
}

/// A check of `value` against `limit`.
pub(crate) fn check(id: CheckId, scope: &Scope, value: f64, op: Op, limit: f64, note: impl Into<String>) -> Check {
    let pass = op.within(value, limit);
    let severity = match op {
        _ if pass => 0.0,
        Op::AtMost => (value - limit) / limit.abs().max(1e-3),
        Op::AtLeast => (limit - value) / limit.abs().max(1e-3),
    };
    Check {
        check: id,
        scope: scope.clone(),
        value,
        limit,
        op,
        pass,
        severity: if severity.is_nan() { f64::INFINITY } else { severity },
        tolerated: false,
        note: note.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_order_failures_by_severity() {
        let x = Scope::Input("x".into());
        let a = check(CheckId::DetectionFlips, &x, 1.0, Op::AtMost, 2.0, "");
        let b = check(CheckId::DetectionFlips, &x, 3.0, Op::AtMost, 2.0, "");
        let c = check(CheckId::DetectionCoverage, &x, 0.5, Op::AtLeast, 0.9, "");
        assert!(a.pass && !b.pass && !c.pass);
        assert!((b.severity - 0.5).abs() < 1e-12 && (c.severity - 0.4 / 0.9).abs() < 1e-12);
        let mut v = vec![a, c, b];
        sort_checks(&mut v);
        assert_eq!(v.iter().map(|c| c.value).collect::<Vec<_>>(), [3.0, 0.5, 1.0]);
        let n = check(
            CheckId::Render(RenderMetric::NullDb),
            &Scope::Input("a".into()),
            -50.0,
            Op::AtMost,
            -60.0,
            "at 1.00 s",
        );
        assert_eq!(n.to_string(), "render.null_db @ a: -50.0000 <= -60.0000 (at 1.00 s)");
    }

    #[test]
    fn scopes_display_as_input_and_case() {
        let r = Scope::Render { input: "cases.x".into(), case: "identity".into() };
        assert_eq!((r.to_string(), r.input()), ("cases.x / identity".into(), Some("cases.x")));
        assert_eq!(serde_json::to_string(&Scope::Pooled).unwrap(), "\"pooled\"");
        assert_eq!((Scope::Pooled.input(), Scope::Input("a".into()).to_string()), (None, "a".to_string()));
    }

    #[test]
    fn check_ids_are_named_section_dot_metric() {
        use RenderMetric::*;
        let drift = CheckId::Intent { case: MatrixCase::Drift0, metric: IntentMetric::DriftRatio };
        let key_budget = CheckId::NoiseFloor { class: Class::Group(Group::Key), budget: Budget::UnseenInputs };
        let f0_budget = CheckId::NoiseFloor { class: Class::Render(RenderMetric::F0CentsP95), budget: Budget::Inputs };
        let names = [
            (CheckId::NotesExitCodeMismatch, "notes.exit_code_mismatch"),
            (CheckId::RenderExitCodeMismatch, "render.exit_code_mismatch"),
            (CheckId::DetectionFlipsFraction, "detection.flips_fraction"),
            (CheckId::ContextKeyMismatches, "context.key_mismatches"),
            (CheckId::Render(RenderMetric::F0VoicingMismatch), "render.f0_voicing_mismatch"),
            (CheckId::RenderPooled(RenderMetric::LsdDbMean, 95), "render.lsd_db_mean.pooled_p95"),
            (CheckId::IdentityInputNullWindowDb, "identity.input_null_window_db"),
            (drift, "intent.drift0.drift_ratio"),
            (CheckId::TruthTuningErrorIncrease, "truth.tuning_error_increase"),
            (key_budget, "noise_floor.key.unseen_inputs"),
            (f0_budget, "noise_floor.render.f0_cents_p95.inputs"),
        ];
        for (id, name) in names {
            assert_eq!((id.to_string(), serde_json::to_value(id).unwrap()), (name.to_string(), name.into()));
            assert_eq!(name.parse(), Ok(id));
        }
        assert!(CheckId::TruthNoteFDrop.is_truth() && !CheckId::DetectionCoverage.is_truth());
        let metrics = [
            (NullDb, "null_db"),
            (NullWindowDb, "null_window_db"),
            (LsdDbMean, "lsd_db_mean"),
            (LsdDbP95, "lsd_db_p95"),
            (F0CentsP50, "f0_cents_p50"),
            (F0CentsP95, "f0_cents_p95"),
            (F0VoicingMismatch, "f0_voicing_mismatch"),
            (LoudnessLu, "loudness_lu"),
            (LengthFrames, "length_frames"),
        ];
        for (metric, name) in metrics {
            assert_eq!((metric.to_string(), name.parse()), (name.to_string(), Ok(metric)));
        }
    }

    #[test]
    fn every_name_reads_back_as_its_check_or_class() {
        let classes = [Group::Key, Group::Tuning, Group::Tempo, Group::Notes]
            .map(Class::Group)
            .into_iter()
            .chain([Class::Render(RenderMetric::LoudnessLu)])
            .chain([Class::Intent { case: MatrixCase::Leveling, metric: IntentMetric::LevelSpreadRatio }]);
        for class in classes {
            assert_eq!(class.to_string().parse(), Ok(class));
            assert_eq!(serde_json::from_value::<Class>(serde_json::to_value(class).unwrap()).unwrap(), class);
        }
        for id in PLAIN {
            assert_eq!(id.to_string().parse(), Ok(id));
        }
        let names: std::collections::BTreeSet<String> = PLAIN.iter().map(CheckId::to_string).collect();
        assert_eq!(names.len(), PLAIN.len());
        // Also as map keys.
        let by_check: std::collections::BTreeMap<CheckId, u8> =
            serde_json::from_str(r#"{"detection.flips": 1}"#).unwrap();
        assert_eq!(by_check[&CheckId::DetectionFlips], 1);
        for unknown in ["render.null", "intent.drift0", "noise_floor.key", "detection", "truth.unscored.x"] {
            assert_eq!(unknown.parse::<CheckId>(), Err(format!("no check {unknown:?}")));
        }
        // A hard or pooled check is no class.
        for no_class in ["identity.input_null_db", "render.lsd_db_mean.pooled_p95", "keys"] {
            assert_eq!(no_class.parse::<Class>(), Err(format!("no class {no_class:?}")));
        }
    }

    #[test]
    fn classes_follow_the_tiers() {
        let render = |case: &str| Scope::Render { input: "a".into(), case: case.into() };
        let input = Scope::Input("corpus.x".into());
        let intent = |case: MatrixCase, metric: IntentMetric| CheckId::Intent { case, metric };
        let (key, tuning, tempo) = (Class::Group(Group::Key), Class::Group(Group::Tuning), Class::Group(Group::Tempo));
        assert_eq!(CheckId::ContextKeyMismatch.classify(&input), (Tier::Decision, vec![key]));
        assert_eq!(CheckId::ContextKeyMismatches.classify(&Scope::Pooled).0, Tier::Hard);
        let quantize = intent(MatrixCase::Quantize16, IntentMetric::GridDistanceRatio);
        assert_eq!(quantize.classify(&render("quantize16")).1, [tempo]);
        let center = intent(MatrixCase::Center100Snap, IntentMetric::MedianGridDeviationCents);
        assert_eq!(center.classify(&render("center100_snap")).1, [key, tuning]);
        let f0 = RenderMetric::F0CentsP95;
        assert_eq!(CheckId::Render(f0).classify(&render("pitch_up3")), (Tier::Quality, vec![Class::Render(f0)]));
        let drift = Class::Intent { case: MatrixCase::Drift0, metric: IntentMetric::DriftRatio };
        let drift_check = intent(MatrixCase::Drift0, IntentMetric::DriftRatio);
        assert_eq!(drift_check.classify(&render("drift0")), (Tier::Quality, vec![drift]));
        assert_eq!(drift.to_string(), drift_check.to_string());
        assert_eq!(CheckId::TruthNoteFDrop.classify(&Scope::Input("synth.x".into())).0, Tier::Hard);
        assert_eq!(CheckId::RenderExitCodeMismatch.classify(&render("identity")).0, Tier::Hard);
        for c in [CheckId::IdentityInputNullDb, CheckId::IdentityInputNullWindowDb, CheckId::IdentityInputUnmeasurable]
        {
            assert_eq!(c.classify(&input), (Tier::Hard, Vec::new()), "{c}");
        }
        assert_eq!((Class::Group(Group::Notes).tier(), Class::Render(f0).tier()), (Tier::Decision, Tier::Quality));
    }
}
