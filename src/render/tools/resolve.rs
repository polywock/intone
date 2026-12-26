//! Fills in the tuning anchor, tempo and snap scale from the musical context, or detects them.

use super::quantize::first_quarter_s;
use crate::analysis::Detection;
use crate::error::{Error, Result};
use crate::musical::key::detect_key;
use crate::musical::tempo::detect_tempo;
use crate::musical::tempo::map::tempo_map;
use crate::musical::tempo::{QuarterAnchor, TempoMap, TempoRegion};
use crate::musical::tuning::detect_tuning;
use crate::musical::{Key, MusicalContext};
use crate::rational::Rational32;
use crate::render::scale::ScaleLadder;
use crate::render::settings::{MacroSettings, ScaleClasses, SnapScale, TempoGrid, TempoSpec, ToolSettings};
use crate::timbre::{Timbre, measure_notes};

/// [`MacroSettings`] with the musical context filled in.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedMacros {
    pub(crate) tools: ToolSettings,
    /// The [tuning anchor](crate::MusicalContext::tuning_anchor).
    pub(crate) tuning_anchor: f64,
    /// Anchor (absolute cents) of the grid pitch correction corrects to.
    pub(crate) document_anchor: f64,
    /// The pitch classes to snap to, if snapping.
    pub(crate) scale: Option<ScaleClasses>,
    pub(crate) tempo: Option<TempoSpec>,
    /// Timbre of each note for the tools that follow it; empty if none is on.
    pub(crate) timbres: Vec<Timbre>,
    /// Scale the arpeggio and harmony follow: the snap scale, or the key's.
    pub(crate) melody_scale: Option<ScaleClasses>,
    /// Scale retuning pulls onto and scatter jumps along: the snap scale or the given key's; none
    /// means every semitone.
    pub(crate) tone_scale: Option<ScaleClasses>,
}

impl ResolvedMacros {
    /// The tempo, which `tool` needs: `Error::Input` without one.
    pub(super) fn tempo_for(&self, tool: &str) -> Result<&TempoSpec> {
        self.tempo.as_ref().ok_or_else(|| Error::input(format!("{tool}: no tempo was given or detected")))
    }

    /// The melody scale's ladder at the tuning anchor, which `tool` needs: `Error::Input` without
    /// a scale.
    pub(super) fn melody_ladder_for(&self, tool: &str) -> Result<ScaleLadder> {
        let scale = self
            .melody_scale
            .as_ref()
            .ok_or_else(|| Error::input(format!("{tool}: no key or snap scale was given or detected")))?;
        Ok(ScaleLadder::new(scale, self.tuning_anchor))
    }

    /// The ladder retuning pulls onto and scatter jumps along, on the grid pitch correction
    /// corrects to: the tone scale, or every semitone.
    pub(super) fn tone_ladder(&self) -> ScaleLadder {
        match &self.tone_scale {
            Some(scale) => ScaleLadder::new(scale, self.document_anchor),
            None => ScaleLadder::chromatic(self.document_anchor),
        }
    }
}

/// Tempo map for key detection: the map, or a grid's first quarter as common time.
fn key_tempo(tempo: Option<&TempoSpec>) -> Option<TempoMap> {
    match tempo? {
        TempoSpec::Map(m) => Some(m.clone()),
        TempoSpec::Grid(grid) => {
            let t0 = grid.t0();
            let anchors = [
                QuarterAnchor { quarter: Rational32::ZERO, time: t0 },
                QuarterAnchor { quarter: Rational32::ONE, time: t0 + grid.quarter_s() },
            ];
            let regions = [TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) }];
            // Unchecked: a grid far from time 0 may give two anchors at the same time, which
            // `TempoMap::from_anchors` would reject.
            Some(tempo_map(&anchors, &regions))
        }
    }
}

/// The pitch classes of `key`'s scale.
fn scale_of(key: Key) -> Option<ScaleClasses> {
    ScaleClasses::new(key.scale_pitch_classes())
}

/// `Error::Input` unless the first quarter of `tempo` is within [`TempoGrid::QUARTER_RANGE_S`]: the
/// automatic grid's level and pulse tables grow with it.
fn check_quantize_tempo(tempo: &TempoSpec) -> Result<()> {
    let quarter_s = first_quarter_s(tempo);
    if TempoGrid::QUARTER_RANGE_S.contains(&quarter_s) {
        return Ok(());
    }
    Err(Error::input(format!(
        "quantize: the tempo's first quarter lasts {quarter_s} s, outside {:?}",
        TempoGrid::QUARTER_RANGE_S
    )))
}

/// `settings` with what they leave open taken from `context`, or detected. `Error::Input` if a
/// quantize tempo's first quarter is outside [`TempoGrid::QUARTER_RANGE_S`].
pub(crate) fn resolve(
    settings: &MacroSettings,
    detection: &Detection,
    context: Option<&MusicalContext>,
) -> Result<ResolvedMacros> {
    let (notes, engine) = (&detection.notes, &detection.engine);
    let tuning = match (settings.tuning_anchor, context) {
        (Some(t), _) => t,
        (None, Some(c)) => c.tuning_anchor,
        (None, None) => detect_tuning(notes, engine),
    };
    let snap_auto = matches!(settings.snap_scale, Some(SnapScale::Auto));
    let arpeggio = settings.tools.arpeggio.is_some();
    // The arpeggio and the harmony voices follow the snap scale, or without one the key's.
    let melodic = arpeggio || settings.tools.harmony.is_some();
    let wants_key = snap_auto || (melodic && settings.snap_scale.is_none());
    let quantize = settings.tools.quantize.is_some();
    let gate = settings.tools.gate.is_some();
    let tempo = match &settings.tempo {
        Some(tempo) => Some(tempo.clone()),
        None if quantize || arpeggio || gate || wants_key => {
            let detected = match context {
                Some(c) => c.tempo.clone(),
                None => detect_tempo(notes, engine)?,
            };
            detected.map(TempoSpec::Map)
        }
        None => None,
    };
    if let Some(t) = tempo.as_ref().filter(|_| quantize) {
        check_quantize_tempo(t)?;
    }
    let key_scale = if wants_key {
        let key = match (settings.key, context) {
            (Some(k), _) => Some(k),
            // The context's key was detected with its own tuning and tempo; a request that
            // overrides either detects the key again.
            (None, Some(c)) if settings.tuning_anchor.is_none() && settings.tempo.is_none() => c.key,
            _ => detect_key(notes, engine, key_tempo(tempo.as_ref()).as_ref(), tuning)?,
        };
        key.and_then(scale_of)
    } else {
        None
    };
    let scale = match &settings.snap_scale {
        None => None,
        Some(SnapScale::Classes(classes)) => Some(classes.clone()),
        Some(SnapScale::Auto) => key_scale.clone(),
    };
    let melody_scale = if melodic { scale.clone().or(key_scale) } else { None };
    // Retuning and scatter go by what was asked for: they do not look for a key of their own.
    let tones = settings.tools.retune.is_some() || settings.tools.scatter.is_some();
    let tone_scale = if tones { scale.clone().or_else(|| settings.key.and_then(scale_of)) } else { None };
    let document_anchor =
        settings.document_tuning_anchor.unwrap_or(MacroSettings::DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS);
    let tools = &settings.tools;
    let timbres = if tools.de_ess.is_some() || tools.voice_size.is_some() || tools.vowel_guard {
        measure_notes(&detection.audio, &notes.iter().collect::<Vec<_>>())
    } else {
        Vec::new()
    };
    Ok(ResolvedMacros {
        tools: settings.tools.clone(),
        tuning_anchor: tuning,
        document_anchor,
        scale,
        tempo,
        timbres,
        melody_scale,
        tone_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::Key;
    use crate::musical::key::KeyMode;
    use crate::musical::pitch::PitchClass;
    use crate::render::settings::{Quantize, ToolSettings};

    #[test]
    fn auto_snap_scale_redetects_the_key_when_tuning_or_tempo_is_overridden() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let marker = Key { tonic: PitchClass::wrapping(6), mode: KeyMode::Minor };
        let ctx = MusicalContext { key: Some(marker), ..ctx.clone() };
        let auto = MacroSettings {
            tools: ToolSettings { pitch_correction: Some(0.0), ..ToolSettings::default() },
            snap_scale: Some(SnapScale::Auto),
            ..MacroSettings::default()
        };
        let scale = |s: &MacroSettings| resolve(s, det, Some(&ctx)).unwrap().scale.map(|c| c.classes().to_vec());
        assert_eq!(scale(&auto), Some(marker.scale_pitch_classes()), "the context's key");
        let given = Key { tonic: PitchClass::wrapping(2), mode: KeyMode::Major };
        assert_eq!(scale(&MacroSettings { key: Some(given), ..auto.clone() }), Some(given.scale_pitch_classes()));
        let detected = |s: &MacroSettings| {
            let r = resolve(s, det, None).unwrap();
            detect_key(&det.notes, &det.engine, key_tempo(r.tempo.as_ref()).as_ref(), r.tuning_anchor)
                .unwrap()
                .map(Key::scale_pitch_classes)
        };
        for s in [
            MacroSettings { tuning_anchor: Some(6010.0), ..auto.clone() },
            MacroSettings { tempo: Some(TempoSpec::Grid(TempoGrid::new(0.1, 0.5, 2).unwrap())), ..auto.clone() },
        ] {
            assert_eq!(scale(&s), detected(&s), "{s:?}: re-detected");
            assert_ne!(scale(&s), Some(marker.scale_pitch_classes()), "{s:?}");
        }
    }

    #[test]
    fn the_arpeggio_takes_the_snap_scale_or_else_the_keys() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let key = Key { tonic: PitchClass::wrapping(9), mode: KeyMode::Major };
        let ctx = MusicalContext { key: Some(key), ..ctx.clone() };
        let arpeggio = ToolSettings { arpeggio: Some("1/8".parse().unwrap()), ..ToolSettings::default() };
        let melody =
            |s: &MacroSettings| resolve(s, det, Some(&ctx)).unwrap().melody_scale.map(|c| c.classes().to_vec());
        let on = MacroSettings { tools: arpeggio, ..MacroSettings::default() };
        assert_eq!(melody(&on), Some(key.scale_pitch_classes()), "the context's key");
        assert_eq!(resolve(&on, det, Some(&ctx)).unwrap().scale, None, "which pitch correction does not snap to");
        let given = Key { tonic: PitchClass::wrapping(2), mode: KeyMode::Minor };
        assert_eq!(melody(&MacroSettings { key: Some(given), ..on.clone() }), Some(given.scale_pitch_classes()));
        let classes = ScaleClasses::new(vec![PitchClass::wrapping(0), PitchClass::wrapping(7)]).unwrap();
        let snapped = MacroSettings { snap_scale: Some(SnapScale::Classes(classes.clone())), ..on.clone() };
        assert_eq!(melody(&snapped), Some(classes.classes().to_vec()), "the snap scale, when one is given");
        assert_eq!(melody(&MacroSettings::default()), None, "off: no scale is looked for");
    }

    #[test]
    fn retuning_takes_the_scale_given_and_looks_for_none() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        // The context has a key, which retuning does not go by: only what the request gives.
        let detected = Key { tonic: PitchClass::wrapping(9), mode: KeyMode::Major };
        let ctx = MusicalContext { key: Some(detected), ..ctx.clone() };
        let retune = ToolSettings { retune: Some(0.0), ..ToolSettings::default() };
        let on = MacroSettings { tools: retune, ..MacroSettings::default() };
        let scale = |s: &MacroSettings| resolve(s, det, Some(&ctx)).unwrap().tone_scale.map(|c| c.classes().to_vec());
        assert_eq!(scale(&on), None, "no scale given: every semitone");
        let given = Key { tonic: PitchClass::wrapping(2), mode: KeyMode::Minor };
        assert_eq!(scale(&MacroSettings { key: Some(given), ..on.clone() }), Some(given.scale_pitch_classes()));
        let classes = ScaleClasses::new(vec![PitchClass::wrapping(0), PitchClass::wrapping(7)]).unwrap();
        let snapped = MacroSettings { snap_scale: Some(SnapScale::Classes(classes.clone())), ..on.clone() };
        assert_eq!(scale(&snapped), Some(classes.classes().to_vec()), "the snap scale");
        // Snapping to the key is asking for the detected key's scale.
        let to_key = MacroSettings { snap_scale: Some(SnapScale::Auto), ..on.clone() };
        assert_eq!(scale(&to_key), Some(detected.scale_pitch_classes()));
        assert_eq!(scale(&MacroSettings { key: Some(given), ..MacroSettings::default() }), None, "off");
    }

    #[test]
    fn key_tempo_of_a_grid_is_its_first_quarter_in_common_time() {
        use crate::musical::tempo::MeterChange;
        for (t0, quarter_s) in [(0.1, 0.5), (-3.25, 0.001), (7.0, 3600.0), (1e17, 0.5)] {
            let grid = TempoGrid::new(t0, quarter_s, 3).unwrap();
            let map = key_tempo(Some(&TempoSpec::Grid(grid))).unwrap();
            let t1 = t0 + quarter_s;
            let anchor = |quarter, time| QuarterAnchor { quarter, time };
            assert_eq!(map.anchors(), [anchor(Rational32::ZERO, t0), anchor(Rational32::ONE, t1)]);
            assert_eq!(map.regions(), [TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) }]);
            assert_eq!(map.meter(), [MeterChange::COMMON_TIME]);
            assert_eq!(map.t0(), t0);
            assert_eq!(map.quarter_s(), t1 - t0, "{t0}");
            assert_eq!(map.subdivision(), 2);
        }
    }

    #[test]
    fn quantizing_to_an_absurd_first_quarter_is_an_input_error() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let anchor = |q: i32, time: f64| QuarterAnchor { quarter: Rational32::int(q), time };
        let quantize =
            ToolSettings { quantize: Some("auto:100".parse::<Quantize>().unwrap()), ..ToolSettings::default() };
        let with_quarter = |quarter_s: f64| {
            let map = TempoMap::from_anchors(&[anchor(0, 0.0), anchor(1, quarter_s)], &[]).unwrap();
            let s =
                MacroSettings { tools: quantize.clone(), tempo: Some(TempoSpec::Map(map)), ..MacroSettings::default() };
            resolve(&s, det, Some(ctx))
        };
        for bad in [1e19, 4000.0, 0.0005] {
            let e = with_quarter(bad).unwrap_err();
            assert!(matches!(&e, Error::Input(m) if m.starts_with("quantize: ")), "{bad}: {e}");
        }
        assert!(with_quarter(0.5).is_ok());
    }
}
