//! `--preset`: named starting points of note edits and tools for a sound. A preset fills only
//! what the edits file leaves open, and every flag given overrides it.

use super::layers::PartialEdit;
use crate::settings::{RetuneMode, ToolSettings};
use clap::ValueEnum;

/// A named sound: note edits and tools to start from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Preset {
    /// Flat syllables that leap between scale tones: retuned at once, no vibrato, steps from note
    /// to note, half the notes scattered.
    Robot,
    /// The robot gone metallic: ring-modulated in tune, a little brighter.
    Machine,
    /// Deep and huge: down a fourth, darker formants, an octave-down voice under it.
    Monster,
    /// A small ensemble: harmony a third and a fifth up, a double, bloomed in, gentle vibrato.
    Choir,
    /// Chopped on sixteenths and tightly tuned, with a double.
    Trance,
    /// Long notes freeze into drones over a sub voice, the vowel slowly wobbling.
    Drone,
}

/// Sets `setting` to `value` unless something set it already.
fn fill<T>(setting: &mut Option<T>, value: T) {
    setting.get_or_insert(value);
}

/// A setting the preset table spells as flag text, which is valid.
fn parsed<T: std::str::FromStr>(text: &str) -> T {
    text.parse().unwrap_or_else(|_| unreachable!("the preset setting {text:?} parses"))
}

impl Preset {
    /// Fills what `all` (the edits file's edit of every note) and `tools` leave open.
    pub(super) fn fill(self, all: &mut PartialEdit, tools: &mut ToolSettings) {
        match self {
            Preset::Robot | Preset::Machine => {
                fill(&mut tools.retune, 0.0);
                fill(&mut tools.retune_mode, RetuneMode::Classic);
                fill(&mut all.modulation, 0.0);
                fill(&mut tools.pitch_transition, 0.0);
                fill(&mut tools.scatter, parsed("2:50"));
                if self == Preset::Machine {
                    fill(&mut tools.ring, parsed("1:30"));
                    fill(&mut all.formant_cents, 150.0);
                }
            }
            Preset::Monster => {
                fill(&mut all.pitch_cents, -500.0);
                fill(&mut all.formant_cents, -400.0);
                fill(&mut tools.sub, parsed("60"));
            }
            Preset::Choir => {
                fill(&mut tools.harmony, parsed("3,5:45"));
                fill(&mut tools.double, 60.0);
                fill(&mut tools.bloom, 60.0);
                fill(&mut tools.vibrato, parsed("25"));
            }
            Preset::Trance => {
                fill(&mut tools.gate, parsed("1/16"));
                fill(&mut tools.retune, 15.0);
                fill(&mut tools.retune_mode, RetuneMode::Classic);
                fill(&mut tools.double, 40.0);
            }
            Preset::Drone => {
                fill(&mut tools.freeze, 0.3);
                fill(&mut tools.sub, parsed("50"));
                fill(&mut tools.wobble, parsed("200:0.25"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::MacroSettings;

    #[test]
    fn every_preset_is_in_range_and_fills_only_what_is_open() {
        for &preset in Preset::value_variants() {
            let (mut all, mut tools) = (PartialEdit::default(), ToolSettings::default());
            preset.fill(&mut all, &mut tools);
            assert!(tools.uses_tools(), "{preset:?} switches a tool on");
            let settings = MacroSettings { tools, ..MacroSettings::default() };
            assert_eq!(settings.check(), Ok(()), "{preset:?}");
        }
        let mut all = PartialEdit { modulation: Some(0.5), ..PartialEdit::default() };
        let mut tools = ToolSettings { retune: Some(40.0), ..ToolSettings::default() };
        Preset::Robot.fill(&mut all, &mut tools);
        assert_eq!((all.modulation, tools.retune), (Some(0.5), Some(40.0)), "what was set stays");
        assert_eq!(tools.pitch_transition, Some(0.0), "the rest is filled");
    }
}
