//! Freeze: each long held stretch stops moving after a while and holds one moment of its sound,
//! pitch and vibrato included, as a steady drone, then ends as sung.

use super::control::BuiltElement;
use super::curves::pitch::{held_span, is_sung};
use super::point_curve::{Ends, PointCurve, TimeMap};

/// The end (s) of a held stretch that plays as sung after the drone.
const RELEASE_S: f64 = 0.15;
/// The shortest drone (s); a stretch with less room is left as sung.
const MIN_DRONE_S: f64 = 0.1;
/// The output time (s) in which a drone catches up with the source where it ends.
const CATCH_UP_S: f64 = 0.005;

/// Freezes the sung `elements` from `after_s` into their held stretch until [`RELEASE_S`] before
/// its end: their time maps hold the source there.
pub(crate) fn freeze(elements: &mut [BuiltElement], after_s: f64) {
    let spans: Vec<Option<(f64, f64)>> =
        (0..elements.len()).map(|k| is_sung(&elements[k]).then(|| held_span(elements, k))).collect();
    for (el, span) in elements.iter_mut().zip(spans) {
        let Some((start, end)) = span else { continue };
        let (from, to) = (start + after_s, end - RELEASE_S);
        if to - from < MIN_DRONE_S {
            continue;
        }
        let (t0, duration) = (el.start_time(), el.duration());
        let (a, b) = ((from - t0).max(0.0), (to - t0).min(duration));
        if b - a > CATCH_UP_S {
            el.time_map = held(&el.time_map, a, b);
        }
    }
}

/// `map` holding its source time at `a` until shortly before `b`, then catching up with it at `b`
/// (element time, `a < b`).
fn held(map: &TimeMap, a: f64, b: f64) -> TimeMap {
    let knots = || map.x().iter().copied().zip(map.y().iter().copied());
    let still = map.at(a, Ends::Hold);
    let (x, y): (Vec<f64>, Vec<f64>) = knots()
        .take_while(|&(x, _)| x < a)
        .chain([(a, still), (b - CATCH_UP_S, still), (b, map.at(b, Ends::Hold))])
        .chain(knots().filter(|&(x, _)| x > b))
        .unzip();
    PointCurve::new(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_map_stands_still_then_catches_up() {
        // An element whose first second plays at half speed, then at full speed.
        let map = PointCurve::new(vec![0.0, 1.0, 2.0], vec![0.0, 0.5, 1.5]);
        let h = held(&map, 0.4, 1.6);
        let close = |got: &[f64], want: &[f64]| {
            got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12)
        };
        assert!(close(h.x(), &[0.0, 0.4, 1.595, 1.6, 2.0]), "{:?}", h.x());
        assert!(close(h.y(), &[0.0, 0.2, 0.2, 1.1, 1.5]), "{:?}", h.y());
        // Before and after, the map as it was; between, one moment.
        for t in [0.1, 0.3, 1.7, 1.9] {
            assert!((h.at(t, Ends::Hold) - map.at(t, Ends::Hold)).abs() < 1e-12, "{t}");
        }
        assert!((h.at(1.0, Ends::Hold) - 0.2).abs() < 1e-12);
        // Held to the element's end, it still ends where the source does.
        let to_end = held(&map, 0.4, 2.0);
        assert_eq!((to_end.x().last(), to_end.y().last()), (Some(&2.0), Some(&1.5)));
        assert_eq!(to_end.inverse_at(1.5, Ends::Extrapolate), 2.0);
    }
}
