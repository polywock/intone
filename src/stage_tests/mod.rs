//! Stage tests: each input's pipeline stage by stage ([`pipeline`]) and its tempo stages
//! ([`tempo`]). [`pipeline`] needs the `cli` feature.

#[cfg(feature = "cli")]
mod pipeline;
mod tempo;
