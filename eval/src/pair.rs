//! Two small records the reports share: [`Pair`] and [`BinaryId`].

use serde::{Deserialize, Serialize};

/// A value in the reference and in the candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pair<T> {
    /// The reference's.
    pub(crate) reference: T,
    /// The candidate's.
    pub(crate) candidate: T,
}

impl<T> Pair<T> {
    /// The pair of `reference` and `candidate`.
    pub(crate) fn new(reference: T, candidate: T) -> Pair<T> {
        Pair { reference, candidate }
    }

    /// `f` of both values.
    pub(crate) fn map<U>(self, mut f: impl FnMut(T) -> U) -> Pair<U> {
        Pair { reference: f(self.reference), candidate: f(self.candidate) }
    }
}

impl<T: PartialEq> Pair<T> {
    /// The two values differ.
    pub(crate) fn differ(&self) -> bool {
        self.reference != self.candidate
    }
}

/// A binary as the records name it: path (or file name) and SHA-256.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct BinaryId {
    /// The path or file name.
    pub(crate) path: String,
    /// The file's SHA-256.
    pub(crate) sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_objects() {
        let p = Pair::new(Some(true), None);
        assert_eq!(serde_json::to_string(&p).unwrap(), r#"{"reference":true,"candidate":null}"#);
        let b = BinaryId { path: "intone-v6".into(), sha256: "a07c".into() };
        assert_eq!(serde_json::to_string(&b).unwrap(), r#"{"path":"intone-v6","sha256":"a07c"}"#);
        assert_eq!(serde_json::from_str::<BinaryId>(&serde_json::to_string(&b).unwrap()).unwrap(), b);
        assert!(Pair::new(0, 1).differ() && !Pair::new(2, 2).differ());
    }
}
