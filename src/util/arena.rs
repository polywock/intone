//! A typed arena: objects that refer to each other by [`Id`] instead of by pointer.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::{Index, IndexMut};

/// Index of a `T` in an [`Arena<T>`], typed so ids of different arenas cannot mix.
pub(crate) struct Id<T> {
    index: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Id<T> {
    fn from_index(index: usize) -> Self {
        Id { index: u32::try_from(index).expect("arena index exceeds u32"), _marker: PhantomData }
    }

    /// The allocation's position in its arena.
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
}

impl<T> Clone for Id<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Id<T> {}
impl<T> PartialEq for Id<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}
impl<T> Eq for Id<T> {}
impl<T> Hash for Id<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}
impl<T> fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({})", self.index)
    }
}

/// Append-only storage addressed by [`Id`]; ids stay valid.
#[derive(Clone, Debug)]
pub(crate) struct Arena<T> {
    items: Vec<T>,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Arena { items: Vec::new() }
    }
}

impl<T> Arena<T> {
    pub(crate) fn new() -> Self {
        Self::default()
    }
    /// Stores `item` and returns its id.
    pub(crate) fn alloc(&mut self, item: T) -> Id<T> {
        let id = Id::from_index(self.items.len());
        self.items.push(item);
        id
    }
    /// How many objects the arena holds.
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }
    /// Every object with its id, in allocation order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (Id<T>, &T)> {
        self.items.iter().enumerate().map(|(i, t)| (Id::from_index(i), t))
    }
}

impl<T> Index<Id<T>> for Arena<T> {
    type Output = T;
    fn index(&self, id: Id<T>) -> &T {
        &self.items[id.index()]
    }
}
impl<T> IndexMut<Id<T>> for Arena<T> {
    fn index_mut(&mut self, id: Id<T>) -> &mut T {
        &mut self.items[id.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_name_their_objects() {
        let mut a: Arena<&str> = Arena::new();
        let x = a.alloc("x");
        let y = a.alloc("y");
        assert_ne!(x, y);
        assert_eq!(a[x], "x");
        a[y] = "z";
        assert_eq!(a[y], "z");
        assert_eq!(a.iter().map(|(id, _)| id).collect::<Vec<_>>(), vec![x, y]);
        assert_eq!(a.len(), 2);
        assert_eq!(format!("{y:?}"), "Id(1)");
    }
}
