//! The text of an input, its selection, and undo. All places are bytes, always between two characters.
use std::ops::Range;
use zeroize::Zeroize;

#[derive(Clone, Default, PartialEq)]
struct Moment {
    text: String,
    selection: Range<usize>,
}
/// The text can be a key, so it does not stay in the memory: not the last one, and none that undo keeps.
impl Drop for Moment {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}
/// Has no `Debug`: the text can be a key.
#[derive(Default)]
pub struct Edit {
    now: Moment,
    /// The cursor is at the start of the selection.
    reversed: bool,
    /// What an input method is still composing.
    pub marked: Option<Range<usize>>,
    before: Vec<Moment>,
    undone: Vec<Moment>,
    /// The last change was one more typed character: undo takes them back together.
    typing: bool,
}
impl Edit {
    const UNDO: usize = 100;

    pub fn text(&self) -> &str {
        &self.now.text
    }
    pub fn selection(&self) -> Range<usize> {
        self.now.selection.clone()
    }
    pub fn reversed(&self) -> bool {
        self.reversed
    }
    pub fn cursor(&self) -> usize {
        if self.reversed {
            self.now.selection.start
        } else {
            self.now.selection.end
        }
    }
    /// A new text from outside. There is no way back to the old one.
    pub fn reset(&mut self, text: String) {
        let end = text.len();
        *self = Edit {
            now: Moment {
                text,
                selection: end..end,
            },
            ..Edit::default()
        };
    }
    /// Moves the cursor. `select`: the other end of the selection stays where it is.
    pub fn go(&mut self, to: usize, select: bool) {
        let selection = &self.now.selection;
        let fixed = match (select, self.reversed) {
            (false, _) => to,
            (true, true) => selection.end,
            (true, false) => selection.start,
        };
        self.reversed = to < fixed;
        self.now.selection = to.min(fixed)..to.max(fixed);
        self.typing = false;
    }
    pub fn select_all(&mut self) {
        self.go(0, false);
        self.go(self.now.text.len(), true);
    }
    pub fn previous(&self, at: usize) -> usize {
        self.now.text[..at].char_indices().next_back().map_or(0, |(i, _)| i)
    }
    pub fn next(&self, at: usize) -> usize {
        self.now.text[at..].chars().next().map_or(at, |c| at + c.len_utf8())
    }
    /// Left and right first leave a selection.
    pub fn left(&mut self, select: bool) {
        let selection = self.selection();
        let to = if select || selection.is_empty() {
            self.previous(self.cursor())
        } else {
            selection.start
        };
        self.go(to, select);
    }
    pub fn right(&mut self, select: bool) {
        let selection = self.selection();
        let to = if select || selection.is_empty() {
            self.next(self.cursor())
        } else {
            selection.end
        };
        self.go(to, select);
    }
    /// `None`: the selection, or what is being composed.
    pub fn replace(&mut self, range: Option<Range<usize>>, new: &str) {
        let range = range.or_else(|| self.marked.take()).unwrap_or_else(|| self.selection());
        let typed = new.chars().count() == 1 && range.is_empty();
        if !(typed && self.typing) {
            self.remember();
        }
        self.write(range, new);
        self.typing = typed;
    }
    /// Text of an input method that is not final yet.
    pub fn compose(&mut self, range: Option<Range<usize>>, new: &str) {
        let range = range.or_else(|| self.marked.clone()).unwrap_or_else(|| self.selection());
        if self.marked.is_none() {
            self.remember();
        }
        let start = range.start;
        self.write(range, new);
        self.marked = (!new.is_empty()).then(|| start..start + new.len());
    }
    fn write(&mut self, range: Range<usize>, new: &str) {
        let end = range.start + new.len();
        self.now.text.replace_range(range, new);
        self.now.selection = end..end;
        self.reversed = false;
        self.marked = None;
        self.undone.clear();
    }
    /// Removes the selection. If there is none: up to `to`.
    pub fn remove(&mut self, to: usize) {
        if self.selection().is_empty() {
            self.go(to, true);
        }
        if !self.selection().is_empty() {
            self.replace(None, "");
        }
    }
    fn remember(&mut self) {
        if self.before.len() == Self::UNDO {
            self.before.remove(0);
        }
        self.before.push(self.now.clone());
    }
    pub fn undo(&mut self) {
        if let Some(before) = self.before.pop() {
            self.undone.push(std::mem::replace(&mut self.now, before));
            self.settle();
        }
    }
    pub fn redo(&mut self) {
        if let Some(undone) = self.undone.pop() {
            self.before.push(std::mem::replace(&mut self.now, undone));
            self.settle();
        }
    }
    fn settle(&mut self) {
        (self.reversed, self.marked, self.typing) = (false, None, false);
    }

    /// Input methods count in UTF-16.
    pub fn to_utf16(&self, range: Range<usize>) -> Range<usize> {
        let count = |to: usize| self.now.text[..to].encode_utf16().count();
        count(range.start)..count(range.end)
    }
    pub fn of_utf16(&self, range: Range<usize>) -> Range<usize> {
        let place = |to: usize| {
            let mut left = to;
            let end = self.now.text.char_indices().find(|(_, c)| {
                let here = left == 0;
                left = left.saturating_sub(c.len_utf16());
                here
            });
            end.map_or(self.now.text.len(), |(i, _)| i)
        };
        place(range.start)..place(range.end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(text: &str) -> Edit {
        let mut e = Edit::default();
        text.chars().for_each(|c| e.replace(None, &c.to_string()));
        e
    }
    #[test]
    fn typing_moving_and_removing() {
        let mut e = typed("aéb");
        e.left(false);
        e.left(false);
        assert_eq!(e.cursor(), 1);
        e.remove(e.next(e.cursor()));
        assert_eq!(e.text(), "ab");
        e.remove(e.previous(e.cursor()));
        assert_eq!((e.text(), e.cursor()), ("b", 0));
        e.remove(e.previous(e.cursor()));
        assert_eq!(e.text(), "b");
    }
    #[test]
    fn a_selection_grows_shrinks_and_turns_around() {
        let mut e = typed("abcd");
        e.go(2, false);
        e.left(true);
        assert_eq!((e.selection(), e.cursor()), (1..2, 1));
        e.right(true);
        e.right(true);
        assert_eq!((e.selection(), e.cursor()), (2..3, 3));
        e.left(false);
        assert_eq!((e.selection(), e.cursor()), (2..2, 2));
        e.select_all();
        e.replace(None, "x");
        assert_eq!((e.text(), e.cursor()), ("x", 1));
    }
    #[test]
    fn undo_takes_back_a_word_and_a_paste() {
        let mut e = typed("abc");
        e.replace(None, "PASTED");
        e.undo();
        assert_eq!(e.text(), "abc");
        e.undo();
        assert_eq!(e.text(), "");
        e.undo();
        e.redo();
        e.redo();
        assert_eq!((e.text(), e.cursor()), ("abcPASTED", 9));
        e.redo();
        e.undo();
        e.replace(None, "d");
        e.redo();
        assert_eq!(e.text(), "abcd");
    }
    #[test]
    fn composed_text_is_replaced_by_the_final_one() {
        let mut e = typed("a");
        e.compose(None, "k");
        e.compose(None, "ka");
        assert_eq!((e.text(), e.marked.clone()), ("aka", Some(1..3)));
        e.replace(None, "か");
        assert_eq!((e.text(), e.marked.clone()), ("aか", None));
    }
    #[test]
    fn places_of_input_methods() {
        let mut e = Edit::default();
        e.reset("a😀b".into());
        assert_eq!(e.to_utf16(1..5), 1..3);
        assert_eq!(e.of_utf16(1..3), 1..5);
        assert_eq!(e.of_utf16(3..9), 5..6);
    }
}
