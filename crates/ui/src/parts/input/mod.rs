mod edit;

use super::press::Focus;
use crate::keys::*;
use crate::theme::*;
use edit::Edit;
use gpui::{
    App, Bounds, ClipboardItem, Context, CursorStyle, ElementId, ElementInputHandler, Entity, EntityInputHandler, EventEmitter,
    FocusHandle, Focusable, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement, Pixels, Point, Render, Role, ShapedLine, SharedString, StatefulInteractiveElement, Styled, TextAlign,
    UTF16Selection, UnderlineStyle, Window, canvas, div, fill, point, prelude::FluentBuilder, px, size,
};
use std::ops::Range;
use zeroize::Zeroizing;

pub enum InputEvent {
    Changed,
    /// Comes after `Changed`: the text is from the clipboard, so it is complete.
    Pasted,
    Enter,
}

/// One line of text. It is a view of its own, because it keeps the text: make it once and draw the `Entity`.
pub struct TextInput {
    focus: FocusHandle,
    ring: Focus,
    name: SharedString,
    placeholder: SharedString,
    edit: Edit,
    accepts: fn(char) -> bool,
    secret: bool,
    /// Only for a secret: the user asked to see it.
    shown: bool,
    wrong: bool,
    height: Pixels,
    /// Space on the right for a button that lies on the input.
    right: Pixels,
    /// How far a long text is moved to the left, so that the cursor can be seen.
    moved: Pixels,
    selecting: bool,
    drawn: Option<(ShapedLine, Bounds<Pixels>)>,
}
impl EventEmitter<InputEvent> for TextInput {}
impl Focusable for TextInput {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

const DOT: char = '•';

impl TextInput {
    /// `name` is for screen readers.
    pub fn new(name: impl Into<SharedString>, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle().tab_stop(true);
        Self {
            ring: Focus::new(focus.clone()),
            focus,
            name: name.into(),
            placeholder: "".into(),
            edit: Edit::default(),
            accepts: |c| !c.is_control(),
            secret: false,
            shown: false,
            wrong: false,
            height: px(36.0),
            right: px(11.0),
            moved: px(0.0),
            selecting: false,
            drawn: None,
        }
    }
    pub fn placeholder(mut self, text: impl Into<SharedString>) -> Self {
        self.placeholder = text.into();
        self
    }
    /// Dots instead of the text. It cannot be copied, and input methods and screen readers do not get it.
    pub fn secret(mut self) -> Self {
        self.secret = true;
        self
    }
    /// Other characters are left out, also when they are pasted.
    pub fn only(mut self, accepts: fn(char) -> bool) -> Self {
        self.accepts = accepts;
        self
    }
    /// 42 px, as in a sheet, with space for a button on the right.
    pub fn tall(mut self) -> Self {
        (self.height, self.right) = (px(42.0), px(62.0));
        self
    }
    pub fn text(&self) -> &str {
        self.edit.text()
    }
    /// Does not send [`InputEvent::Changed`].
    pub fn set_text(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.edit.reset(text.into());
        cx.notify();
    }
    pub fn is_shown(&self) -> bool {
        self.shown
    }
    /// Shows the text of a secret, or hides it again.
    pub fn set_shown(&mut self, shown: bool, cx: &mut Context<Self>) {
        self.shown = shown;
        cx.notify();
    }
    /// A red edge.
    pub fn set_wrong(&mut self, wrong: bool, cx: &mut Context<Self>) {
        self.wrong = wrong;
        cx.notify();
    }

    fn dotted(&self) -> bool {
        self.secret && !self.shown
    }
    /// What is drawn for a part of the text.
    fn visible(&self, part: Range<usize>) -> String {
        let part = &self.text()[part];
        if self.dotted() {
            part.chars().map(|_| DOT).collect()
        } else {
            part.to_owned()
        }
    }
    /// A place in the text, as a place in what is drawn.
    fn visible_place(&self, at: usize) -> usize {
        if self.dotted() {
            self.text()[..at].chars().count() * DOT.len_utf8()
        } else {
            at
        }
    }
    fn real_place(&self, at: usize) -> usize {
        if !self.dotted() {
            return at;
        }
        self.text()
            .char_indices()
            .nth(at / DOT.len_utf8())
            .map_or(self.text().len(), |(i, _)| i)
    }

    fn moved_cursor(&mut self, window: &Window, cx: &mut Context<Self>) {
        window.notify_text_selection_changed(&self.focus);
        cx.notify();
    }
    /// Does `f`, and says that the text changed if it did.
    fn change(&mut self, window: &Window, cx: &mut Context<Self>, f: impl FnOnce(&mut Edit)) {
        let before = Zeroizing::new(self.text().to_owned());
        f(&mut self.edit);
        window.notify_text_input_changed(&self.focus);
        cx.notify();
        if self.text() != *before {
            cx.emit(InputEvent::Changed);
        }
    }
    fn cleaned(&self, text: &str) -> String {
        text.chars().filter(|c| (self.accepts)(*c)).collect()
    }
    fn paste(&mut self, _: &Paste, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            // Keys are often copied with the end of their line.
            let text = Zeroizing::new(self.cleaned(text.trim()));
            self.change(window, cx, |e| e.replace(None, &text));
            cx.emit(InputEvent::Pasted);
        }
    }
    /// Returns if there was something to copy. A secret never goes to the clipboard.
    fn copy_selection(&self, cx: &mut Context<Self>) -> bool {
        let selected = &self.text()[self.edit.selection()];
        if self.secret || selected.is_empty() {
            return false;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(selected.to_owned()));
        true
    }

    fn place_at(&self, position: Point<Pixels>) -> usize {
        let Some((line, bounds)) = &self.drawn else { return 0 };
        let at = line.closest_index_for_x(position.x - bounds.left() + self.moved);
        if self.text().is_empty() { 0 } else { self.real_place(at) }
    }
    fn mouse_down(&mut self, e: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if e.click_count > 1 {
            self.edit.select_all();
        } else {
            self.edit.go(self.place_at(e.position), e.modifiers.shift);
            self.selecting = true;
        }
        self.moved_cursor(window, cx);
    }

    /// Everything that depends on the width: the line, and how far it is moved.
    fn shape(&mut self, bounds: Bounds<Pixels>, window: &mut Window) {
        let style = window.text_style();
        let empty = self.text().is_empty();
        let text = if empty {
            self.placeholder.to_string()
        } else {
            self.visible(0..self.text().len())
        };
        let mut run = style.to_run(text.len());
        run.color = if empty { FOG } else { PAPER }.into();
        let mut runs = vec![run.clone()];
        if let Some(marked) = self.edit.marked.clone().filter(|_| !empty) {
            let (from, to) = (self.visible_place(marked.start), self.visible_place(marked.end));
            let underline = Some(UnderlineStyle {
                thickness: px(1.0),
                ..Default::default()
            });
            let part = |len: usize, underline| gpui::TextRun {
                len,
                underline,
                ..run.clone()
            };
            runs = vec![part(from, None), part(to - from, underline), part(text.len() - to, None)];
            runs.retain(|r| r.len > 0);
        }
        let line = window
            .text_system()
            .shape_line(text.into(), style.font_size.to_pixels(window.rem_size()), &runs, None);
        let cursor = if empty {
            px(0.0)
        } else {
            line.x_for_index(self.visible_place(self.edit.cursor()))
        };
        let room = (bounds.size.width - CURSOR).max(px(0.0));
        let most = if empty { px(0.0) } else { (line.width() - room).max(px(0.0)) };
        self.moved = self.moved.clamp((cursor - room).max(px(0.0)), cursor).min(most);
        // Scroll masked text by whole bullets so the left edge never cuts through one.
        if self.dotted() && !empty && self.moved > px(0.0) {
            let dot = line.x_for_index(DOT.len_utf8());
            if dot > px(0.0) {
                self.moved = (dot * (self.moved / dot).ceil()).min(cursor);
            }
        }
        self.drawn = Some((line, bounds));
    }
    fn paint(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((line, bounds)) = self.drawn.clone() else { return };
        let focused = self.focus.is_focused(window);
        let middle = bounds.center().y;
        let tall = |from: Pixels, width: Pixels| {
            let at = point(bounds.left() - self.moved + from, middle - px(9.0));
            Bounds::new(at, size(width, px(18.0)))
        };
        let selection = self.edit.selection();
        let (from, to) = (
            line.x_for_index(self.visible_place(selection.start)),
            line.x_for_index(self.visible_place(selection.end)),
        );
        window.with_content_mask(Some(gpui::ContentMask { bounds }), |window| {
            if focused && !selection.is_empty() {
                window.paint_quad(fill(tall(from, to - from), SELECTION));
            }
            let height = window.line_height();
            let origin = point(bounds.left() - self.moved, middle - height / 2.0);
            // A line that cannot be drawn is a missing glyph at most. The text itself is safe.
            line.paint(origin, height, TextAlign::Left, None, window, cx).ok();
            if focused && selection.is_empty() {
                let x = if self.text().is_empty() { px(0.0) } else { from };
                window.paint_quad(fill(tall(x, CURSOR), PAPER));
            }
        });
    }
}
const CURSOR: Pixels = px(1.5);
const SELECTION: gpui::Rgba = hex(0x2a5a8c);

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range: Range<usize>,
        actual: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        let range = self.edit.of_utf16(range);
        actual.replace(self.edit.to_utf16(range.clone()));
        Some(self.visible(range))
    }
    fn selected_text_range(&mut self, _: bool, _: &mut Window, _: &mut Context<Self>) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.edit.to_utf16(self.edit.selection()),
            reversed: self.edit.reversed(),
        })
    }
    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        self.edit.marked.clone().map(|m| self.edit.to_utf16(m))
    }
    fn unmark_text(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        self.edit.marked = None;
        cx.notify();
    }
    fn replace_text_in_range(&mut self, range: Option<Range<usize>>, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        let range = range.map(|r| self.edit.of_utf16(r));
        let new = self.cleaned(text);
        if new.is_empty() && !text.is_empty() {
            return;
        }
        self.change(window, cx, |e| e.replace(range, &new));
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        text: &str,
        _: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let range = range.map(|r| self.edit.of_utf16(r));
        let new = self.cleaned(text);
        self.change(window, cx, |e| e.compose(range, &new));
    }
    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        bounds: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let (line, _) = self.drawn.as_ref()?;
        let range = self.edit.of_utf16(range);
        let x = |at: usize| bounds.left() - self.moved + line.x_for_index(self.visible_place(at));
        Some(Bounds::from_corners(
            point(x(range.start), bounds.top()),
            point(x(range.end), bounds.bottom()),
        ))
    }
    fn character_index_for_point(&mut self, at: Point<Pixels>, _: &mut Window, _: &mut Context<Self>) -> Option<usize> {
        let at = self.place_at(at);
        Some(self.edit.to_utf16(at..at).start)
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let role = if self.secret { Role::PasswordInput } else { Role::TextInput };
        let field = div()
            .id(ElementId::View(cx.entity_id()))
            .relative()
            .role(role)
            .debug_selector(|| self.name.to_string())
            .aria_label(self.name.clone())
            .aria_placeholder(self.placeholder.clone())
            .when(!self.secret, |d| d.aria_value(self.text().to_owned()))
            .key_context(TEXT)
            .track_focus(&self.focus)
            .cursor(CursorStyle::IBeam)
            .w_full()
            .h(self.height)
            .pl(px(11.0))
            .pr(self.right)
            .rounded(px(8.0))
            .border_1()
            .border_color(if self.wrong { RED } else { EDGE })
            .bg(CANVAS)
            .text_size(px(14.0))
            .when(!self.focus.is_focused(window) && !self.wrong, |d| {
                d.hover(|s| s.border_color(FOG))
            })
            .on_mouse_down(MouseButton::Left, cx.listener(Self::mouse_down))
            .child(line(cx.entity()))
            // For the mouse too: here the next key lands.
            .child(self.ring.ring(px(8.0), true));
        self.listen(field, cx)
    }
}
type Field = gpui::Stateful<gpui::Div>;
impl TextInput {
    fn listen(&self, field: Field, cx: &mut Context<Self>) -> Field {
        /// Actions that only move the cursor.
        macro_rules! moves {
            ($field:expr, $($action:ident => $f:expr),* $(,)?) => {
                $field$(.on_action(cx.listener(|this, _: &$action, window, cx| {
                    let f: fn(&mut Edit) = $f;
                    f(&mut this.edit);
                    this.moved_cursor(window, cx);
                })))*
            };
        }
        macro_rules! changes {
            ($field:expr, $($action:ident => $f:expr),* $(,)?) => {
                $field$(.on_action(cx.listener(|this, _: &$action, window, cx| {
                    let f: fn(&mut Edit) = $f;
                    this.change(window, cx, f);
                })))*
            };
        }
        let field = moves!(field,
            Left => |e| e.left(false),
            Right => |e| e.right(false),
            SelectLeft => |e| e.left(true),
            SelectRight => |e| e.right(true),
            Start => |e| e.go(0, false),
            End => |e| e.go(e.text().len(), false),
            SelectToStart => |e| e.go(0, true),
            SelectToEnd => |e| e.go(e.text().len(), true),
            SelectAll => |e| e.select_all(),
        );
        let field = changes!(field,
            Backspace => |e| e.remove(e.previous(e.cursor())),
            Delete => |e| e.remove(e.next(e.cursor())),
            DeleteToStart => |e| e.remove(0),
            Undo => |e| e.undo(),
            Redo => |e| e.redo(),
        );
        field
            .on_action(cx.listener(Self::paste))
            .on_action(cx.listener(|this, _: &Copy, _, cx| {
                this.copy_selection(cx);
            }))
            .on_action(cx.listener(|this, _: &Cut, window, cx| {
                if this.copy_selection(cx) {
                    this.change(window, cx, |e| e.replace(None, ""));
                }
            }))
            .on_action(cx.listener(|_, _: &Enter, _, cx| cx.emit(InputEvent::Enter)))
    }
}
/// The text, the selection and the cursor, and what the mouse does while its button is down.
fn line(input: Entity<TextInput>) -> impl IntoElement {
    let shaped = input.clone();
    canvas(
        move |bounds, window, cx| shaped.update(cx, |input, _| input.shape(bounds, window)),
        move |bounds, (), window, cx| {
            let (focus, selecting) = (input.read(cx).focus.clone(), input.read(cx).selecting);
            window.handle_input(&focus, ElementInputHandler::new(bounds, input.clone()), cx);
            input.update(cx, |input, cx| input.paint(window, cx));
            if !selecting {
                return;
            }
            // The mouse may leave the input while it selects.
            window.on_mouse_event({
                let input = input.clone();
                move |e: &MouseMoveEvent, phase, window, cx| {
                    if phase.capture() {
                        input.update(cx, |input, cx| {
                            input.edit.go(input.place_at(e.position), true);
                            input.moved_cursor(window, cx);
                        });
                    }
                }
            });
            window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                if phase.capture() {
                    input.update(cx, |input, _| input.selecting = false);
                }
            });
        },
    )
    .size_full()
}
