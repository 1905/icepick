//! What is new in a request body, compared with an earlier one.
use std::{collections::HashMap, fmt::Write, ops::Range};

/// A shorter run is sent again, even if it was there before.
const WORTH: usize = 32;
/// The list goes into a header.
const MAX_PARTS: usize = 64;

/// `parts` says how to build a body from the old one and `new`: `0+81000 ~2500 83000+900` copies 81,000 bytes from the start of the old one, takes
/// 2,500 of `new`, and copies 900 from 83,000.
pub struct Cut {
    pub parts: String,
    pub new: Vec<u8>,
}
#[derive(Debug, PartialEq)]
enum Part {
    Old(Range<usize>),
    New(Range<usize>),
}

/// How much of two bodies is the same at the start and at the end. Quick, to choose between several old ones.
pub fn alike(old: &[u8], new: &[u8]) -> usize {
    let start = same_start(old, new);
    start + same_end(&old[start..], &new[start..])
}
pub fn cut(old: &[u8], new: &[u8]) -> Cut {
    let mut out = Cut {
        parts: String::new(),
        new: vec![],
    };
    for part in parts(old, new) {
        let gap = if out.parts.is_empty() { "" } else { " " };
        let _ = match part {
            Part::Old(r) => write!(out.parts, "{gap}{}+{}", r.start, r.len()),
            Part::New(r) => {
                out.new.extend_from_slice(&new[r.clone()]);
                write!(out.parts, "{gap}~{}", r.len())
            }
        };
    }
    out
}
fn parts(old: &[u8], new: &[u8]) -> Vec<Part> {
    let start = same_start(old, new);
    let end = same_end(&old[start..], &new[start..]);
    let (old_end, new_end) = (old.len() - end, new.len() - end);
    // Clients also change something old and add something new at once. So what is between start and end is compared piece by piece.
    let mut known = HashMap::new();
    let mut at = start;
    for piece in pieces(&old[start..old_end]) {
        known.entry(piece).or_insert(at);
        at += piece.len();
    }
    // Where each run of pieces is in the new body, and where in the old one.
    let mut runs: Vec<(Range<usize>, Option<usize>)> = vec![];
    let (mut at, mut next) = (start, None);
    for piece in pieces(&new[start..new_end]) {
        let to = at + piece.len();
        let goes_on = next.filter(|n| old[*n..old_end].starts_with(piece));
        let from = goes_on.or_else(|| known.get(piece).copied());
        match runs.last_mut() {
            Some((run, old)) if goes_on.is_some() || (old.is_none() && from.is_none()) => run.end = to,
            _ => runs.push((at..to, from)),
        }
        next = from.map(|from| from + piece.len());
        at = to;
    }
    let mut worth = WORTH;
    loop {
        let mut parts = vec![];
        add(&mut parts, Part::Old(0..start));
        for (run, from) in &runs {
            let from = from.filter(|_| run.len() >= worth);
            add(
                &mut parts,
                from.map_or(Part::New(run.clone()), |from| Part::Old(from..from + run.len())),
            );
        }
        add(&mut parts, Part::Old(old_end..old.len()));
        if parts.len() <= MAX_PARTS {
            return parts;
        }
        worth *= 2;
    }
}
/// Makes the last part longer if this one goes on where it ends.
fn add(parts: &mut Vec<Part>, part: Part) {
    match (parts.last_mut(), part) {
        (_, Part::Old(r) | Part::New(r)) if r.is_empty() => {}
        (Some(Part::Old(last)), Part::Old(r)) if last.end == r.start => last.end = r.end,
        (Some(Part::New(last)), Part::New(r)) if last.end == r.start => last.end = r.end,
        (_, part) => parts.push(part),
    }
}
/// The lines and strings of a JSON text. A picture is one string.
fn pieces(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut before = 0;
    text.split_inclusive(move |b| {
        let end = *b == b'"' || (*b == b'n' && before == b'\\');
        before = *b;
        end
    })
}
fn same_start(a: &[u8], b: &[u8]) -> usize {
    // Whole blocks first: a picture has millions of bytes.
    let blocks = a.as_chunks::<4096>().0.iter().zip(b.as_chunks().0);
    let same = blocks.take_while(|(a, b)| a == b).count() * 4096;
    same + a[same..].iter().zip(&b[same..]).take_while(|(a, b)| a == b).count()
}
fn same_end(a: &[u8], b: &[u8]) -> usize {
    let blocks = a.as_rchunks::<4096>().1.iter().rev().zip(b.as_rchunks().1.iter().rev());
    let same = blocks.take_while(|(a, b)| a == b).count() * 4096;
    let (a, b) = (&a[..a.len() - same], &b[..b.len() - same]);
    same + a.iter().rev().zip(b.iter().rev()).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// What the agent does with it.
    pub fn build(old: &[u8], parts: &str, mut new: &[u8]) -> Vec<u8> {
        let mut out = vec![];
        for part in parts.split(' ').filter(|p| !p.is_empty()) {
            if let Some(n) = part.strip_prefix('~') {
                let (now, rest) = new.split_at(n.parse().unwrap());
                out.extend_from_slice(now);
                new = rest;
            } else {
                let (at, len) = part.split_once('+').unwrap();
                let at: usize = at.parse().unwrap();
                out.extend_from_slice(&old[at..at + len.parse::<usize>().unwrap()]);
            }
        }
        assert!(new.is_empty());
        out
    }
    /// The bytes that are sent.
    fn sent(old: &str, new: &str) -> usize {
        let cut = cut(old.as_bytes(), new.as_bytes());
        assert_eq!(build(old.as_bytes(), &cut.parts, &cut.new), new.as_bytes(), "{}", cut.parts);
        assert!(cut.parts.split(' ').count() <= MAX_PARTS);
        cut.new.len()
    }
    fn talk(time: &str, messages: &[String]) -> String {
        let start = format!(r#"{{"model":"m","messages":[{{"role":"system","content":"Time: {time}\nYou are an agent."}}"#);
        start + &messages.concat() + r#"],"tools":[{"type":"function","function":{"name":"read_file"}}],"stream":true}"#
    }
    fn message(n: usize) -> String {
        let lines: String = (0..40)
            .map(|l| format!(r"line {l} of the file {n} with some text\n"))
            .collect();
        format!(r#",{{"role":"tool","content":"{lines}"}}"#)
    }
    #[test]
    fn only_the_new_message_is_sent() {
        let all: Vec<_> = (0..20).map(message).collect();
        let (old, new) = (talk("07:00", &all[..19]), talk("07:00", &all));
        assert!(new.len() > 30_000 && sent(&old, &new) <= all[19].len());
        assert_eq!(sent(&new, &new), 0);
        assert!(sent(&new, &old) < 10, "a jump back");
        assert_eq!(cut(new.as_bytes(), new.as_bytes()).parts, format!("0+{}", new.len()));
    }
    #[test]
    fn a_client_may_change_old_messages_at_the_same_time() {
        let mut all: Vec<_> = (0..20).map(message).collect();
        let old = talk("07:00:01", &all[..19]);
        all[3] = r#",{"role":"tool","content":"[old result cleared]"}"#.into();
        all[7] = all[7].replace("line 20", "line twenty");
        let sent = sent(&old, &talk("07:00:55", &all));
        assert!(sent < all[19].len() + 400, "{sent}");
    }
    #[test]
    fn anything_can_be_built_again() {
        let long = "x".repeat(10_000);
        for (old, new) in [
            ("", ""),
            ("", "all new"),
            ("all old", ""),
            ("aaaa", "aaaaaaaa"),
            ("aaaaaaaa", "aaaa"),
            ("abcabc", "abcXabc"),
            (&long, &long[1..]),
            ("äö", "äü"),
        ] {
            sent(old, new);
        }
        // Without a pattern, from a small generator, many times.
        let mut seed = 7u64;
        let mut next = |below: usize| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % below
        };
        for _ in 0..300 {
            let words = [
                "\"",
                r"\n",
                "{",
                "word ",
                "a longer text that is worth to be copied from the old body",
            ];
            let mut old: Vec<&str> = (0..next(400)).map(|_| words[next(5)]).collect();
            let before = old.concat();
            for _ in 0..next(9) {
                let at = next(old.len() + 1);
                match next(3) {
                    0 => old.insert(at, words[next(5)]),
                    1 => old.truncate(at.max(5)),
                    _ => old.rotate_left(at),
                }
            }
            sent(&before, &old.concat());
        }
    }
    #[test]
    fn a_picture_is_not_sent_twice() {
        let picture = "QUJD".repeat(500_000);
        let body = |words: &str| format!(r#"{{"messages":[{{"image":"{picture}"}},{{"content":"{words}"}}]}}"#);
        assert!(sent(&body("What is this?"), &body("What is this? And now?")) < 20);
        let two = format!(r#"{{"time":"07:01","messages":[{{"image":"{picture}"}},{{"content":"And now?"}}]}}"#);
        assert!(sent(&body("What is this?"), &two) < 100);
    }
}
