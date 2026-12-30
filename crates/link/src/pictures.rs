//! Pictures in the requests of the tools, before they leave this computer. If the model reads pictures, a large one is made smaller here: the engine
//! would do the same, but only after all of it has travelled. If the model reads only text, words take the place of the picture. The engine refuses
//! a whole request because of one picture, and the picture stays in the conversation of the tool, so every later request would fail too.
//!
//! Every other byte stays as it is, and the same picture always becomes the same bytes: otherwise the engine reads the whole conversation again.
use crate::image::sha256;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, Limits,
    codecs::{
        gif::GifDecoder,
        jpeg::{JpegDecoder, JpegEncoder},
        png::PngDecoder,
        webp::WebPDecoder,
    },
    imageops::FilterType,
};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    io::Cursor,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

/// The kinds of parts that are not text, as the tools for chats, responses and messages write them.
const KINDS: [&str; 9] = [
    "image_url",
    "input_image",
    "image",
    "input_audio",
    "audio_url",
    "input_video",
    "video_url",
    "input_file",
    "file",
];
const PICTURES: usize = 3;
const WORDS: &str = "[Something that is not text was here, for example a picture. This model reads only text and cannot open it. Say so if it matters.]";
/// Twice as many as the models look at (`pictures` in `catalog.json` of icepick): the engine makes the last step itself, from a sharp picture.
const PIXELS: u64 = 4096 * 32 * 32;
/// A smaller file is on its way before we have looked at it.
const LIGHT: usize = 200 << 10;
const QUALITY: u8 = 90;

#[derive(Deserialize)]
struct Request<'a> {
    #[serde(borrow)]
    messages: Option<&'a RawValue>,
    #[serde(borrow)]
    input: Option<&'a RawValue>,
}
/// A message, a part of it, or what a tool has answered.
#[derive(Deserialize)]
struct Item<'a> {
    #[serde(borrow, rename = "type")]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow)]
    content: Option<&'a RawValue>,
    #[serde(borrow)]
    output: Option<&'a RawValue>,
}
/// Something that is not text, where it stands in the request, and how a text is called there.
struct Found {
    place: Range<usize>,
    is_picture: bool,
    text: &'static str,
}

/// If there is anything in this request that is not text. Quick, and sometimes wrong: the words can stand in a text too.
pub fn may_be_in(body: &[u8]) -> bool {
    std::str::from_utf8(body).is_ok_and(|text| KINDS.iter().any(|kind| text.contains(&format!("\"{kind}\""))))
}
/// The request with words in their place. `None`: there is nothing to leave out, or it is not such a request, and the engine says what is wrong
/// with it.
pub fn left_out(body: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(body).ok()?;
    changed(text, |found, _| {
        Some(format!(r#"{{"type":"{}","text":"{WORDS}"}}"#, found.text))
    })
}
/// The request with smaller pictures. What the model cannot open at all, a sound for example, becomes words. `None`: nothing to do.
pub fn smaller(body: &[u8], made: &Made) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(body).ok()?;
    changed(text, |found, part| {
        if found.is_picture {
            return made.smaller(part);
        }
        Some(format!(r#"{{"type":"{}","text":"{WORDS}"}}"#, found.text))
    })
}
fn changed(text: &str, new: impl Fn(&Found, &str) -> Option<String>) -> Option<Vec<u8>> {
    let all: Request = serde_json::from_str(text).ok()?;
    let mut found = vec![];
    for (list, kind) in [(all.messages, "text"), (all.input, "input_text")] {
        find(list, kind, text, &mut found);
    }
    found.sort_by_key(|f| f.place.start);
    let (mut out, mut from) = (Vec::with_capacity(text.len()), 0);
    for f in &found {
        if let Some(new) = new(f, &text[f.place.clone()]) {
            out.extend_from_slice(&text.as_bytes()[from..f.place.start]);
            out.extend_from_slice(new.as_bytes());
            from = f.place.end;
        }
    }
    out.extend_from_slice(&text.as_bytes()[from..]);
    (from > 0).then_some(out)
}
fn find(list: Option<&RawValue>, text: &'static str, all: &str, found: &mut Vec<Found>) {
    let Some(items) = list.and_then(|list| serde_json::from_str::<Vec<&RawValue>>(list.get()).ok()) else {
        return;
    };
    for raw in items {
        let Ok(item) = serde_json::from_str::<Item>(raw.get()) else {
            continue;
        };
        let kind = item.kind.and_then(|kind| KINDS.iter().position(|k| *k == kind));
        if let Some(kind) = kind {
            // It is a piece of the same text.
            let start = raw.get().as_ptr() as usize - all.as_ptr() as usize;
            found.push(Found {
                place: start..start + raw.get().len(),
                is_picture: kind < PICTURES,
                text,
            });
        } else {
            find(item.content, text, all, found);
            find(item.output, text, all, found);
        }
    }
}

/// What large pictures have become. A tool sends all pictures of a conversation with every request.
#[derive(Default)]
pub struct Made(Mutex<Kept>);
#[derive(Default)]
struct Kept {
    /// By the checksum of the part. `None`: it stays as it is.
    all: HashMap<String, Option<Arc<str>>>,
    order: VecDeque<String>,
}
impl Made {
    const MOST: usize = 64;
    fn smaller(&self, part: &str) -> Option<String> {
        if part.len() < LIGHT {
            return None;
        }
        let hash = sha256(part.as_bytes());
        let kept = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = kept().all.get(&hash) {
            return known.as_deref().map(str::to_owned);
        }
        let new = shrink(part);
        let mut kept = kept();
        if kept.order.len() >= Self::MOST
            && let Some(oldest) = kept.order.pop_front()
        {
            kept.all.remove(&oldest);
        }
        if kept.all.insert(hash.clone(), new.as_deref().map(Into::into)).is_none() {
            kept.order.push_back(hash);
        }
        new
    }
}
/// `None`: it is not larger than the model sees it, or nobody here can open it. The engine then says what is wrong.
fn shrink(part: &str) -> Option<String> {
    // `data:image/png;base64,…`, in the text of the request. Other ways to send a picture stay as they are.
    let start = part.find("data:image/")?;
    let data = start + part[start..].find(";base64,")? + ";base64,".len();
    let end = data + part[data..].find('"')?;
    let file = BASE64.decode(&part[data..end]).ok()?;
    let (picture, w, h) = decode_if_large(&file)?;
    let pixels = u64::from(w) * u64::from(h);
    let part_of = (PIXELS as f64 / pixels as f64).sqrt();
    let side = |n: u32| ((f64::from(n) * part_of) as u32).max(1);
    let small = picture.resize_exact(side(w), side(h), FilterType::CatmullRom);
    let mut out = vec![];
    // A JPEG has no transparency: what was clear becomes white, as on a page.
    let encoder = JpegEncoder::new_with_quality(&mut out, QUALITY);
    on_white(small).write_with_encoder(encoder).ok()?;
    let new = format!(
        "{}data:image/jpeg;base64,{}{}",
        &part[..start],
        BASE64.encode(out),
        &part[end..]
    );
    (new.len() < part.len()).then_some(new)
}
/// Decodes only the four formats declared in `Cargo.toml`, so feature unification with GPUI does not link unused codecs (`exr`, `tiff`, …).
fn decode_if_large(file: &[u8]) -> Option<(DynamicImage, u32, u32)> {
    let format = image::guess_format(file).ok()?;
    let reader = Cursor::new(file);
    match format {
        ImageFormat::Png => decode_with(PngDecoder::with_limits(reader, Limits::default()).ok()?),
        ImageFormat::Jpeg => decode_with(JpegDecoder::new(reader).ok()?),
        ImageFormat::Gif => decode_with(GifDecoder::new(reader).ok()?),
        ImageFormat::WebP => decode_with(WebPDecoder::new(reader).ok()?),
        _ => None,
    }
}
fn decode_with(mut decoder: impl ImageDecoder) -> Option<(DynamicImage, u32, u32)> {
    let (w, h) = decoder.dimensions();
    if u64::from(w) * u64::from(h) <= PIXELS {
        return None;
    }
    // Enforce the same default memory limits as `ImageReader::decode`.
    let mut limits = Limits::default();
    limits.reserve(decoder.total_bytes()).ok()?;
    decoder.set_limits(limits).ok()?;
    let picture = DynamicImage::from_decoder(decoder).ok()?;
    Some((picture, w, h))
}
fn on_white(picture: DynamicImage) -> DynamicImage {
    if !picture.color().has_alpha() {
        return picture.into_rgb8().into();
    }
    let clear = picture.into_rgba8();
    let mix = |c: u8, a: u8| ((u16::from(c) * u16::from(a) + 255 * (255 - u16::from(a)) + 127) / 255) as u8;
    image::RgbImage::from_fn(clear.width(), clear.height(), |x, y| {
        let [r, g, b, a] = clear.get_pixel(x, y).0;
        image::Rgb([mix(r, a), mix(g, a), mix(b, a)])
    })
    .into()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn after(body: &str) -> Option<String> {
        left_out(body.as_bytes()).map(|new| String::from_utf8(new).unwrap())
    }
    fn words(kind: &str) -> String {
        format!(r#"{{"type":"{kind}","text":"{WORDS}"}}"#)
    }
    #[test]
    fn words_take_the_place_of_a_picture_and_nothing_else_changes() {
        // The order, the spaces and the letters of all others stay: otherwise the engine reads the whole conversation again.
        let body = |part: &str| {
            format!(
                r#"{{ "z":1, "messages": [ {{"role":"system","content":"é \u00e9 \"image_url\""}},
  {{"role":"user", "content":[{{"type":"text","text":"look"}}, {part} ,{{"text":"at it","type":"text"}}]}},
  {{"role":"tool","tool_call_id":"a","content":[{part}]}}, {{"role":"assistant","content":null}} ],"tools":[{{"b":1,"a":2.50}}] }}"#
            )
        };
        for picture in [
            r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}"#,
            r#"{ "image_url" : {"url":"https://example.com/a.png"}, "type" : "image_url" }"#,
            r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBO"}}"#,
            r#"{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}"#,
        ] {
            assert_eq!(after(&body(picture)).unwrap(), body(&words("text")));
        }
    }
    #[test]
    fn also_in_the_answers_of_tools_and_in_the_other_forms_of_requests() {
        let messages = |part: &str| {
            format!(
                r#"{{"messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t","content":[{part}]}}]}}]}}"#
            )
        };
        let image = r#"{"type":"image","source":{"type":"base64","data":"iVBO"}}"#;
        assert_eq!(after(&messages(image)).unwrap(), messages(&words("text")));
        let responses = |part: &str| {
            format!(
                r#"{{"input":[{{"role":"user","content":[{part}]}},{{"type":"function_call_output","call_id":"c","output":[{part}]}}]}}"#
            )
        };
        let image = r#"{"type":"input_image","image_url":"data:image/png;base64,iVBO"}"#;
        assert_eq!(after(&responses(image)).unwrap(), responses(&words("input_text")));
    }
    #[test]
    fn what_is_not_a_picture_passes_as_it_is() {
        for body in [
            "",
            "not json \"image_url\"",
            r#"{"messages":[{"role":"user","content":"what is an \"image_url\" in \"messages\"?"}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"\"image\""}]}],"image":1}"#,
            // A tool with a parameter of this name.
            r#"{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"parameters":{"file":{"type":"file"}}}}]}"#,
            r#"{"input":"text about \"file\"","messages":7}"#,
            r#"{"prompt":"\"image\""}"#,
        ] {
            assert_eq!(after(body), None, "{body}");
        }
    }
    fn png(picture: DynamicImage) -> String {
        let mut file = Cursor::new(vec![]);
        picture.write_to(&mut file, image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", BASE64.encode(file.into_inner()))
    }
    /// Something that does not get small as a file.
    fn noise(w: u32, h: u32) -> DynamicImage {
        let dot = |x: u32, y: u32| {
            (x.wrapping_mul(7919) ^ y.wrapping_mul(104_729))
                .wrapping_mul(2_654_435_761)
                .to_le_bytes()
        };
        image::RgbaImage::from_fn(w, h, |x, y| {
            let [_, r, g, b] = dot(x, y);
            image::Rgba([r, g, b, 255])
        })
        .into()
    }
    fn request(url: &str) -> String {
        format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"a"}},{{"image_url":{{"url":"{url}","detail":"high"}},"type":"image_url"}}]}}],"x":1}}"#
        )
    }
    fn opened(body: &str) -> DynamicImage {
        let data = body.split(";base64,").nth(1).unwrap().split('"').next().unwrap();
        image::load_from_memory(&BASE64.decode(data).unwrap()).unwrap()
    }
    #[test]
    fn a_large_picture_gets_smaller_and_always_the_same() {
        let made = Made::default();
        let body = request(&png(noise(3000, 2000)));
        let small = String::from_utf8(smaller(body.as_bytes(), &made).unwrap()).unwrap();
        let picture = opened(&small);
        let (w, h) = (picture.width(), picture.height());
        let pixels = u64::from(w) * u64::from(h);
        assert!(pixels <= PIXELS && pixels > PIXELS * 99 / 100, "{w} x {h}");
        assert!((f64::from(w) / f64::from(h) - 1.5).abs() < 0.01, "the same shape");
        assert!(small.starts_with(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"image_url":{"url":"data:image/jpeg;base64,"#
        ));
        assert!(small.ends_with(r#"","detail":"high"},"type":"image_url"}]}],"x":1}"#));
        // Also without the memory of the first time.
        for made in [made, Made::default()] {
            assert_eq!(smaller(body.as_bytes(), &made).unwrap(), small.as_bytes());
        }
    }
    #[test]
    fn what_is_small_or_strange_stays_as_it_is() {
        let made = Made::default();
        let junk = "iVBO".repeat(LIGHT / 3);
        for url in [
            png(noise(600, 500)),
            png(DynamicImage::new_rgb8(3000, 2000)),
            format!("data:image/png;base64,{junk}"),
            format!("data:image/png;base64,{junk}!"),
            format!("https://example.com/{junk}.png"),
        ] {
            assert_eq!(smaller(request(&url).as_bytes(), &made), None, "{}", &url[..40]);
        }
        // The model sees pictures, but it hears nothing.
        let sound = r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA"}}]}]}"#;
        assert!(
            String::from_utf8(smaller(sound.as_bytes(), &made).unwrap())
                .unwrap()
                .contains(WORDS)
        );
    }
    #[test]
    fn what_was_clear_becomes_white() {
        let clear = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 0, 0, 0]));
        assert_eq!(on_white(clear.into()).into_rgb8().get_pixel(0, 0).0, [255; 3]);
        let half = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 0, 0, 128]));
        assert_eq!(on_white(half.into()).into_rgb8().get_pixel(1, 1).0, [127; 3]);
    }
    #[test]
    fn only_so_many_are_kept() {
        let made = Made::default();
        for n in 0..Made::MOST + 5 {
            made.smaller(&format!("{n}{}", "x".repeat(LIGHT)));
        }
        let kept = made.0.lock().unwrap();
        assert_eq!((kept.all.len(), kept.order.len()), (Made::MOST, Made::MOST));
    }
}
