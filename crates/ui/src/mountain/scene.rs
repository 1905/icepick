//! The mountain without any drawing: its shape, its light, and how the light changes with time.
//! The numbers are the ones of the design. `tests/data` has what the design itself drew.
use std::f64::consts::PI;
use std::sync::LazyLock;

/// Red, green, blue from 0 to 255, not rounded while it changes.
pub type Color = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mood {
    /// Nothing costs money.
    Dark,
    /// Violet: starting or stopping.
    Dawn,
    /// On.
    Ice,
    /// It stops soon.
    Amber,
    /// Failed, and still rented.
    Red,
}
/// Which facets have light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lit {
    Nothing,
    All,
    Summit,
    /// Every second one: nobody knows if the GPU is still on.
    Half,
}
/// What the mountain shows. Time is not a part of it: [`Scene::step`] gets it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub mood: Mood,
    pub lit: Lit,
    /// How high the violet light stands: 0 is the foot, 1 the summit.
    pub level: f32,
    /// The violet light sinks to `level`, instead of climbing to it.
    pub falling: bool,
    /// A light sweeps over the dark mountain.
    pub search: bool,
    /// The strength of the beam from the sky.
    pub beam: f32,
    /// A glint runs over the ice: the model writes.
    pub glint: bool,
    /// In between two states. Without it the light goes to its place and stays there.
    pub moving: bool,
}
impl Look {
    pub const DARK: Look = Look {
        mood: Mood::Dark,
        lit: Lit::Nothing,
        level: 1.0,
        falling: false,
        search: false,
        beam: 0.0,
        glint: false,
        moving: false,
    };
    /// Looking for a GPU that an earlier session left on.
    pub const SEARCH: Look = Look {
        search: true,
        moving: true,
        ..Look::DARK
    };
    /// A start: `progress` from 0 to 1. `moving` is false when the GPU does not answer.
    pub fn climb(progress: f32, moving: bool) -> Look {
        Look {
            mood: Mood::Dawn,
            lit: Lit::All,
            level: progress * 1.04,
            moving,
            ..Look::DARK
        }
    }
    /// A stop. Half of the light stays until the provider confirms.
    pub const DRAIN: Look = Look {
        mood: Mood::Dawn,
        lit: Lit::All,
        level: 0.47,
        falling: true,
        moving: true,
        ..Look::DARK
    };
    pub fn on(writing: bool) -> Look {
        Look {
            mood: Mood::Ice,
            lit: Lit::All,
            beam: if writing { 1.0 } else { 0.42 },
            glint: writing,
            ..Look::DARK
        }
    }
    pub const SOON: Look = Look {
        mood: Mood::Amber,
        lit: Lit::Summit,
        ..Look::DARK
    };
    /// `sure`: we know that it is still rented.
    pub fn failed(sure: bool) -> Look {
        Look {
            mood: Mood::Red,
            lit: if sure { Lit::All } else { Lit::Half },
            ..Look::DARK
        }
    }
    fn stage(&self) -> Stage {
        match self.mood {
            Mood::Dark if self.search => Stage::Search,
            Mood::Dark => Stage::Rest,
            Mood::Dawn if self.falling => Stage::Drain,
            Mood::Dawn => Stage::Climb,
            Mood::Ice | Mood::Amber => Stage::On,
            Mood::Red => Stage::Failed,
        }
    }
}
/// A change from one to the other starts a new movement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Rest,
    Search,
    Climb,
    Drain,
    On,
    Failed,
}

struct Palette {
    /// From shade to light, for the side of the sun.
    near: &'static [u32],
    /// For the side away from the sun.
    far: &'static [u32],
    /// From top to bottom.
    sky: [u32; 3],
}
const DARK: Palette = Palette {
    near: &[0x050a16, 0x0a1425, 0x122036, 0x1d2f4b, 0x2f4668],
    far: &[0x050a16, 0x0a1425, 0x122036, 0x1d2f4b, 0x2f4668],
    sky: [0x050914, 0x070d1c, 0x0b1529],
};
const DAWN: Palette = Palette {
    near: &[0x0c0a2c, 0x28206e, 0x5038b0, 0x8263ea, 0xb6a0ff, 0xf0eaff],
    far: &[0x080722, 0x191344, 0x33247a, 0x5a41b4, 0x8d74e6],
    sky: [0x07081c, 0x120f36, 0x2a1f63],
};
const ICE: Palette = Palette {
    near: &[0x061236, 0x0f3380, 0x1f63cf, 0x37a7f3, 0x86faff, 0xf4fdff],
    far: &[0x070a26, 0x1a1757, 0x3b2b96, 0x6a50d0, 0xa98cff],
    sky: [0x080a22, 0x171a52, 0x3d3aa0],
};
const AMBER: Palette = Palette {
    near: &[0x1b0f1c, 0x5a2a2c, 0xa8552c, 0xf0962f, 0xffc66b, 0xfff1cf],
    far: &[0x120a1c, 0x35193a, 0x6d3340, 0xa9553f, 0xe08a4c],
    sky: [0x0a0a1c, 0x1f1532, 0x54293c],
};
const RED: Palette = Palette {
    near: &[0x16060f, 0x470f27, 0x8c1d3e, 0xd83c5c, 0xff7f92, 0xffd9dd],
    far: &[0x10050d, 0x2c0a1c, 0x5a1430, 0x92274a, 0xc94a66],
    sky: [0x0a0610, 0x1e0a18, 0x431327],
};
impl Mood {
    const fn palette(self) -> &'static Palette {
        match self {
            Mood::Dark => &DARK,
            Mood::Dawn => &DAWN,
            Mood::Ice => &ICE,
            Mood::Amber => &AMBER,
            Mood::Red => &RED,
        }
    }
}
impl Palette {
    fn shade(&self, facet: &Facet, light: f64) -> Color {
        let ramp = if facet.far { self.far } else { self.near };
        let x = light.clamp(0.0, 0.9999) * (ramp.len() - 1) as f64;
        let i = x as usize;
        mix(color(ramp[i]), color(ramp[i + 1]), x.fract())
    }
}
fn color(hex: u32) -> Color {
    let [_, r, g, b] = hex.to_be_bytes();
    [r, g, b].map(f64::from)
}
fn mix(a: Color, b: Color, k: f64) -> Color {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k)
}
/// 1 at `center`, almost 0 beyond twice the `width`.
fn near(x: f64, center: f64, width: f64) -> f64 {
    (-((x - center) / width).powi(2)).exp()
}

/// One flat triangle. The whole picture is 1 wide and 1 high.
#[derive(Clone, Debug)]
pub struct Facet {
    pub corners: [[f64; 2]; 3],
    /// The middle.
    x: f64,
    y: f64,
    /// 0 at the foot, 1 at the summit.
    height: f64,
    /// How much sun it gets.
    sun: f64,
    far: bool,
    random: f64,
}

/// The same numbers in the same order at every start, as in the design.
struct Dice(u64);
impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self.0 * 16_807 % 2_147_483_647;
        self.0 as f64 / 2_147_483_647.0
    }
}

pub static FACETS: LazyLock<Vec<Facet>> = LazyLock::new(facets);
type Corner = [f64; 3];

fn facets() -> Vec<Facet> {
    let mut dice = Dice(7);
    let grid = grid(&mut dice);
    let mut out = Vec::with_capacity(2 * ROWS * COLUMNS);
    for k in 0..ROWS {
        for j in 0..COLUMNS {
            let (a, b, c, d) = (grid[k][j], grid[k][j + 1], grid[k + 1][j], grid[k + 1][j + 1]);
            let pair = if (j + k) % 2 == 1 {
                [[a, b, c], [b, d, c]]
            } else {
                [[a, b, d], [a, d, c]]
            };
            out.extend(pair.map(|corners| facet(corners, &mut dice)));
        }
    }
    out
}
const ROWS: usize = 8;
const COLUMNS: usize = 9;
/// The two edges of the mountain, from the summit down.
const LEFT: [[f64; 2]; ROWS + 1] = [
    [0.62, 0.17],
    [0.555, 0.27],
    [0.49, 0.345],
    [0.425, 0.385],
    [0.35, 0.50],
    [0.23, 0.60],
    [0.10, 0.665],
    [-0.12, 0.76],
    [-0.3, 0.95],
];
const RIGHT: [[f64; 2]; ROWS + 1] = [
    [0.62, 0.17],
    [0.655, 0.28],
    [0.705, 0.385],
    [0.735, 0.49],
    [0.80, 0.56],
    [0.86, 0.67],
    [0.95, 0.73],
    [1.08, 0.80],
    [1.25, 0.95],
];
/// Few edges at the summit, more towards the foot.
const EDGES: [usize; ROWS + 1] = [1, 3, 4, 6, 7, 9, 9, 9, 9];

fn grid(dice: &mut Dice) -> Vec<Vec<Corner>> {
    let row = |k: usize| {
        let n = EDGES[k];
        let corners: Vec<Corner> = (0..=n).map(|j| corner(k, j, n, dice)).collect();
        // Every row gets the same number of corners. Some of them are the same point, and their facets are flat.
        (0..=COLUMNS)
            .map(|j| corners[(j as f64 / COLUMNS as f64 * n as f64).round() as usize])
            .collect()
    };
    (0..=ROWS).map(row).collect()
}
fn corner(k: usize, j: usize, n: usize, dice: &mut Dice) -> Corner {
    if k == 0 {
        return [LEFT[0][0], LEFT[0][1], 0.0];
    }
    let (depth, along, rim) = (k as f64, j as f64 / n as f64, j == 0 || j == n);
    let mut shake = |much: f64| (dice.roll() - 0.5) * much;
    let u = if rim {
        along
    } else {
        along + if k % 2 == 1 { 0.03 } else { -0.03 } + shake(0.09)
    };
    let bow = (PI * u).sin();
    let between = |axis: usize| LEFT[k][axis] * (1.0 - u) + RIGHT[k][axis] * u;
    let y = between(1) + bow * 0.022 * depth + if rim { 0.0 } else { shake(0.045) };
    let fold = if j % 2 == 1 { 0.05 } else { -0.03 };
    let z = fold * (depth / 2.0).min(1.0) + shake(0.05) + bow * 0.14 * depth / ROWS as f64;
    [between(0), y, z]
}
fn facet(corners: [Corner; 3], dice: &mut Dice) -> Facet {
    const SUN: Corner = [-0.62, -0.5, 0.6];
    let [a, b, c] = corners;
    let (p, q): (Corner, Corner) = (std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]));
    let mut normal = [
        p[1] * q[2] - p[2] * q[1],
        p[2] * q[0] - p[0] * q[2],
        p[0] * q[1] - p[1] * q[0],
    ];
    if normal[2] < 0.0 {
        normal = normal.map(|v| -v);
    }
    let length = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
    let facing: f64 = normal.iter().zip(SUN).map(|(n, s)| n * s).sum();
    let facing = if length > 0.0 { facing / length } else { 0.0 };
    let (x, y) = ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0);
    Facet {
        corners: corners.map(|[x, y, _]| [x, y]),
        x,
        y,
        height: ((0.95 - y) / 0.74).clamp(0.0, 1.0),
        sun: (facing * 0.78 + 0.10 - (y - 0.2) * 0.16).clamp(0.03, 1.0),
        far: normal[0] > 0.12,
        random: dice.roll(),
    }
}
/// Place and size of each star.
pub static STARS: LazyLock<Vec<[f64; 3]>> = LazyLock::new(|| {
    let mut dice = Dice(11);
    (0..26)
        .map(|_| [dice.roll(), dice.roll() * 0.52, 0.4 + dice.roll() * 0.8])
        .collect()
});

/// The light at one moment.
pub struct Scene {
    look: Look,
    /// The stage before this one, and when it ended. All times are milliseconds.
    came: Stage,
    since: f64,
    /// The time of the last step. `None`: nothing was drawn yet.
    at: Option<f64>,
    pub facets: Vec<Color>,
    pub sky: [Color; 3],
    /// The strength of the two lights from the sky.
    pub beam: f64,
    pub search: f64,
    /// Where the search light stands, from left to right.
    pub spot: f64,
    level: f64,
}
impl Scene {
    pub fn new(look: Look) -> Self {
        Self {
            look,
            came: look.stage(),
            since: f64::MIN,
            at: None,
            facets: vec![[0.0; 3]; FACETS.len()],
            sky: [[0.0; 3]; 3],
            beam: 0.0,
            search: 0.0,
            spot: 0.62,
            level: 0.0,
        }
    }
    pub fn look(&self) -> Look {
        self.look
    }
    pub fn set(&mut self, look: Look, now: f64) {
        if look.stage() != self.look.stage() {
            (self.came, self.since) = (self.look.stage(), now);
        }
        self.look = look;
    }
    /// The next frame. `still`: no movement, everything is where it ends. Returns if another frame is needed.
    pub fn step(&mut self, now: f64, still: bool) -> bool {
        let look = self.look;
        let step = Step {
            look,
            stage: look.stage(),
            now,
            age: now - self.since,
            passed: self.at.map_or(0.0, |at| (now - at).min(100.0)),
            jump: self.at.is_none() || still,
            alive: !still,
            flash: !still && look.stage() == Stage::On && self.came == Stage::Climb && now - self.since < 1700.0,
        };
        self.at = Some(now);
        let mut more = step.running() || step.glint() || step.flash;

        let level = step.level();
        self.level += (level - self.level) * step.share(if look.falling { 120.0 } else { 450.0 });
        self.spot = if step.alive {
            0.6 + 0.36 * (now * 0.00135).sin()
        } else {
            0.62
        };
        let sky = look.mood.palette().sky.map(color);
        for (shown, to) in self.sky.iter_mut().zip(sky) {
            more |= step.approach(shown, to, 420.0);
        }
        let (beam, search) = (f64::from(look.beam), f64::from(u8::from(look.search)));
        self.beam += (beam - self.beam) * step.share(if step.flash { 500.0 } else { 260.0 });
        self.search += (search - self.search) * step.share(260.0);
        more |= (self.beam - beam).abs() > 0.01 || (self.search - search).abs() > 0.01;

        for (shown, facet) in self.facets.iter_mut().zip(FACETS.iter()) {
            let (to, wait, slowness) = step.light(facet, self.level, self.spot);
            if step.jump || step.age >= wait {
                more |= step.approach(shown, to, slowness);
            } else {
                more = true;
            }
        }
        more
    }
}

/// Everything that is the same for all facets of one frame.
struct Step {
    look: Look,
    stage: Stage,
    now: f64,
    /// Since the stage began.
    age: f64,
    /// Since the last frame.
    passed: f64,
    /// Go to the end at once.
    jump: bool,
    alive: bool,
    /// Just now ready: a bright front turns violet into ice.
    flash: bool,
}
impl Step {
    fn running(&self) -> bool {
        self.alive && self.look.moving
    }
    fn glint(&self) -> bool {
        self.alive && self.look.glint
    }
    /// How much of the way to its goal a value goes in this frame. A larger `slowness` in milliseconds takes longer.
    fn share(&self, slowness: f64) -> f64 {
        if self.jump {
            1.0
        } else {
            1.0 - (-self.passed / slowness).exp()
        }
    }
    /// Returns if it is still on its way.
    fn approach(&self, shown: &mut Color, to: Color, slowness: f64) -> bool {
        let next = mix(*shown, to, self.share(slowness));
        let far = next.iter().zip(to).map(|(a, b)| (a - b).abs()).sum::<f64>() > 1.5;
        *shown = if far { next } else { to };
        far
    }
    fn level(&self) -> f64 {
        let level = f64::from(self.look.level);
        match self.stage {
            Stage::Climb => level,
            Stage::Drain if self.alive => level + 0.6 * (-self.age / 1500.0).exp(),
            Stage::Drain => level + 0.15,
            _ => 1.1,
        }
    }
    /// The color that a facet goes to, how long it waits before that, and how slowly it goes.
    fn light(&self, f: &Facet, level: f64, spot: f64) -> (Color, f64, f64) {
        let dark = DARK.shade(f, f.sun * 0.92);
        if self.look.search {
            let glow = near(f.x, spot + (f.y - 0.5) * 0.1, 0.15) * 0.9;
            let to = mix(dark, DAWN.shade(f, f.sun + 0.08), glow);
            return (to, 0.0, if self.alive { 80.0 } else { 170.0 });
        }
        match self.stage {
            Stage::Climb => (self.climbing(f, level, dark), 0.0, if self.running() { 75.0 } else { 170.0 }),
            Stage::Drain => {
                let slowness = if self.running() { 75.0 } else { 170.0 };
                (self.draining(f, level, dark), (1.0 - f.height) * 500.0, slowness)
            }
            _ => self.resting(f, dark),
        }
    }
    /// Waves of light run up to the edge, and the edge itself flickers.
    fn climbing(&self, f: &Facet, level: f64, dark: Color) -> Color {
        let wave = (self.now * 0.00058).fract() * (level + 0.2);
        self.violet(f, level, dark, wave, 1.0, 0.17)
    }
    /// Waves of light run down from the edge.
    fn draining(&self, f: &Facet, level: f64, dark: Color) -> Color {
        let wave = level * (1.05 - (self.now * 0.0005).fract() * 1.15);
        self.violet(f, level, dark, wave, 0.95, 0.10)
    }
    fn violet(&self, f: &Facet, level: f64, dark: Color, wave: f64, strength: f64, edge: f64) -> Color {
        let (over, run) = (f.height - level, f64::from(u8::from(self.running())));
        if over <= 0.0 {
            return DAWN.shade(f, f.sun * strength + run * 0.30 * near(f.height, wave, 0.075));
        }
        let flicker = 0.42 + 0.4 * (self.now * 0.007 + f.random * 6.3).sin();
        mix(dark, DAWN.shade(f, f.sun), run * (1.0 - over / edge).max(0.0) * flicker)
    }
    /// The final states. The light changes facet by facet, up when it goes on, down when it goes off.
    fn resting(&self, f: &Facet, dark: Color) -> (Color, f64, f64) {
        let lit = match self.look.lit {
            Lit::Nothing => false,
            Lit::All => true,
            Lit::Summit => f.height > 0.50,
            Lit::Half => f.random > 0.5,
        };
        let glint = 0.22 * (f.x * 4.2 - f.y * 3.0 - self.now * 0.0016).sin().max(0.0).powi(8);
        let light = if self.glint() { f.sun + glint } else { f.sun };
        let to = if lit { self.look.mood.palette().shade(f, light) } else { dark };
        if self.flash {
            let front = self.age / 1150.0 * 1.35 - 0.12;
            let to = if f.height > front { DAWN.shade(f, f.sun + 0.05) } else { to };
            return (mix(to, [255.0; 3], near(f.height, front, 0.085) * 0.9), 0.0, 45.0);
        }
        let wait = if self.stage == Stage::On { f.height } else { 1.0 - f.height } * 650.0;
        (to, wait, if self.glint() { 110.0 } else { 170.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(c: &Color) -> String {
        c.iter().map(|v| format!("{:02x}", (v + 0.5).floor() as u8)).collect()
    }
    /// One line of the design: name, time, "another frame follows", beam, search light, sky, facets.
    struct Line {
        name: &'static str,
        at: f64,
        more: bool,
        beam: f64,
        search: f64,
        sky: Vec<&'static str>,
        facets: &'static str,
    }
    fn design() -> Vec<Line> {
        let line = |l: &'static str| {
            let w: Vec<&str> = l.split(' ').collect();
            let number = |i: usize| w[i].parse().unwrap();
            Line {
                name: w[0],
                at: number(1),
                more: w[2] == "1",
                beam: number(4),
                search: number(5),
                sky: w[6..9].to_vec(),
                facets: w[9],
            }
        };
        include_str!("../../tests/data/mountain-colors.txt")
            .lines()
            .map(line)
            .collect()
    }
    /// Channels differ by one at most, because the design rounds in another place.
    fn same(name: &str, ours: &str, theirs: &str) {
        assert_eq!(ours.len(), theirs.len(), "{name}");
        let channel = |s: &str, i: usize| i32::from_str_radix(&s[i..i + 2], 16).unwrap();
        for i in (0..ours.len()).step_by(2) {
            let (a, b) = (channel(ours, i), channel(theirs, i));
            assert!((a - b).abs() <= 1, "{name}, facet {}: {a:02x} instead of {b:02x}", i / 6);
        }
    }
    fn compare(scene: &Scene, more: bool, line: &Line) {
        let name = format!("{} at {}", line.name, line.at);
        assert_eq!(more, line.more, "{name}");
        assert!(
            (scene.beam - line.beam).abs() < 1e-4 && (scene.search - line.search).abs() < 1e-4,
            "{name}"
        );
        same(&name, &scene.sky.iter().map(hex).collect::<String>(), &line.sky.concat());
        same(&name, &scene.facets.iter().map(hex).collect::<String>(), line.facets);
    }

    #[test]
    fn the_shape_is_the_one_of_the_design() {
        let design: Vec<Vec<f64>> = include_str!("../../tests/data/mountain-facets.txt")
            .lines()
            .map(|l| l.split(' ').map(|n| n.parse().unwrap()).collect())
            .collect();
        assert_eq!((FACETS.len(), design.len(), STARS.len()), (144, 144, 26));
        for (i, (f, d)) in FACETS.iter().zip(&design).enumerate() {
            let ours = [
                f.corners.as_flattened(),
                &[f.height, f.sun, f64::from(u8::from(f.far)), f.random],
            ]
            .concat();
            assert!(
                ours.iter().zip(d).all(|(a, b)| (a - b).abs() < 2e-6),
                "facet {i}: {ours:?} instead of {d:?}"
            );
        }
    }
    #[test]
    fn each_final_state_has_the_colors_of_the_design() {
        let looks = [
            ("still-dark", Look::DARK),
            ("still-search", Look::SEARCH),
            ("still-climb-30", Look::climb(0.3, true)),
            ("still-climb-80", Look::climb(0.8, true)),
            ("still-on", Look::on(true)),
            ("still-quiet", Look::on(false)),
            ("still-soon", Look::SOON),
            ("still-drain", Look::DRAIN),
            ("still-red", Look::failed(true)),
            ("still-half", Look::failed(false)),
        ];
        let design = design();
        for (name, look) in looks {
            let line = design.iter().find(|l| l.name == name).unwrap();
            let mut scene = Scene::new(look);
            let more = scene.step(line.at, true);
            compare(&scene, more, line);
        }
    }
    /// The same session, frame by frame, as `tests/data/mountain.js` played it with the code of the design.
    #[test]
    fn a_whole_session_moves_like_the_design() {
        let mut frames = design().into_iter().filter(|l| l.name == "session").peekable();
        let (mut scene, mut now) = (Scene::new(Look::DARK), 1000.0);
        scene.step(now, false);
        let search_for_gpu = Look {
            lit: Lit::Nothing,
            search: true,
            ..Look::climb(0.0, true)
        };
        let session = [
            (1500, Look::SEARCH),
            (1500, Look::DARK),
            (1200, search_for_gpu),
            (2000, Look::climb(0.5, true)),
            (600, Look::on(false)),
            (2600, Look::on(false)),
            (1500, Look::on(true)),
            (700, Look::DRAIN),
            (3000, Look::DRAIN),
            (400, Look::DARK),
            (3000, Look::DARK),
        ];
        for (ms, look) in session {
            let mut more = false;
            for _ in 0..(f64::from(ms) / 33.0).round() as u32 {
                now += 33.0;
                scene.set(look, now);
                more = scene.step(now, false);
            }
            compare(&scene, more, &frames.next().unwrap());
        }
        assert!(frames.next().is_none());
    }
    #[test]
    fn a_final_state_comes_to_rest() {
        for look in [
            Look::DARK,
            Look::on(false),
            Look::SOON,
            Look::failed(false),
            Look::climb(0.6, false),
        ] {
            let mut scene = Scene::new(Look::on(true));
            scene.step(0.0, false);
            scene.set(look, 33.0);
            let frames = (1..300).take_while(|i| scene.step(33.0 * f64::from(*i), false)).count();
            assert!((1..200).contains(&frames), "{look:?}: {frames} frames");
        }
    }
    #[test]
    fn without_movement_one_frame_is_enough() {
        for look in [Look::SEARCH, Look::climb(0.4, true), Look::DRAIN, Look::on(true), Look::DARK] {
            let mut scene = Scene::new(Look::DARK);
            scene.step(0.0, true);
            scene.set(look, 33.0);
            assert!(!scene.step(33.0, true), "{look:?}");
        }
    }
}
