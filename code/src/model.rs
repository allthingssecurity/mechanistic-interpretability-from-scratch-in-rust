//! The language model: read its numbers from the file, and run it on some tokens.
use crate::sums::{Half, Table, add_some, even_out, pairs, shares, through};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// How many layers the model has.
pub const LAYERS: usize = 28;
/// How many tokens it can choose from.
pub const VOCABULARY: usize = 151_936;
/// How many numbers it keeps for each token.
pub const WIDTH: usize = 1024;
/// How many heads look around in each layer.
pub const HEADS: usize = 16;
/// How many numbers each head works with.
pub const HEAD: usize = 128;

/// How many neurons the block of each layer has.
pub const NEURONS: usize = 3072;

/// Where in the model are we? The number is the layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    /// The lists as they come out of the table of words.
    Start,
    /// How much each head looks at each token: for every token, 16 rows of shares.
    Attention(usize),
    /// What each head brings along: for every token, 16 times 128 numbers.
    Heads(usize),
    /// What the 16 heads add to the lists.
    Fetched(usize),
    /// The answers of the 3,072 neurons in the block, for every token.
    Neurons(usize),
    /// What the block adds to the lists.
    WorkedOut(usize),
    /// The lists at the end of the layer.
    After(usize),
}

/// A function that is called at every place.
pub type Look<'a> = &'a mut dyn FnMut(Place, &mut [f32]);

struct Layer {
    before_heads: Vec<f32>,
    query: Table,
    key: Table,
    value: Table,
    query_size: Vec<f32>,
    key_size: Vec<f32>,
    join: Table,
    before_block: Vec<f32>,
    gate: Table,
    up: Table,
    down: Table,
}

pub struct Model {
    /// One row of numbers for each token.
    words: Table,
    layers: Vec<Layer>,
    at_the_end: Vec<f32>,
}

impl Model {
    pub fn read(path: &str) -> Result<Model, String> {
        let mut file = ModelFile::open(path)?;
        let mut layers = vec![];
        for l in 0..LAYERS {
            let mut table =
                |name: &str| file.table(&format!("model.layers.{l}.{name}.weight"));
            layers.push(Layer {
                before_heads: table("input_layernorm")?.widened(),
                query: table("self_attn.q_proj")?,
                key: table("self_attn.k_proj")?,
                value: table("self_attn.v_proj")?,
                query_size: table("self_attn.q_norm")?.widened(),
                key_size: table("self_attn.k_norm")?.widened(),
                join: table("self_attn.o_proj")?,
                before_block: table("post_attention_layernorm")?.widened(),
                gate: table("mlp.gate_proj")?,
                up: table("mlp.up_proj")?,
                down: table("mlp.down_proj")?,
            });
        }
        let words = file.table("model.embed_tokens.weight")?;
        Ok(Model { words, layers, at_the_end: file.table("model.norm.weight")?.widened() })
    }

    /// Run the model. The answer is one score for every token that could come next.
    pub fn run(&self, tokens: &[u32]) -> Vec<f32> {
        self.run_with(tokens, &mut |_, _| {})
    }

    /// The same, but stop at every place on the way. `look` may read the numbers there,
    /// and it may change them.
    pub fn run_with(&self, tokens: &[u32], look: Look) -> Vec<f32> {
        let lists = self.lists(tokens, LAYERS, look);
        self.scores(&lists[lists.len() - WIDTH..])
    }

    /// The lists of all tokens after the first `layers` layers.
    pub fn lists(&self, tokens: &[u32], layers: usize, look: Look) -> Vec<f32> {
        let row = |&t: &u32| self.words.row(t as usize).iter().map(|&n| f32::from(n));
        let mut lists: Vec<f32> = tokens.iter().flat_map(row).collect();
        look(Place::Start, &mut lists);
        for (l, layer) in self.layers[..layers].iter().enumerate() {
            let mut fetched = layer.look_around(&lists, l, look);
            look(Place::Fetched(l), &mut fetched);
            add_some(&mut lists, 1.0, &fetched);
            let mut worked_out = layer.work_alone(&lists, l, look);
            look(Place::WorkedOut(l), &mut worked_out);
            add_some(&mut lists, 1.0, &worked_out);
            look(Place::After(l), &mut lists);
        }
        lists
    }

    /// What one head adds to a list: its numbers go through the table `join`, without the others.
    pub fn brings(&self, (layer, head): (usize, usize), numbers: &[f32]) -> Vec<f32> {
        let mut all = vec![0.0; HEADS * HEAD];
        all[head * HEAD..][..HEAD].copy_from_slice(numbers);
        through(&self.layers[layer].join, &all)
    }

    /// How far does this part of the last list push one token ahead of another?
    /// The part is evened out by the size of the whole list, as the model does it.
    pub fn push(&self, part: &[f32], end: &[f32], one: u32, other: u32) -> f32 {
        let size = (pairs(end, end) / WIDTH as f32 + 1e-6).sqrt();
        let rows = self.words.row(one as usize).iter().zip(self.words.row(other as usize));
        let sums = rows.zip(part.iter().zip(&self.at_the_end));
        sums.map(|((a, b), (v, w))| (f32::from(*a) - f32::from(*b)) * v * w / size).sum()
    }

    /// Hand over the seven large tables of every layer, one after the other.
    pub fn tables(&mut self, change: &mut dyn FnMut(&mut Table)) {
        for l in &mut self.layers {
            for table in [
                &mut l.query,
                &mut l.key,
                &mut l.value,
                &mut l.join,
                &mut l.gate,
                &mut l.up,
                &mut l.down,
            ] {
                change(table);
            }
        }
    }

    /// Compare lists with the row of every token: one score for each token.
    pub fn scores(&self, lists: &[f32]) -> Vec<f32> {
        through(&self.words, &even_out_all(lists, &self.at_the_end))
    }
}

impl Layer {
    /// The first half of a layer: 16 heads fetch something from the tokens so far.
    fn look_around(&self, lists: &[f32], layer: usize, look: Look) -> Vec<f32> {
        let lists = even_out_all(lists, &self.before_heads);
        let tokens = lists.len() / WIDTH;
        let ready = |table: &Table, size: &[f32]| {
            let mut all = even_out_all(&through(table, &lists), size);
            let per_token = table.rows / HEAD;
            for (i, part) in all.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                turn(part, i / per_token);
            }
            all
        };
        let query = ready(&self.query, &self.query_size);
        let key = ready(&self.key, &self.key_size);
        let value = through(&self.value, &lists);
        // Two heads share their keys and values.
        let place = |token: usize, head: usize| (token * HEADS / 2 + head / 2) * HEAD;

        // How well does each query fit each key? A token looks at itself and at those before it.
        let mut attention = vec![0.0; tokens * HEADS * tokens];
        for (i, row) in attention.chunks_exact_mut(tokens).enumerate() {
            let (token, head) = (i / HEADS, i % HEADS);
            let query = &query[i * HEAD..][..HEAD];
            let score =
                |t| pairs(query, &key[place(t, head)..][..HEAD]) / (HEAD as f32).sqrt();
            let scores: Vec<f32> = (0..=token).map(score).collect();
            row[..=token].copy_from_slice(&shares(&scores));
        }
        look(Place::Attention(layer), &mut attention);

        // Each head mixes the values, in these shares.
        let mut mixed = vec![0.0; tokens * HEADS * HEAD];
        for (i, out) in mixed.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            for (t, share) in attention[i * tokens..][..=i / HEADS].iter().enumerate() {
                add_some(out, *share, &value[place(t, i % HEADS)..]);
            }
        }
        look(Place::Heads(layer), &mut mixed);
        through(&self.join, &mixed)
    }

    /// The second half: each token on its own, through 3,072 switches.
    fn work_alone(&self, lists: &[f32], layer: usize, look: Look) -> Vec<f32> {
        let lists = even_out_all(lists, &self.before_block);
        let gate = through(&self.gate, &lists);
        let mut inner = through(&self.up, &lists);
        for (n, g) in inner.iter_mut().zip(&gate) {
            *n *= g / (1.0 + (-g).exp());
        }
        look(Place::Neurons(layer), &mut inner);
        through(&self.down, &inner)
    }
}

/// Multiply two lists pair by pair, and add up.
fn even_out_all(lists: &[f32], weights: &[f32]) -> Vec<f32> {
    lists.chunks_exact(weights.len()).flat_map(|list| even_out(list, weights)).collect()
}

/// Mark a list with the place of its token, by turning pairs of numbers like the hands of a clock.
fn turn(part: &mut [f32], place: usize) {
    let half = HEAD / 2;
    for i in 0..half {
        let speed = 1.0 / 1e6f32.powf(i as f32 / half as f32);
        let (sin, cos) = (place as f32 * speed).sin_cos();
        let (a, b) = (part[i], part[i + half]);
        part[i] = a * cos - b * sin;
        part[i + half] = b * cos + a * sin;
    }
}

/// The model file: a list of contents, and then nothing but numbers.
struct ModelFile {
    file: File,
    contents: Value,
    numbers_start: u64,
}

impl ModelFile {
    fn open(path: &str) -> Result<ModelFile, String> {
        let bad = |e: std::io::Error| format!("{path}: {e}");
        let mut file = File::open(path).map_err(bad)?;
        let mut length = [0; 8];
        file.read_exact(&mut length).map_err(bad)?;
        let length = u64::from_le_bytes(length);
        if length > 1_000_000 {
            return Err(format!("{path}: this isn't the model file"));
        }
        let mut text = vec![0; length as usize];
        file.read_exact(&mut text).map_err(bad)?;
        let contents: Value =
            serde_json::from_slice(&text).map_err(|e| format!("{path}: {e}"))?;
        Ok(ModelFile { file, contents, numbers_start: 8 + length })
    }

    fn table(&mut self, name: &str) -> Result<Table, String> {
        let entry = &self.contents[name];
        let number =
            |v: &Value| v.as_u64().ok_or(format!("{name} isn't in the model file"));
        let (start, end) =
            (number(&entry["data_offsets"][0])?, number(&entry["data_offsets"][1])?);
        let rows = number(&entry["shape"][0])? as usize;
        let cols = entry["shape"][1].as_u64().unwrap_or(1) as usize;
        let mut bytes = vec![0; (end - start) as usize];
        if bytes.len() != rows * cols * 2 {
            return Err(format!("{name} has the wrong size"));
        }
        self.file
            .seek(SeekFrom::Start(self.numbers_start + start))
            .map_err(|e| e.to_string())?;
        self.file
            .read_exact(&mut bytes)
            .map_err(|_| "the model file is cut short".to_string())?;
        let numbers =
            bytes.as_chunks::<2>().0.iter().map(|&b| Half(u16::from_le_bytes(b))).collect();
        Ok(Table { rows, cols, numbers })
    }
}

impl Table {
    fn widened(&self) -> Vec<f32> {
        self.numbers.iter().map(|&n| f32::from(n)).collect()
    }
}
