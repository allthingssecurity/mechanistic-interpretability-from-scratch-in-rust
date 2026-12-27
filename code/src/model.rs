//! The language model: read its numbers from the file, and run it on some tokens.
use crate::sums::{Table, even_out, shares, through, widen};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// How many layers the model has.
pub const LAYERS: usize = 28;
/// How many numbers it keeps for each token.
pub const WIDTH: usize = 1024;
/// How many heads look around in each layer.
pub const HEADS: usize = 16;
/// How many numbers each head works with.
pub const HEAD: usize = 128;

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
        let row = |&t: &u32| self.words.row(t as usize).iter().map(|&n| widen(n));
        let mut lists: Vec<f32> = tokens.iter().flat_map(row).collect();
        for layer in &self.layers {
            let fetched = layer.look_around(&lists);
            add(&mut lists, &fetched);
            let worked_out = layer.work_alone(&lists);
            add(&mut lists, &worked_out);
        }
        self.scores(&lists[lists.len() - WIDTH..])
    }

    /// Compare a list with the row of every token.
    fn scores(&self, list: &[f32]) -> Vec<f32> {
        through(&self.words, &even_out(list, &self.at_the_end))
    }
}

impl Layer {
    /// The first half of a layer: 16 heads fetch something from the tokens so far.
    fn look_around(&self, lists: &[f32]) -> Vec<f32> {
        let lists = even_out_all(lists, &self.before_heads);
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
        let mut fetched = vec![0.0; query.len()];
        for (i, out) in fetched.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            let (token, head) = (i / HEADS, i % HEADS);
            // Two heads share their keys and values.
            let place = |t: usize| (t * HEADS / 2 + head / 2) * HEAD;
            let query = &query[i * HEAD..][..HEAD];
            let score = |t| pairs(query, &key[place(t)..][..HEAD]) / (HEAD as f32).sqrt();
            // A token can look at itself and at those before it.
            let attention = shares(&(0..=token).map(score).collect::<Vec<f32>>());
            for (t, share) in attention.iter().enumerate() {
                for (o, v) in out.iter_mut().zip(&value[place(t)..]) {
                    *o += share * v;
                }
            }
        }
        through(&self.join, &fetched)
    }

    /// The second half: each token on its own, through 3,072 switches.
    fn work_alone(&self, lists: &[f32]) -> Vec<f32> {
        let lists = even_out_all(lists, &self.before_block);
        let gate = through(&self.gate, &lists);
        let mut inner = through(&self.up, &lists);
        for (n, g) in inner.iter_mut().zip(&gate) {
            *n *= g / (1.0 + (-g).exp());
        }
        through(&self.down, &inner)
    }
}

fn add(lists: &mut [f32], more: &[f32]) {
    for (a, b) in lists.iter_mut().zip(more) {
        *a += b;
    }
}

/// Multiply two lists pair by pair, and add up.
fn pairs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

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
            bytes.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        Ok(Table { rows, cols, numbers })
    }
}

impl Table {
    fn widened(&self) -> Vec<f32> {
        self.numbers.iter().map(|&n| widen(n)).collect()
    }
}
