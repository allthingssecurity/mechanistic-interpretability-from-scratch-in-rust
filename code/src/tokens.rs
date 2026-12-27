//! Cut a text into tokens, and turn tokens back into text.
//! The list of tokens and the rules for joining them come with the model, in `tokenizer.json`.
use serde_json::Value;
use std::collections::HashMap;

pub struct Tokens {
    /// The letters of every token. The place in this list is the token's number.
    spelling: Vec<Vec<u8>>,
    /// The token for each single byte.
    single: [u32; 256],
    /// Two tokens that may be joined: which rule it is, and the token they make.
    joins: HashMap<(u32, u32), (usize, u32)>,
}

impl Tokens {
    pub fn read(path: &str) -> Result<Tokens, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let json: Value =
            serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        let vocab = json["model"]["vocab"].as_object().ok_or("no list of tokens")?;
        let extra = json["added_tokens"].as_array().ok_or("no list of extra tokens")?;
        let rules = json["model"]["merges"].as_array().ok_or("no rules for joining")?;
        let number = |v: &Value| v.as_u64().unwrap_or(0) as usize;

        // The file writes a space as `Ġ` and so on, one printable sign for each byte.
        let bytes: HashMap<char, u8> = signs().into_iter().zip(0..=255).collect();
        let mut spelling = vec![vec![]; vocab.len() + extra.len()];
        for (name, id) in vocab {
            spelling[number(id)] = name.chars().map(|c| bytes[&c]).collect();
        }
        for token in extra {
            spelling[number(&token["id"])] = token["content"].as_str().unwrap_or("").into();
        }
        let id = |name: &str| number(&vocab[name]) as u32;
        let mut joins = HashMap::new();
        for (rule, pair) in rules.iter().enumerate() {
            let pair =
                pair.as_str().and_then(|p| p.split_once(' ')).ok_or("a strange rule")?;
            joins.insert(
                (id(pair.0), id(pair.1)),
                (rule, id(&format!("{}{}", pair.0, pair.1))),
            );
        }
        let single = signs().map(|c| id(&c.to_string()));
        Ok(Tokens { spelling, single, joins })
    }

    /// Text to tokens: start with single letters, and join neighbours as long as a rule fits.
    pub fn cut(&self, text: &str) -> Vec<u32> {
        let mut all = vec![];
        for piece in pieces(text) {
            let mut ids: Vec<u32> =
                piece.bytes().map(|b| self.single[b as usize]).collect();
            // Of all the rules that fit, the earliest in the list goes first.
            while let Some((_, joined, at)) = (1..ids.len())
                .filter_map(|i| {
                    self.joins.get(&(ids[i - 1], ids[i])).map(|j| (j.0, j.1, i))
                })
                .min()
            {
                ids[at - 1] = joined;
                ids.remove(at);
            }
            all.extend(ids);
        }
        all
    }

    /// Tokens to text.
    pub fn text(&self, ids: &[u32]) -> String {
        let spelling =
            |&id: &u32| self.spelling.get(id as usize).cloned().unwrap_or_default();
        String::from_utf8_lossy(&ids.iter().flat_map(spelling).collect::<Vec<u8>>())
            .into_owned()
    }
}

/// One printable sign for each of the 256 bytes. Most stand for themselves.
fn signs() -> [char; 256] {
    let mut spare = 256;
    std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            spare += 1;
            char::from_u32(spare - 1).unwrap()
        }
    })
}

/// Cut the text into words, digits, punctuation and spaces. Tokens never reach across a cut.
/// A word keeps the space in front of it.
fn pieces(text: &str) -> Vec<&str> {
    let letter = |c: char| c.is_alphabetic();
    let newline = |c: char| c == '\n' || c == '\r';
    let other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let mut all = vec![];
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        // How many bytes from `start` on belong together?
        let run = |start: usize, fits: &dyn Fn(char) -> bool| {
            start
                + rest[start..]
                    .chars()
                    .take_while(|&c| fits(c))
                    .map(char::len_utf8)
                    .sum::<usize>()
        };
        let one = first.len_utf8();
        let second = rest[one..].chars().next().unwrap_or(' ');
        let small = rest.get(..3).or(rest.get(..2)).unwrap_or("").to_lowercase();
        let spaces = run(0, &char::is_whitespace);
        let end = if ["'re", "'ve", "'ll"].contains(&small.as_str()) {
            3
        } else if ["'s", "'t", "'m", "'d"].iter().any(|s| small.starts_with(s)) {
            2
        } else if letter(first)
            || (letter(second) && !newline(first) && !first.is_numeric())
        {
            run(one, &letter)
        } else if first.is_numeric() {
            one
        } else if other(first) || (first == ' ' && other(second)) {
            run(run(one, &other), &newline)
        } else if let Some(last) = rest[..spaces].rfind(newline) {
            last + 1
        } else if spaces == rest.len() || spaces == one {
            spaces
        } else {
            // The last space goes with the next word.
            spaces - rest[..spaces].chars().next_back().map_or(0, char::len_utf8)
        };
        all.push(&rest[..end]);
        rest = &rest[end..];
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_keep_their_space() {
        assert_eq!(
            pieces("The capital of France is"),
            ["The", " capital", " of", " France", " is"]
        );
        assert_eq!(pieces("I'M it's 25!"), ["I", "'M", " it", "'s", " ", "2", "5", "!"]);
        assert_eq!(pieces("a  b\n\n c;\n"), ["a", " ", " b", "\n\n", " c", ";\n"]);
    }

    #[test]
    fn every_byte_has_its_own_sign() {
        let mut all = signs().to_vec();
        assert_eq!(all[b' ' as usize], 'Ġ');
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 256);
    }
}
