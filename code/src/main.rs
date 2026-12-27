//! jharokha: look inside a small language model.
mod adds;
mod alarm;
mod carry;
mod clamp;
mod copying;
mod dice;
mod direct;
mod features;
mod finder;
mod halfway;
mod jobs;
mod looks;
mod lstm;
mod model;
mod neurons;
mod path;
mod push;
mod squeeze;
mod sums;
mod swap;
mod texts;
mod tokens;
mod twins;
mod unmix;
mod workers;

use model::Model;
use sums::shares;
use tokens::Tokens;

const HELP: &str = "jharokha, a window into a language model. Try:
  tokens \"The capital of France is\"      cut a text into tokens
  next \"The capital of France is\"        what could come next?
  write 12 \"The capital of France is\"    go on for 12 tokens
  ask                                    24 small questions
  compare \" France\" \" Italy\"             which words have similar lists?
  adds \"The capital of France is\"        what does each layer add?
  halfway \"The capital of France is\" \" Paris\"
                                         read the list after every layer
  swap \"question\" \" answer\" \"question 2\" \" answer 2\"
                                         copy from the first into the second
  twins 10                               swaps with dull twins, after layer 10
  look 20-13 \"The capital of France is\"
                                         what does head 13 of layer 20 look at?
  copying                                the heads that copy
  carry \"question\" \" answer\" \"question 2\" \" answer 2\"
                                         copy heads
  without 20-13 26-0                     switch heads off
  direct \"question\" \" answer\" \" other\"   which parts push the answer up?
  path                                   from the country to the answer
  squeeze 20 5 5                         20 things in 5 numbers
  neurons                                what makes a neuron active?
  unmix 16 40 64                         find 40 secret directions
  collect normal, learn normal 4096 2000 1, judge normal-1, features normal-1
                                         features
  push moods 25 20 \"My week at work has been\"
                                         push the model
  probe moods                            can a direction tell happy from sad?
  active normal-1 2412 \"text\"            how strong is a feature at each word?
  clamp normal-1 2412 0.4 20 \"text\"      hold one feature at a strength
  jobs                                   \"a\" or \"an\"
  alarm, alarm cells, alarm clamp        strange days on a motorway
  alarm day 2017-11-23, alarm twelve     one day by the hour; twelve other starts";

/// The model, and the tokens that it reads and writes.
struct Window {
    model: Model,
    tokens: Tokens,
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    if let Err(problem) = command(&words) {
        eprintln!("{problem}");
        std::process::exit(1);
    }
}

fn command(words: &[&str]) -> Result<(), String> {
    match words {
        ["tokens", text] => show_tokens(&read_tokens()?, text),
        ["next", text] => Window::open()?.next(text),
        ["write", count, text] => {
            Window::open()?.write(number(count)?, text);
        }
        ["compare", words @ ..] if words.len() > 1 => Window::open()?.compare(words),
        ["adds", text] => Window::open()?.adds(text),
        ["halfway", text, answer] => Window::open()?.halfway(text, answer),
        ["halfway", text] => Window::open()?.halfway_all(text),
        ["halfway"] => Window::open()?.halfway_capitals()?,
        ["swap", from, a, into, b, layer, token] => {
            let window = Window::open()?;
            window.swap(&window.pair(from, a, into, b)?, number(layer)?, number(token)?);
        }
        ["swap", from, a, into, b] => {
            let window = Window::open()?;
            window.swap_map(&window.pair(from, a, into, b)?);
        }
        ["twins", layer] => Window::open()?.twins(number(layer)?)?,
        ["look", text] => Window::open()?.lookers(text),
        ["look", head, text] => Window::open()?.look(head_name(head)?, text),
        ["copying"] => Window::open()?.copying(),
        ["direct", text, answer, other] => Window::open()?.direct(text, answer, other),
        ["carry", from, a, into, b] => {
            let window = Window::open()?;
            window.carry(&window.pair(from, a, into, b)?);
        }
        ["without", heads @ ..] if !heads.is_empty() => {
            let heads =
                heads.iter().map(|h| head_name(h)).collect::<Result<Vec<_>, _>>()?;
            Window::open()?.without(&heads)?;
        }
        ["path"] => Window::open()?.path()?,
        ["squeeze", things, numbers, percent] => {
            squeeze::squeeze(number(things)?, number(numbers)?, number(percent)?)
        }
        ["neurons", wanted @ ..] => {
            let wanted = wanted.iter().map(|w| number(w)).collect::<Result<Vec<_>, _>>()?;
            Window::open()?.neurons(&wanted)?
        }
        ["unmix", width, secrets, features] => {
            unmix::unmix(number(width)?, number(secrets)?, number(features)?)
        }
        ["collect", name] => Window::open()?.collect(name)?,
        ["learn", name, features, steps, seed] => {
            features::learn(name, number(features)?, number(steps)?, number(seed)?)?
        }
        ["judge", name] => Window::open()?.judge(name)?,
        ["same", one, two] => features::same(one, two)?,
        ["split", small, large] => features::split(small, large)?,
        ["features", name, wanted @ ..] => {
            let wanted = wanted.iter().map(|w| number(w)).collect::<Result<Vec<_>, _>>()?;
            Window::open()?.show_features(name, &wanted)?
        }
        ["probe", name] => Window::open()?.probe(name)?,
        ["push", name] => Window::open()?.push(name)?,
        ["push", name, percent, count, text] => {
            let percent =
                percent.parse().map_err(|_| format!("{percent} isn't a number"))?;
            Window::open()?.write_pushed(name, percent, number(count)?, text)?;
        }
        ["clamp-test", name, feature, strength, words @ ..] => {
            let strength =
                strength.parse().map_err(|_| format!("{strength} isn't a number"))?;
            Window::open()?.clamp_test(name, number(feature)?, strength, words)?;
        }
        ["active", name, f, text] => Window::open()?.active(name, number(f)?, text)?,
        ["clamp", name, feature, strength, count, text] => {
            let strength =
                strength.parse().map_err(|_| format!("{strength} isn't a number"))?;
            Window::open()?.clamp(
                name,
                number(feature)?,
                strength,
                number(count)?,
                text,
            )?;
        }
        ["jobs"] => Window::open()?.jobs()?,
        ["alarm"] => alarm::alarm()?,
        ["alarm", "cells"] => alarm::cells()?,
        ["alarm", "clamp"] => alarm::clamp()?,
        ["alarm", "day", date] => alarm::by_the_hour(date)?,
        ["alarm", "twelve"] => alarm::twelve()?,
        ["ask"] => Window::open()?.ask()?,
        _ => println!("{HELP}"),
    }
    Ok(())
}

fn number(word: &str) -> Result<usize, String> {
    word.parse().map_err(|_| format!("{word} isn't a number"))
}

/// A head is written as its layer and its number: 20-13.
fn head_name(word: &str) -> Result<(usize, usize), String> {
    let (layer, head) =
        word.split_once('-').ok_or(format!("{word}: write a head like 20-13"))?;
    let (layer, head) = (number(layer)?, number(head)?);
    if layer < model::LAYERS && head < model::HEADS {
        Ok((layer, head))
    } else {
        Err(format!("{word}: layers go from 0 to 27, and heads from 0 to 15"))
    }
}

/// The folder with the model: `model`, or the one that JHAROKHA_MODEL names.
fn model_file(name: &str) -> String {
    let folder = std::env::var("JHAROKHA_MODEL").unwrap_or("model".into());
    format!("{folder}/{name}")
}

fn read_tokens() -> Result<Tokens, String> {
    Tokens::read(&model_file("tokenizer.json")).map_err(|e| {
        format!("{e}\nIs the model there? \"Before you start\" shows how to get it.")
    })
}

fn show_tokens(tokens: &Tokens, text: &str) {
    for id in tokens.cut(text) {
        println!("{id:>7}  {:?}", tokens.text(&[id]));
    }
}

/// The places in a list of scores, best score first.
fn best_first(scores: &[f32]) -> Vec<usize> {
    let mut places: Vec<usize> = (0..scores.len()).collect();
    places.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    places
}

impl Window {
    fn open() -> Result<Window, String> {
        let tokens = read_tokens()?;
        Ok(Window { model: Model::read(&model_file("model.safetensors"))?, tokens })
    }

    /// The ten best guesses for the next token.
    fn next(&self, text: &str) {
        let scores = self.model.run(&self.tokens.cut(text));
        let shares = shares(&scores);
        println!("  score   share  token");
        for place in best_first(&scores).into_iter().take(10) {
            let token = self.tokens.text(&[place as u32]);
            println!("{:7.2} {:6.1}%  {token:?}", scores[place], 100.0 * shares[place]);
        }
    }

    /// Take the best guess, put it behind the text, and ask again.
    fn write(&self, count: usize, text: &str) {
        let mut ids = self.tokens.cut(text);
        for _ in 0..count {
            let scores = self.model.run(&ids);
            ids.push(best_first(&scores)[0] as u32);
        }
        println!("{}", self.tokens.text(&ids));
    }

    /// Where in the list of guesses is the answer that we want? And which token is first?
    fn place(&self, question: &str, answer: &str) -> (usize, String) {
        let guesses = best_first(&self.model.run(&self.tokens.cut(question)));
        let wanted = self.tokens.cut(answer)[0] as usize;
        let place = guesses.iter().position(|&guess| guess == wanted).unwrap() + 1;
        (place, self.tokens.text(&[guesses[0] as u32]))
    }

    /// How many of our questions does the model get right?
    fn ask(&self) -> Result<(), String> {
        let file =
            std::fs::read_to_string("data/questions.txt").map_err(|e| e.to_string())?;
        let questions: Vec<_> =
            file.lines().filter_map(|line| line.split_once('|')).collect();
        let places = workers::for_each(&questions, |(q, a)| self.place(q, a));
        for ((question, answer), (place, first)) in questions.iter().zip(&places) {
            if *place == 1 {
                println!("yes  {question}{answer}");
            } else {
                println!(
                    "no   {question} ... {first:?} is first,{answer} is number {place}"
                );
            }
        }
        let right = places.iter().filter(|(place, _)| *place == 1).count();
        println!("{right} of {} right", questions.len());
        Ok(())
    }
}
