# Mechanistic Interpretability from Scratch in Rust: the code

This is the code for the book **Mechanistic Interpretability from Scratch in Rust: Look inside a small language model on your own laptop**, by Shashank Mohan Jain.

The program is called **jharokha**, after the carved window of an Indian palace. It runs a small language model on your own computer and lets you look at what goes on inside.

## Try it

You need git, Rust from [rustup](https://rustup.rs), 3 GB of free disk space and about 2 GB of free memory. The program was tested on macOS on an Apple M-series Mac. It was not tested on Linux.

`sh get-model.sh` fetches the language model, 1.2 GB, from its publisher.

```
cd code
sh get-model.sh
cargo run -q -- next "The capital of France is"
```

## One tag for each chapter

| Tag | Chapter | What is new |
|---|---|---|
| `ch01` | One word at a time | the model runs, and gives a list of guesses |
| `ch02` | A list that is added to | compare the lists of words, and see how much each layer adds |
| `ch03` | Watch the guess form | read the model's guess after every layer |
| `ch04` | Swap one piece | copy one list from one question into another |
| `ch05` | Was that luck? | the same for 24 questions, with random twins |
| `ch06` | Who looks at whom? | see which words a head looks at |
| `ch07` | The heads that copy | find the heads that copy, and switch them off |
| `ch08` | Two heads that carry a capital | which heads carry the capital, and what each part pushes towards |
| `ch09` | Draw the path | free only a few pieces and freeze the rest |
| `ch10` | More ideas than numbers | neurons that do several things, and a tiny network that squeezes |
| `ch11` | Pull them apart | a sparse autoencoder, tested on a mixture we made ourselves |
| `ch12` | The same on the model | the same on the language model, with a scrambled twin |
| `ch13` | Push an idea | push the model with a direction, and hold a feature at a fixed value |
| `ch14` | It has the word and still says "a" | does the model plan one word ahead? |
| `ch15` | How the big labs look | no new code |
| `ch16` | Why did the alarm go off? | a small network that finds strange days on a motorway, and the cells that say why |

## Licence

The practice text `code/data/books.txt` holds parts of eleven old books from [Project Gutenberg](https://www.gutenberg.org). They are in the public domain in the United States. In other countries, check your own rules.

The traffic counts in `code/data/traffic.txt` are made from [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B) by John Hogue, UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). What was changed is written at the top of the file.

The code has the MIT licence, see `LICENSE`. The model is [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) by the Qwen team, under Apache 2.0. It is not in this repository.
