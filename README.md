# command-trie

A compact radix trie for command-line tab completion and longest-prefix
matching. Designed for the build-once / query-many lifecycle of a line
editor or REPL dispatcher.

- No dependencies. `#![no_std]` (depends only on `alloc`). `Send + Sync`.
- The frozen trie uses at most three heap allocations for its structure:
  nodes, label bytes, and a one-byte-per-edge index for ASCII lookup.
  Siblings are contiguous, so a parent needs only the first child ID and
  the child count.
- Compact `u16` indices support up to 65,535 nodes and 65,535 bytes of
  edge labels after prefix sharing.
- Lookups are non-allocating; only methods that materialize keys allocate.
- Arbitrary UTF-8 keys: any `&str` is accepted; radix splits are
  char-aligned so labels are always valid UTF-8 (no normalization, no
  case folding, no grapheme awareness).

## Install

```toml
[dependencies]
command-trie = "1"
```

## Quick start

The crate is shaped around a build-once / query-many workload:

1. Construct a [`CommandTrieBuilder`], `insert` your commands.
2. Call [`CommandTrieBuilder::build`] to freeze it into a compact,
   read-only [`CommandTrie`].
3. Query the [`CommandTrie`] repeatedly for exact lookup,
   longest-prefix match against an input line, and completion enumeration.

```rust
use command_trie::CommandTrieBuilder;

let mut b = CommandTrieBuilder::new();
b.insert("commit",  "save changes");
b.insert("command", "shell command");
b.insert("config",  "settings");
let trie = b.build();

// Exact lookup.
assert_eq!(trie.get("commit"), Some(&"save changes"));

// Dispatch: split a typed line at the longest known command.
assert_eq!(
    trie.longest_prefix_match("commit -a"),
    Some(("commit", &"save changes")),
);

// Tab completion: longest unambiguous extension of a typed prefix.
assert_eq!(trie.completion_prefix("co").as_deref(),   Some("co"));
assert_eq!(trie.completion_prefix("comm").as_deref(), Some("comm"));
assert_eq!(trie.count_completions("comm"), 2);
```

## Command set limits

For a fixed set of REPL commands, call [`CommandTrieBuilder::build`] once
at startup. If commands come from configuration or plugins, use
[`CommandTrieBuilder::try_build`] to handle a size error instead of panicking:

```rust
use command_trie::{BuildError, CommandTrie, CommandTrieBuilder};

fn load_commands(names: &[&str]) -> Result<CommandTrie<usize>, BuildError> {
    let mut builder = CommandTrieBuilder::new();
    for (index, name) in names.iter().enumerate() {
        builder.insert(name, index);
    }
    builder.try_build()
}

let trie = load_commands(&["git", "git status"]).unwrap();
assert_eq!(trie.get("git status"), Some(&1));
```

The two limits are independent. Entry count alone cannot tell you whether
a set fits:

- [`BuildError::TooManyNodes`]: more than 65,535 nodes, including the root
  and branch points. Each non-root node has one incoming edge.
- [`BuildError::TooManyLabelBytes`]: more than 65,535 UTF-8 bytes across
  all edge labels. Shared prefixes count once: `git` and `git status` use
  10 bytes together, not 13.

**Depth matters separately.** A long command can occupy a single edge,
but `a`, `aa`, `aaa`, and so on create a node at every step. Builder
operations (including freezing and dropping), subtree counts and callback
traversals use stack space proportional to the depth they visit. Very deep
chains can overflow the stack and abort the process even when both storage
limits are met. `try_build()` checks storage only. Keep generated command
sets shallow, especially on small embedded stacks.

## Fish-style TAB handling

`subtrie` returns a view over every entry sharing a prefix and tells the
line editor exactly what to splice into the buffer:

```rust
# use command_trie::CommandTrieBuilder;
# let mut b = CommandTrieBuilder::new();
# b.insert("commit", ()); b.insert("command", ()); b.insert("config", ());
# let trie = b.build();
let sub = trie.subtrie("comma").unwrap();
assert_eq!(sub.extension(), "nd"); // splice this on TAB
assert!(sub.is_unique());          // and stop prompting

let sub = trie.subtrie("co").unwrap();
assert_eq!(sub.extension(), "");   // already at a branch point
assert!(!sub.is_unique());         // show the menu instead
```

## UTF-8

Keys are arbitrary `&str`. The builder splits edge labels on char
boundaries, so every label is itself valid UTF-8 and iteration order is
byte-lexicographic (which equals code-point order for valid UTF-8).

The crate is deliberately byte-oriented beyond that: there is **no**
Unicode normalization (`café` and `cafe\u{0301}` are different keys),
**no** case folding, and **no** grapheme-cluster awareness. Multi-byte
characters consume more of the label budget than ASCII characters.

The empty key `""` is legal; it associates a value with the trie root
and behaves like any other entry under iteration and longest-prefix match.

## API surface

Build phase — [`CommandTrieBuilder<T>`]:

- `insert(&str, T) -> Option<T>`
- `remove(&str) -> Option<T>` (re-merges passthroughs)
- `get` / `contains` / `len` / `is_empty` / `clear`
- `FromIterator<(K, T)>` and `Extend<(K, T)>` for `K: AsRef<str>`
- `build() -> CommandTrie<T>`
- `try_build() -> Result<CommandTrie<T>, BuildError>`

Query phase — [`CommandTrie<T>`]:

- `get` / `contains` / `len` / `is_empty`
- `longest_prefix_match(&str) -> Option<(&str, &T)>`
- `contains_prefix(&str) -> bool`
- `completion_prefix(&str) -> Option<String>` (longest unambiguous extension)
- `count_completions(&str) -> usize`
- `completions(&str) -> Vec<(String, &T)>` and
  `for_each_completion(&str, FnMut)`
- `subtrie(&str) -> Option<SubTrie<'_, T>>`
- `iter() / for_each(FnMut)` — alphabetical traversal

`SubTrie<'_, T>` adds `common_prefix`, `extension`, `is_unique`, `value`,
`unique_value`, `len`, `iter`, `for_each`.

`trie.iter()` starts in constant time and visits siblings lazily.
`trie.count_completions("")` uses the stored entry count. Counting a
non-empty prefix or constructing an exact-size subtrie iterator walks the
matching subtree. For a single pass without that count or a `String` per
match, use `for_each_completion`.

See [`examples/tab_completion.rs`](https://github.com/ogital-net/command-trie/blob/main/examples/tab_completion.rs)
and [`examples/command_dispatch.rs`](https://github.com/ogital-net/command-trie/blob/main/examples/command_dispatch.rs).

## Performance vs `radix_trie`

Measured on a 64-entry git-style command corpus with `u64` values (Apple Silicon, release,
Criterion 0.5.1, 50 samples with one second each for warm-up and measurement).
Benchmark source:
[`benches/comparison.rs`](https://github.com/ogital-net/command-trie/blob/main/benches/comparison.rs).

Lookups and prefix queries are several times faster than `radix_trie`:

| operation                          | command-trie | `radix_trie` |
|------------------------------------|-------------:|-------------:|
| `get` (short hit, `"rm"`)          |      6.5 ns  |     24.1 ns  |
| `get` (long hit, `"verify-commit"`)|      9.7 ns  |     45.4 ns  |
| `get` (miss)                       |      2.3 ns  |     20.0 ns  |
| `count_completions("co")`          |      9.4 ns  |    113.7 ns  |
| `count_completions("r")`           |     12.8 ns  |    326.7 ns  |

For lookup and first-result latency on wide Unicode branches, run
`cargo bench --bench lookup -- wide_unicode`.

Heap footprint (measured with `dhat`, see
[`examples/alloc_profile.rs`](https://github.com/ogital-net/command-trie/blob/main/examples/alloc_profile.rs)):

| library          | resident heap | live allocations |
|------------------|--------------:|-----------------:|
| **command-trie** |   **2,550 B** |            **3** |
| `radix_trie`     |      25,200 B |              166 |

The 64-command trie uses 89 nodes (2,136 bytes including inline values),
326 label bytes and 88 first bytes. An ASCII lookup searches the first
bytes of a sibling group and adds the matching position to the first
child ID. No separate array of child IDs is needed.

The larger `cap_32k` corpus (32,160 commands with shared prefixes and `u32`
values) uses 654,995 bytes after freezing, about 640 KiB in three allocations.
These figures exclude temporary storage used during construction.

This crate trades flexibility for these wins: the trie is immutable
after `build()` and the public API is read-mostly.
If you need a general-purpose mutable trie, prefer `radix_trie`.

## Scope

This crate is intentionally read-mostly. The frozen trie exposes no
mutation surface; the builder exposes only `insert` / `remove` / `clear`.
There is no `iter_mut` / `get_mut` / `keys` / `values`.

## License

BSD-2-Clause. See [`LICENSE`](https://github.com/ogital-net/command-trie/blob/main/LICENSE).
