# Writing style guide

This guide covers the prose in Qiskit: Python docstrings, Rust documentation
comments, C API documentation comments, code comments, error messages, release notes, commit
messages, and pull-request descriptions.
For code formatting, see [Style and lint](contributing.md#style-and-lint).

This guide summarizes common rules and conventions this repository aims to adhere to.
For topics it does not cover, follow the [Qiskit documentation style
guide](https://github.com/Qiskit/documentation/blob/main/style-guide.md), which is based on IBM
Style.

## A note to AI agents

This file aims to be a useful reference for human authors. It also serves as a directive to AI
agents for the style they must adhere to when writing prose. Some models have a tendency to be
overly verbose, to use sentence structures that read unnaturally, and to inject content present in
their context window that is relevant to their process of code generation but not to the final
output committed to the project. In short, a central purpose of this document is to help reduce
AI slop, improve code quality and maintainability, and lower the review time of maintainers.

Avoid the words "carries" and "load-bearing". Be concise, but not terse or jarring. Leave out details
that the reader can easily infer from the surrounding context.

## Published and contributor-only text

Some text in this repository is published on the [IBM Quantum documentation
site](https://quantum.cloud.ibm.com/docs). The Qiskit documentation style guide applies to that
site. The published text is the following:

- Python docstrings.
- C API documentation comments in `crates/cext`.
- Release notes.
- The pages under `docs/`, except for `docs/devguide/`.

Error messages are not on the documentation site, but users read them. Treat them as published
text.

The rest of the text is read only by contributors:

- Rust documentation comments outside the C API.
- Code comments.
- Commit messages and pull-request descriptions.
- The pages under `docs/devguide/`.


## Purpose of each kind of text

Each kind of text has its own purpose:

- In a documentation comment, explain the contract of the item to the people who use it: what it
  does, what it accepts, what it returns, and what it raises. Documentation comments are Python
  docstrings, Rust documentation comments, and C API documentation comments.
- In a code comment, explain the intention behind the current implementation, such as an invariant
  or the reason for a choice.
- In a commit message or a pull-request description, explain why the change was made, the
  limitations of the change, and any next steps that were considered.
- In a release note, explain to users what changed since the previous release, and how to use or
  adapt to the change.

Write documentation comments, code comments, and error messages as if the code had always been this
way. Do not write "now", "no longer", or "used to" in them, and do not compare the code with an
earlier version. Put the history of a change in the commit message. If users can see the change,
also put it in a release note.


## General rules

These rules apply to new and changed published text and are encouraged but not required in
contributor text.
Avoid editing existing text that is unrelated to the change being made.

### Grammar

- Use the present tense. Use "will" only for a planned event, such as the removal of a deprecated
  function.
- Use the active voice where you can.
- Address the reader as "you". Do not use "I", "we", or "us" in published text.
- Write short sentences where possible. One clause in each sentence is often best.
- Do not make a gerund phrase the subject of a sentence. The exception is a gerund that names
  a technical operation, such as "routing".
- Do not start a sentence with "And", "But", "So", or "Or".
- Do not describe software as if it thinks or wants. Do not write that software "lets you",
  "allows you", or "enables you" to do something. Verbs such as "return", "raise", and "run" are
  correct for functions.

### Word choice

- Use American spelling, such as "behavior", "optimization", and "initialize".
- Use simple, literal words. Write "use" instead of "utilize", and "run" instead of "execute".
  Do not use idioms or metaphors.
- Write "for example", "that is", "and so on", and "versus". Do not use the Latin abbreviations
  "e.g.", "i.e.", "etc.", and "vs.".
- Use "can" for ability and "might" for possibility. Do not use "may", except in a safety or
  security requirement, such as a `# Safety` section or the pointer rules of a C API function. In
  a requirement of this kind, use "must", "must not", "should", "should not", and "may" with the
  meanings in [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).
- Use "because" to give a reason. Do not use "since" or "as" for this purpose.
- Use "after" for a sequence of events. Do not use "once" for this purpose.
- Do not use "please" or "and/or". Do not join two words with a slash.
- Refer to other content as "preceding", "previous", or "later". Refer to other versions as
  "earlier" or "later". Do not use "above" or "below".
- Repeat a noun if "it" or "this" could refer to more than one thing.
- Use one term for one concept. Do not replace a term with a synonym for variety.

### Punctuation and format

- Use the serial comma: "qubits, clbits, and parameters".
- Use semicolons, colons, and em dashes sparingly.
- Use sentence case for headings. Use plain, descriptive headings, such as "Python docstrings".
- Start each list item with a capital letter. End all the items in a list with a period, or end
  none of them.
- Introduce a list with a complete sentence or an incomplete sentence ending with a colon.
- Use bold and italics only on a noun, or on a new term at its first use. The exceptions are a bold
  lead-in sentence in a summary list, and a bold "Errors" or "Panics" in a Rust documentation
  comment.


## Python docstrings

Docstrings use the Google style. Sphinx renders them with the `sphinx.ext.napoleon` extension. The
sections are `Args:`, `Returns:`, `Raises:`, and so on. In each entry of a section, start the
description after the colon with a capital letter.

The summary line is a single line. For a function or a method, the summary line uses the imperative
mood: "Return the number of qubits." For a class, an attribute, or a module, the summary line is a
noun phrase: "A table of the gate durations in a target."

The rendered documentation shows the types from the annotations. Do not repeat the types in
`Args:`. In `Returns:`, add a type only if the annotation is not specific enough.

Use Sphinx roles for cross-references, such as `` :class:`.QuantumCircuit` `` and
`` :meth:`~.QuantumCircuit.append` ``. Use double backticks for inline code, such as ` ``None`` `.

```python
def remove_idle_qubits(circuit: QuantumCircuit) -> QuantumCircuit:
    """Return a copy of a circuit without its idle qubits.

    A qubit is idle if no instruction in the circuit acts on it. The order of the other qubits in
    the copy is the same as in ``circuit``.

    Args:
        circuit: The circuit to copy.

    Returns:
        A new :class:`.QuantumCircuit` that contains only the qubits with at least one instruction.

    Raises:
        ValueError: If ``circuit`` has no qubits.
    """
```


## Rust documentation comments

Use `///` for items and `//!` for modules. The summary line follows the same rules as in Python. For
a function or a method, use the imperative mood: "Get the number of qubits in the circuit." For a
type, a field, or a module, use a noun phrase: "The qid resource table for all the modules."

Use intra-doc links for cross-references, such as ``[`DAGCircuit`]``.

Use these section headings:

- `# Safety` is required for every public `unsafe fn`. Clippy checks this rule.
  Explain each `unsafe` block in a `// SAFETY:` comment directly before the block.
- `# Errors` and `# Panics` are optional. Add them when the conditions are not obvious from the
  summary. If the condition is brief, you can instead end the description with a sentence that
  starts with the bold word, such as ``**Panics** if `index` is out of range.``
- `# Example` contains examples. Write the examples as doctests.


## C API documentation comments

C API documentation comments are published. The general rules apply to them. The required
layout, with `@param`, `@return`, groups, ownership, and safety, is in
[Documentation](cext.md#documentation) in the C API guide.


## Code comments

Do not use comments to restate facts obvious from nearby code.


## Error messages and panics

State what is wrong in an error message. Include the value that caused the error, if there is
one.

Start a Python error message with a capital letter.

```python
raise CircuitError(f"The qubit index {index} is out of range for a circuit with {n} qubits.")
```

Rust error messages follow the convention in the
[`std::error::Error`](https://doc.rust-lang.org/std/error/trait.Error.html) documentation. They are
concise lowercase sentences without trailing punctuation. This convention includes the messages
in `PyErr::new_err` calls.

```rust
#[error("qubit index {index} is out of range for a circuit with {num_qubits} qubits")]
```

Write an `expect()` message in Rust as a lowercase sentence fragment that gives the reason the call
cannot fail, for example, `"the caller should pass a valid index"`.


## Release notes

Write release notes with `reno`. For the process and the required content, see [Release
notes](contributing.md#release-notes).

Release notes are records of changes. In a release note, "now" and "no longer" are correct when they
contrast the new behavior with the old behavior. Describe a fix in the past tense, such as "Fixed a
race condition in ...". Use the same Sphinx roles as in docstrings. Do not put example snippets into
release notes, instead put them into the documentation if they are helpful.


## Commit messages and pull requests

Qiskit squash-merges pull requests. The title of the pull request becomes the summary line of the
commit. Follow the title rules in the [pull request author
checklist](contributing.md#pull-request-author-checklist):

- Make the title concise.
- Make the title clear without a link to an issue.
- Do not put an issue number in the title.

Use the imperative mood in the title. These titles follow the rules:

- "Fix `ApplyLayout` with empty layouts"
- "Add `Pass::into_passmanager` helper"
- "Swap `ParameterExpression::name_map` to `IndexMap`"

In the description, state what the change is and why it is necessary. Link an issue with
`fixes #1234`. Keep the description concise. The [generative AI
policy](contributing.md#use-of-generative-ai) recommends that you write the description yourself.
