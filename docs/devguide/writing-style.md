# Writing style guide

This guide covers the prose in Qiskit: Python docstrings, Rust documentation
comments, C API documentation comments, code comments, error messages, release notes, commit
messages, and pull-request descriptions.
For code formatting, see [Style and lint](contributing.md#style-and-lint).

This guide summarizes common rules and conventions this repository aims to adhere to.
For topics it does not cover, follow these two sources:

- [IBM Style](https://www.ibm.com/docs/en/ibm-style), the IBM style guide.
- The Qiskit documentation style guide, [Writing for IBM Quantum: Common IBM Style
  "gotchas"](https://github.com/Qiskit/documentation/blob/main/style-guide.md).

## A note to AI agents

This file aims to be a useful reference for human authors. It also serves as a directive to AI
agents for the style they _must_ adhere to when writing prose; some models have a tendency to be
overly verbose, to use sentence structures that read unnaturally, and to inject content present in
their context window that is relevent to their process of code generation but not to the final
output committed to the project. In short, a central purpose of this document to help reduce
AI-slop, improve code quality and maintainability, and lower the review time of maintainers.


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


## General rules

These rules apply to all the text in the preceding lists.
They are enforced for published text but only encouraged for contributor text.

### Grammar

- Use American spelling, such as "behavior", "optimization", and "initialize".
- Use the present tense. Use "will" only for a planned event, such as the removal of a deprecated
  function.
- Use the active voice where you can.
- Address the reader as "you". Do not use "I" or "we" in published text.
- Write short sentences where possible. One clause in each sentence is often best.
- Do not make a gerund phrase the subject of a sentence. The exception is a gerund that names 
  a technical operation, such as"routing".
- Do not start a sentence with "And", "But", "So", or "Or".
- Do not describe software as if it thinks or wants. Verbs such as "return", "raise", and 
  "run" are correct for functions.

### Word choice

- Use simple, literal words. Write "use" instead of "utilize", and "run" instead of "execute".
  Do not use idioms or metaphors.
- Write "for example", "that is", "and so on", and "versus". Do not use the Latin abbreviations
  "e.g.", "i.e.", "etc.", and "vs.".
- Use "can" for ability and "might" for possibility. Do not use "may".
- Use "because" to give a reason. Do not use "since" or "as" for this purpose.
- Use "after" for a sequence of events. Do not use "once" for this purpose.
- Do not use "please" or "and/or". Do not join two words with a slash.
- Refer to other content as "preceding" or "later". Do not use "above" or "below".
- Repeat a noun if "it" or "this" could refer to more than one thing.
- Use one term for one concept. Do not replace a term with a synonym for variety.
- Avoid the words "carries" and "load-bearing".

### Punctuation and format

- Use the serial comma: "qubits, clbits, and parameters".
- Put a comma before "which". Do not put a comma before "that".
- Use sentence case for headings. Use plain, descriptive headings, such as "Python docstrings".
- Start each list item with a capital letter. End all the items in a list with a period, or end
  none of them.
- Introduce a list with a complete sentence. Do not complete the sentence in the list items.
- Use bold and italics only on a noun, or on a new term at its first use.


## Python docstrings

Docstrings use the Google style. Sphinx renders them with the `sphinx.ext.napoleon` extension. The
sections are `Args:`, `Returns:`, `Raises:`, and so on.

The summary line is a single line. For a function or a method, the summary line uses the imperative
mood: "Return the number of qubits." For a class, an attribute, or a module, the summary line is a
noun phrase: "A table of the gate durations in a target."

The rendered documentation shows the types from the annotations. Do not repeat the types in the 
docstring.

Use Sphinx roles for cross-references, such as ``:class:`.QuantumCircuit` `` and
``:meth:`~.QuantumCircuit.append` ``. Use double backticks for inline code, such as ` ``None`` `.

Describe the current behavior in a docstring. Do not write "now", "no longer", or "used to" in a
docstring. Put the history of a change in a release note.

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

- `# Safety` is required for every `unsafe fn`. Clippy checks this rule. 
  Explain each `unsafe` block in a `// SAFETY:` comment directly before the block.
- `# Errors` and `# Panics` are optional. Add them when the conditions are not obvious from the
  summary.
- `# Example` contains examples. Write the examples as doctests.


## C API documentation comments

C API documentation comments are published. The general rules apply to them. The required
layout, with `@param`, `@return`, groups, ownership, and safety, is in
[Documentation](cext.md#documentation) in the C API guide.


## Code comments

Do not use comments to restate facts obvious from nearby code. Instead, comments are helpful to
describe an invariant or the reason for a choice. Do not repeat in a comment what a line of code
does. Put the history of a change in the commit message or the PR description rather than in a 
comment.


## Error messages

Write an error message as a complete sentence that starts with a capital letter. State what is
wrong. Include the value that caused the error, if there is one.

```python
raise CircuitError(f"The qubit index {index} is out of range for a circuit with {n} qubits.")
```


## Release notes

Write release notes with `reno`. For the process and the required content, see [Release
notes](contributing.md#release-notes).

Release notes are records of changes. Words such as "now" and "no longer" are correct in a release
note. Use the same Sphinx roles as in docstrings.


## Commit messages and pull requests

Qiskit squash-merges pull requests. The title of the pull request becomes the summary line of the
commit. Follow the title rules in the [pull request author
checklist](contributing.md#pull-request-author-checklist):

- Make the title concise.
- Make the title clear without a link to an issue.
- Do not put an issue number in the title.

Use the imperative mood in the title. Put identifiers in backticks. These titles follow the rules:

- "Fix `ApplyLayout` with empty layouts"
- "Add `Pass::into_passmanager` helper"
- "Swap `ParameterExpression::name_map` to `IndexMap`"

In the description, state what the change is and why it is necessary. Link an issue with
`fixes #1234`. Keep the description concise. The [generative AI
policy](contributing.md#use-of-generative-ai) recommends that you write the description yourself.
