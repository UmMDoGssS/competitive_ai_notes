# About this vault

This Obsidian vault is a personal knowledge base for a 2026 IOAI bronze medalist, capturing the knowledge and experience gained while learning and competing in AI. Its purpose is to turn those lessons into concise, practical notes that are easy to navigate and quick to reference during future study, practice, and competitions.

## Folder structure

Organize knowledge notes by subject using the following folders:

| **Folder** | **Contents** |
| --- | --- |
| `00 - Problems/` | A history of all problems worked on. |
| `01 - Foundation/` | Mathematical foundations, mainly probability and linear algebra. |
| `02 - Data & Preprocessing/` | Methods for processing, preprocessing, and representing data. |
| `03 - Metrics & Objectives/` | Task types, evaluation metrics, loss functions, and how to optimize for them. |
| `04 - Classical Machine Learning/` | Classical machine-learning algorithms. |
| `05 - Deep Neural Nets/` | Deep-learning algorithms, neural-network components, and architectures. |
| `06 - Techniques/` | Code snippets, libraries, reusable workflows, and practical knowledge. |
| `99 - Meta/` | Templates, assets, and reference material. |

Store each problem note at:

```text
00 - Problems/<YYYY-mm-dd>/<Task name>/<Task name>.md
```

## Markdown formatting

Leave exactly one blank line above and below every Markdown heading. If a file has no frontmatter, its first H1 heading may start on the first line.

Use `**bold**` for the full contents of every Markdown table header cell, including in templates.

## Templates

Every knowledge note uses one of four templates. Before creating or restructuring a note, choose its type and read the corresponding annotated template:

- [Method](.agents/templates/Method.md): a computational component, how it works, and how to use it.
- [Problem](.agents/templates/Problem.md): a particular task, its requirements, and the solution process.
- [Technique](.agents/templates/Technique.md): a reusable intervention or workflow, when to apply it, and how to verify it.
- [Theory](.agents/templates/Theory.md): a standalone concept, mathematical object, result, or phenomenon.

Follow these structural rules:

- Keep all H1 headings exactly as given, including their numbering and order.
- H2 sections are optional for Method, Technique, and Theory; omit sections that do not apply.
- For Problem, keep every predefined H2. Add H2s under `# 02. Solution` for individual changes or experiments.
- Choose H3 and deeper headings case by case to suit the topic.
- Keep the matching type tag in the note's frontmatter.

The copies in [`.agents/templates`](.agents/templates/) are agent guides: their comments explain what belongs in each section and should not be copied into notes. The copies in [`99 - Meta/Templates`](99%20-%20Meta/Templates/) are comment-free Obsidian templates for writing. When changing a template's structure, keep the headings and frontmatter aligned between both copies.

### Method parameter tables

- Under **Parameters**, use **Library defaults** to show what the named library API uses when an argument is omitted. Note the version when it affects the defaults. Write plain -- (two hyphens, no backticks) in the **Library default** column for required arguments with no default. Use `None` only when it is an actual API value.
- Add a **User defaults** column only if the table has a useful starting value or combination. Label settings that go together and state any conditions. In that column, write plain -- for required arguments or when no override is recommended because the choice depends on the task or the library default is sufficient.
- Use **Common parameters** when there is useful advice on when to change settings. Keep search strategy, parameter interactions, and validation in **Tuning**.

## Mathematical notation

Apply these conventions to math authored or adapted for knowledge notes. Preserve mathematical meaning, assumptions, and actual object shapes. Normalize source notation in explanations and adapted equations. Preserve original symbols only in explicitly identified verbatim quotations, with a notation mapping when needed. Do not rename code identifiers to match mathematical symbols.

### Syntax and relations

- Use Typst for all inline and display math, not LaTeX. Use the existing Typst Mate and Physica setup; do not change plugin settings as part of notation-only edits.
- Prefer display math for standalone formulas. Put separate formulas on separate lines with explicit Typst line breaks when they share a display block. Keep short symbols, shapes, and local conditions inline.
- Use Physica's `vb`, `grad`, `dv`, and `pdv` for bold objects, gradients, total derivatives, and partial derivatives.
- Use `^T` exclusively for transpose. Do not use it for a power whose exponent is the terminal index `T`; use another locally defined exponent symbol.
- Use `:=` for definitions, `<-` for assignments, and `=` for mathematical equality, not assignment.
- Use the built-in `parallel` symbol for concatenation. It may also mean a parallel relation; distinguish the meanings by local context. Do not introduce a concatenation helper.
- Use square brackets for explicit vectors and matrices. Vectors are column vectors by default. No particular Typst constructor syntax is required.

### Values and functions

| **Object**            | **Convention**                                                                                                     | **Typst examples**     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------- |
| Scalar                | Plain lowercase Latin or Greek letter                                                                              | `a`, `alpha`           |
| Vector                | Lowercase Latin or Greek letter styled with `vb`                                                                   | `vb(x)`, `vb(alpha)`   |
| Matrix or tensor      | Uppercase Latin or Greek letter styled with `vb`                                                                   | `vb(W)`, `vb(Theta)`   |
| Ones vector or matrix | `0` or `1` styled with `vb`; shape must be explicitly declared                                                     | `vb(0)`, `vb(1)`       |
| Function              | Plain lowercase single-letter name by default, regardless of return type; descriptive names follow the rules below | `f(vb(x))`, `sigma(x)` |

- The closed list of uppercase scalar exceptions is `C` for SVM regularization, `H` for height, `W` for width, `T` for the final time/token index, and `L` for the final network layer. Use `H` also for Shannon entropy and cross-entropy, distinguished by their inputs: `H(vb(p))` and `H(vb(p), vb(q))`. These functions are exceptions to lowercase function naming. Other scalar counts and dimensions use lowercase symbols.
- Use plain uppercase `P` rather than `p` for probability-function notation, including event probabilities, probability masses, and continuous probability densities, such as `P(y)`, `P(hat(y) = y)`, and `P(y | x)`. This is an exception to lowercase function naming. Distinguish probabilities from densities by context, not letter case.
- Style probability values named `p` with `vb`, including scalar values: `vb(p)`, `vb(p)_i`, and `vb(p)_c`. No explicit parent-vector declaration is required. This is a styling exception, not a change to the value's shape. Other symbols and non-probability uses of `p` follow the standard object conventions.
- Use blackboard-bold `EE` for expectation, such as `EE[x]` and `EE[vb(x)]`.
- A matrix or tensor may use a lowercase Greek letter when its uppercase form is visually ambiguous with a Latin letter, such as `vb(alpha)` instead of `vb(Alpha)`.
- Use `vb(Theta)` for model parameters, treating the parameter symbol as a matrix/tensor symbol for naming purposes. This convention does not assert that heterogeneous parameters form one rectangular matrix; describe actual shapes accurately.
- When indexing a vector, matrix, or tensor, retain the base object's letter case and `vb` styling even if the result is a scalar: `vb(v)_i` is a scalar entry of `vb(v)`, and `vb(A)_(i,j)` is a scalar entry of `vb(A)`. Do not rewrite these as `v_i` or `a_(i,j)`. Define sample, feature, and other index meanings locally, including whether an index selects a scalar component or a whole vector, matrix, or tensor.
- Keep indices and labels outside type styling: use `vb(x)_i`, not `vb(x_i)`, and `cal(D)_"train"`, not `cal(D_"train")`.
- Do not globally reserve overloaded symbols such as `sigma`. Define meanings in each scope. When meanings coexist and styling does not distinguish them, use suffixes or different symbols.
- Batch orientation, index origins, and other unspecified shape or indexing conventions remain local to each note; state them when relevant.

For example, `$vb(y) := f(vb(x))$` uses a plain function name even though its output is a vector. The special loss notation below remains an exception to plain scalar and function styling.

### Multi-letter names and suffixes

- Quote displayed multi-letter value and function names: `$"Accuracy"$`, `$"Softmax"(vb(x))$`, and `$"Sigmoid"(x)$`. Prefer single-letter symbols when practical.
- Capitalize the first word of ordinary descriptive names, using sentence case: `"Learning rate"`. Preserve established spellings such as `"ReLU"`, `"MSE"`, and `"IoU"`.
- Keep ordinary non-ML mathematical function names lowercase, such as max, min, argmax, argmin, exp, log, sin, and cos. Use unquoted Typst built-ins where available; use `op("argmax")` for an operator that is not predefined. ML-specific functions such as Softmax and Sigmoid are not lowercase exceptions.
- This quoting rule concerns displayed names, not source tokens for individual Greek symbols or Typst/Physica commands. Keep `alpha`, `Theta`, `EE`, `vb`, `cal`, `grad`, `dv`, `pdv`, `abs`, and `norm` as syntax, not quoted names.
- Retain object styling for descriptive value names, such as `vb("Embedding")` and `cal("Training set")`. Define the object's type explicitly when a long name no longer distinguishes vector and matrix case. Function names remain plain.
- Descriptive suffixes are lowercase and quoted, such as `x_"train"` and `cal(D)_"test"`. Ordinary mathematical indices such as `i` and `j` remain unquoted.

### Loss and collections

- Use `cal(L)` for loss values and loss functions, not plain `L` or `J`. Use descriptive suffixes to distinguish loss variants when needed, such as `cal(L)_"train"`.
- Use `cal` for named collections, including datasets, batches, sets, and sequences, such as `cal(D)` and `cal(B)`. Vector, matrix, and tensor representations retain their `vb` styling.
- Conventional number domains such as `RR`, `NN`, and `ZZ` retain their standard blackboard-bold notation rather than using `cal`.
- For example, a dataset with scalar targets can be defined as `$cal(D) := ((vb(x)_i, y_i))_(i=1)^n$`, with `$abs(cal(D)) = n$`.

### Absolute value, size, and norm

Use `abs(...)` and `norm(...)`, not manually written `|...|` or `||...||` delimiters. Their mathematical meanings depend on the operand:

| **Notation**                                                     | **Meaning**                                                                      |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `abs(a)` for a scalar                                            | Absolute value                                                                   |
| `abs(vb(x))`, `abs(vb(W))`, or a higher-rank tensor inside `abs` | Total number of scalar elements (`numel`), not a norm or componentwise magnitude |
| `abs(cal(D))` for a collection                                   | Number of elements in that collection, such as examples in a dataset             |
| `norm(vb(x))` for a vector                                       | Euclidean norm by default                                                        |
| `norm(vb(W))` for a matrix or tensor                             | Frobenius norm by default                                                        |

Specify any nondefault norm explicitly. Do not use `abs` of a matrix for its determinant or elementwise absolute values. These are mathematical notation conventions; the Typst helpers render expressions rather than compute their values.
