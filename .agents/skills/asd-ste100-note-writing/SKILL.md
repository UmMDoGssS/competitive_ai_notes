---
name: asd-ste100-note-writing
description: "Use when writing or revising note contents in this Obsidian knowledge base. Applies ASD-STE100-inspired technical English to Method, Problem, Technique, and Theory notes. Not for general chat, agent configuration, or code-only changes."
---

# ASD-STE100 Note Writing

Write clear, concise, and technically accurate **note contents** for study, practice, and competitions.
Use this skill for explanations, definitions, procedures, examples, and other prose within knowledge notes.
It also applies to explanatory comments inside a note's code examples, but not to code implementation outside notes.

This skill adapts ASD-STE100 Simplified Technical English (STE) to AI notes.
It does not establish formal STE compliance. The official standard and controlled dictionary are not bundled with this skill.

## Scope and precedence

- Obey the user's instructions and [AGENTS.md](../../../AGENTS.md). Use the selected [annotated template](../../templates/) for the note's structure.
- Preserve required headings, numbering, and type tags. This skill controls wording, not the template's structure.
- Preserve mathematical meaning, assumptions, conditions, and uncertainty. Do not simplify a statement into a stronger or different claim.
- Keep established AI terminology. Do not replace a precise technical term merely because it is long or uncommon.
- Preserve equations, code behavior, identifiers, paths, links, citations, and quoted text. Apply language edits to the surrounding prose.
- Do not apply this skill to general chat, agent configuration, or unrelated documentation and code changes.

## Workflow

1. Identify the note's type and purpose. Before creating or restructuring a note, read its annotated template.
2. Identify the facts, notation, technical terms, and source material that the note must preserve.
3. Draft the content with the rules below. Separate explanations from steps that the reader must perform.
4. Read the relevant section of the [detailed writing rules](references/writing-rules.md) when a rule needs clarification.
5. Review the content with the checklist below. Correct unclear wording without changing technical meaning or adding unsupported facts.

## Core writing rules

### Words and terminology

- Use plain, precise words. Remove filler, slang, unnecessary jargon, and decorative synonyms.
- Use one term for each concept. Reuse that term throughout the note.
- Define unfamiliar technical terms and abbreviations at first use. Keep established names and identifiers intact.
- Break ambiguous noun stacks into phrases. Keep an established technical name intact, even when it exceeds three words.
- Use American English spelling unless the user specifies otherwise. Do not change spelling inside quotations or identifiers.

### Sentences and paragraphs

- Prefer active voice and simple tenses. State who or what performs an action when that information matters.
- Write complete prose sentences. Keep the subject, verb, and necessary articles. Do not use contractions to shorten prose.
- Aim for at most 20 words per instruction sentence and 25 words per descriptive sentence.
- Split long sentences instead of removing necessary conditions or technical detail.
- Give each sentence one main idea. Make logical relations and pronoun references explicit.
- Start each paragraph with its main point. Keep one topic per paragraph and at most six sentences.
- Use lists for multiple items or steps. Avoid semicolons in prose. Preserve punctuation that belongs to code or mathematics.
- Keep headings, labels, and table cells concise. They do not need to become full sentences.

### Explanations

- Introduce the concept, its purpose, and then its details. Define notation before the reader needs it.
- State concrete behavior, assumptions, and limitations. Distinguish observed results from expected benefits or hypotheses.
- Do not invent measurements, citations, examples presented as evidence, or causal explanations to make prose sound more specific.
- Preserve distinctions such as necessary versus sufficient conditions, correlation versus causation, and uncorrelated versus independent variables.

### Procedures and cautions

- Use numbered steps when order matters. Start each instruction with a direct command, after any required condition.
- Give each sequential action its own step. Combine actions only when they must occur at the same time.
- State a condition before its action: "If the classes are imbalanced, use a stratified split."
- Keep required settings, limits, and expected results in the relevant step, not in an optional aside.
- State a risk and its consequence before the risky action. Use **WARNING** for harm to people and **CAUTION** for damage to equipment or data.

In STE, a "note" means an informational aside such as `NOTE:`, not an entire Obsidian note.
An Obsidian note can contain both explanations and instructions. An informational aside must not hide a required step.

## Examples

**Description**

- Before: "The training split is used by the scaler to compute the mean and variance."
- After: "The scaler computes the mean and variance from the training split."

**Procedure**

Before: "Fit the scaler on the training split and then use that scaler to transform both the training and validation splits."

After:

1. Fit the scaler on the training split.
2. Use the fitted scaler to transform both the training and validation splits.

## Review checklist

- [ ] The note follows its template and retains the correct type tag.
- [ ] Technical claims, notation, assumptions, and uncertainty remain accurate.
- [ ] Terms are consistent, and unfamiliar abbreviations have definitions.
- [ ] Sentences are short, complete, and unambiguous.
- [ ] Each paragraph has one topic, with its main point first.
- [ ] Procedure steps state the order, conditions, settings, and required checks clearly.
- [ ] Optional asides do not contain required actions or hidden limits.
- [ ] Code, equations, quotations, links, and citations remain intact.
- [ ] The content contains no invented evidence or claim of verified STE compliance.
