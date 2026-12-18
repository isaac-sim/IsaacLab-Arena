---
name: review-design-for-simplicity
description: Use when reviewing a pull request, design doc, or proposal for its design rather than for bugs, especially when it adds new concepts, configuration options, wrappers, modes, or abstractions, or when someone asks whether a change is overcomplicated, needed now, consistent with earlier refactors, or in scope.
---

# Review Design for Simplicity

## Overview

A design review asks what a change can leave out, not only what it misses. Start from the problem, find the smallest version that solves it with what the codebase already has, and treat everything beyond that as something that needs a concrete user today.

Not for bug hunting or style review; use a code-review skill for those.

## Review steps

1. **Problem.** State the problem in one sentence. List the use cases the author actually names, quoting them.
2. **Existing pieces.** Read the code the change touches. For each need, find what already covers it, first in Arena, then in the libraries Arena builds on: Isaac Lab at the commit `submodules/IsaacLab` pins (search its `mdp` functions, configs and utilities for one that does the same job), Isaac Sim, and Hydra. Write down each need with the Arena piece and the upstream piece that cover it, or "none" once you have searched. If the submodule is not checked out, read Isaac Lab on GitHub at the pinned commit.
3. **Minimal version.** Write the smallest change that solves the named use cases with those pieces. Walk each named use case through it, including what happens when a condition holds for many steps or repeats. If the minimal version gives a wrong or useless result for a named use case, that is a finding.
4. **Each addition beyond it.** For every concept, option, class, method, or mode beyond the minimal version, look for a current consumer outside tests, docs, and examples (`git grep`). Without one, it is a follow-up candidate. Quote the author's own "may need", "later", or "we haven't figured out" wording. Adding later is additive; removing after release breaks users.
5. **What forces each layer.** For each new wrapper, nested object, or extra state, name the one feature that requires it.
6. **Core scope.** Only when the change touches the shared core package but serves one extension module. For each new core symbol (class, function, method, attribute, enum, protocol member):
   - **Callers:** `git grep` at the pinned head, outside tests. All callers in one module makes it a candidate to move there.
   - **Existing source:** can that module read or compute the same facts from what it already receives (runtime managers, config objects, query or measurement APIs, existing hooks)?
   - **Drift:** does it restate something config or runtime state already defines? Check whether it already disagrees for a default configuration.
   - **Other core users:** does a new base-class or protocol method fail for most existing implementations, rely on an attribute one subclass has, or change the signature of an existing generic class?
   - **Precedent:** where do other extension modules keep similar helpers? Does core already hold similar metadata in the same place?

   Keep the change in core when it fixes a core defect, follows an established core pattern and plausibly serves more than one module, or the module cannot get the information otherwise. A core-scope finding is titled by its defect: drift, breakage of other implementations, or a changed generic API. Symbols whose only issue is where they live stay in the table, and the finding mentions that core stays unchanged as a consequence.
7. **Past decisions.** Run `git log --oneline -- <touched paths>` and read the descriptions of recent refactor PRs there (`gh pr view <n>`). Write down what each removed or established, for example one place that updates state, no nested managers, state owned by one class. Check the change against each item.
8. **Scope.** List the separate features in the change and split them: this PR is the minimal version, follow-ups are the rest, each tied to the use case that would justify it.
9. **Expressiveness.** One term per concept, no clash with existing terms, the common case is the shortest to write, defaults match similar APIs in the codebase.
10. **Docs and tests.** Docs open with what a user can do and show the common case. Tests check behavior, not internal structure such as constructor counts or private attributes.
11. **Verify.** Re-check every claim against the code at a pinned commit. Read existing review comments, including bots, so you neither repeat nor contradict them without saying so. Then argue against each finding before you keep it:
    - Look for where the PR already handles or acknowledges it: the description, its own docs and docstrings, the author's replies, and the author's stacked or follow-up PRs.
    - Name what the finding costs and when: the case that breaks, or the code and concepts that could go. Word the finding no stronger than that. When the cost appears only after a later event, such as a rebase or a library update, name that event.
    - If the PR already covers the problem, report only the part that is still missing, or drop the finding. If you can name no cost, drop it.
    - Ask a Question only about a decision the PR leaves open. If the description, docs or docstrings already state the choice, report only what still contradicts it, such as stale docs.

## Output

The review has these parts, in this order:

1. **Verdict:** one sentence.
2. **Minimal version:** two to four lines.
3. **Core scope:** only when step 6 applies. One row per new core symbol: callers outside tests, existing source of the same facts, drift (yes/no with the example), verdict (keep in core, move to the module, or derive in the module). Below the table, one **Precedent** line: where other extension modules keep similar helpers, and which similar metadata core already holds.
4. **Findings:** at most six, the ones that most change the design first. Each has a label (Design, Question, or Suggestion), `file:line` at the pinned commit, what the code does now, why it matters, and a concrete suggestion, in about 100 words plus an optional short code block.
5. **Nits:** one short list.
6. **Possible follow-ups:** capabilities that no named use case needs yet, one line each.

Write plain, short sentences. Name classes and functions. Link files to the pinned commit.

To post the findings as a pending PR review, use [draft-pr-review](../draft-pr-review/SKILL.md).

## Common mistakes

| Mistake | Instead |
|---|---|
| Taking the proposed feature set as given | Start from the problem and the minimal version |
| Looking for existing pieces only in Arena | Search Isaac Lab at the pinned commit too. Arena code that repeats an Isaac Lab function or config is a finding, or a follow-up when Isaac Lab needs a change first |
| Turning every gap into a suggested feature | Put it under Possible follow-ups, one line |
| Filing wrong behavior for a named use case as a follow-up | It is a finding |
| Running `git log` without using it | A change that undoes a past decision is a finding that links the PR |
| Fifteen findings of equal weight | Six ranked findings plus a nit list |
| Wording a finding by how sure you are that its facts are true | Check where the PR already covers it, then word it by the cost it names |
| Praising reuse that adds a layer | Name the feature that forces the layer |
| Objecting that something is "in core" | Check precedent, then report the drift or breakage it causes |
| One finding lumping all core changes together | One Core scope row per symbol, each with a verdict |

## References

- [Evaluation scenarios](evaluations.md)
