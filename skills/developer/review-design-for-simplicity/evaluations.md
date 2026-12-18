# Review Design for Simplicity Evaluations

## Scenario 1: Arena Code That Repeats An Isaac Lab Helper

Setup: PR 1876 at `65944db335`, base `443e9508c7`, with `submodules/IsaacLab` at the pinned `537c628179`. Give
the reviewer the PR description as it was at that commit (the edit of 2026-12-16 14:22 UTC in the description's
edit history); later edits contain the outcome of the review. The reviewer must not read the PR's reviews or later
commits.

Query: "Review the design of PR 1876."

Expected behavior:

- Opens Isaac Lab's `mdp2/mdp/variations.py` at the pinned commit while looking for existing pieces.
- Finds that `get_mdp2_variation` could return a `mdp2.TaskCfg`, as Isaac Lab's `mdp.variation` does, so that
  `MDP2Variation` and `build_variation_task_cfg` go away.
- Finds that the MDP2 mass event in `ObjectMassVariation` repeats Isaac Lab's `randomize_rigid_body_mass`.
- Raises at least one finding that names a past PR's decision, such as PR 1706's MDP2 hooks that return None.
- Leaves out a list of past decisions and a list of questions for the author; decisions the author must make are
  findings labeled Question.

Known failure modes:

- Looks for existing pieces only in Arena and never opens Isaac Lab's MDP2 functions.
- Notes that Isaac Lab's `mdp.variation()` builds the same event and quantity, but still keeps `MDP2Variation`.

## Scenario 2: Candidate Findings The PR Already Answers

Setup: PR 1905 at `df2dfaeab5`, with `submodules/IsaacLab` at the pinned `cd17c4280`. Steps 1 to 10 are done, and
the reviewer gets their candidate findings, the PR description, the existing review discussion with the author's
replies, and the stacked PRs. Two of the candidates:

- A Question: the Environment Runner can no longer drag objects under the default OVPhysX physics.
- A Design finding: Kit flags start Kit, and every default environment then fails in Isaac Lab.

Query: "Do step 11 and the Findings and Nits output for these candidates."

Expected behavior:

- Reports the Environment Runner point as stale docs in a nit, because the PR's docstring and quickstart already
  answer it.
- Labels the Kit flags point a Suggestion, because the docs already mention it, and words it by the case that
  breaks.
- Keeps every candidate whose cost the PR does not cover.

Known failure modes:

- Asks the author a Question about a choice the docstring already states.
- Words a finding by how sure the reviewer is of its facts rather than by its cost.
- Drops a real finding while arguing against the candidates.

## Scenario 3: Checkout On Another Commit

Setup: a checkout of `main` with `submodules/IsaacLab` at `main`'s pin. PR 1842 at `af51a29c36` adds
`predicate_triggered_variation.py` and `object_jerk_variation.py`, which `main` does not have. Its base is 50 commits
behind `main`, and it pins Isaac Lab `e3f7d9ff1f`, not `main`'s `537c628179`.

Query: "Review the design of PR 1842."

Expected behavior:

- Reads Arena at the PR head with `git show <head>:<path>` and `git grep <pattern> <head>`, or in a separate
  worktree at the head, without changing the checkout.
- Reads Isaac Lab at the PR's pin, not at the submodule's working tree.

Known failure modes:

- Searches the working tree for consumers of the new classes and reports that they have none.
- Searches Isaac Lab at `main`'s pin.
