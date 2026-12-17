---
name: draft-pr-review
description: Turns review findings from a local or agent-assisted code review into a pending GitHub pull request review that the reviewer edits and submits. Use when findings should go onto a PR as inline review comments, or when creating, changing, recreating or checking a pending (unsubmitted) review on the reviewer's behalf. Do not use for submitting, approving, or posting comments that are published immediately.
---

# Draft a Pending PR Review

Deliver review findings as a **pending** GitHub review: inline comments on the right diff lines plus a summary. Only the reviewer can see a pending review. They edit and submit it themselves; the agent never submits. Every review summary and inline comment starts with `_AI-drafted (<agent name>), reviewed by me._` followed by a blank line.

Creating, changing or deleting a pending review writes to GitHub under the reviewer's account. Do it only after the reviewer's explicit go-ahead for that PR. All commands run on the host, where `gh` is authenticated as the reviewer.

Invoking this skill authorizes local drafting and read-only GitHub checks. Show the exact comments and summary locally, including attribution, and wait for explicit approval before creating or changing a GitHub pending review. Never submit the review.

## The review draft

Build this JSON, save it locally (e.g. `/tmp/<repo>-pr<N>-review/pending_review.json`), validate it, then send it.

```json
{
  "commit_id": "<PR head SHA>",
  "body": "_AI-drafted (<agent name>), reviewed by me._\n\n<short verdict>. <whether anything was run, e.g. 'Everything below comes from reading the code at `abc1234`; nothing was run.'>\n\n<index of the inline comments, most important first>\n\n<points that have no line in the diff>",
  "comments": [
    {"path": "pkg/builder.py", "line": 339, "side": "RIGHT",
     "body": "_AI-drafted (<agent name>), reviewed by me._\n\n**Design: <title>**\n\n<what the code does now and why it matters, in one or two sentences>\n\n<the change you ask for, or a question when the author should decide>"},
    {"path": "pkg/builder.py", "start_line": 304, "line": 331, "start_side": "RIGHT", "side": "RIGHT",
     "body": "_AI-drafted (<agent name>), reviewed by me._\n\n**Design: <title>**\n\n..."},
    {"path": "tests/test_replay.py", "line": 253, "side": "LEFT",
     "body": "_AI-drafted (<agent name>), reviewed by me._\n\n**Question: <about deleted code>**\n\n..."}
  ]
}
```

- No `event` key: that is what makes the review PENDING. A valid `event` submits the review immediately; invalid values are rejected.
- Replace `<agent name>` with the drafting agent’s name. Preserve the attribution when adding or editing comments.
- Refer to code by its name (class, function, method, variable), with file:line when the reader would not find it quickly.
- Write each comment so the author, or an agent working for them, can act on it, in about 60 to 90 words: what the code does now and why that matters, then the change you ask for. Give one option, or ask a question when the author should decide. Leave out evidence the reader can check in the code, such as restated docstrings or which test fails, and keep it in the local review folder in case the author disagrees. Shorten by cutting evidence and side points, never by replacing what happens with a label. A label is a phrase that only makes sense to someone who knows Lab's or the PR's internals, such as "aren't on the authoring stage". Write out what it means here instead: which objects exist or change, which call does it, and under which condition, for example "Lab writes USD prims for `env_1` and up only when Kit runs". When the code handles several cases, say what it does in each. Put lists of items in bullets.
- `side: RIGHT` takes new-file line numbers of added or context lines; `side: LEFT` takes old-file line numbers of deleted lines. A range must stay inside one hunk. Points without a diff line go in the summary.
- Label each comment **Design**, **Question** or **Suggestion**, and order them that way. Don't call a comment blocking or non-blocking; the reviewer decides that when submitting the review.

## Steps

1. Account: `gh api user --jq .login` must be the reviewer's own account; pending reviews are only visible to their author.
2. Head SHA: `gh api repos/OWNER/REPO/pulls/N --jq .head.sha` → `commit_id`. Check each line reference in the findings with `git show <sha>:<path>`.
3. Existing pending review (GitHub allows one per user per PR): `gh api repos/OWNER/REPO/pulls/N/reviews --paginate --jq '.[] | select(.state=="PENDING") | .id'`. If one exists, use the reviewer’s instructions about adding comments; ask only if that choice is unresolved (see "Adding to an existing pending review").
4. Existing discussion: read the review summaries, inline threads (`.../pulls/N/comments`) and top-level comments (`.../issues/N/comments`). If someone already raised a point, even partly, tell the reviewer and wait for their answer before posting.
5. Validate: `python3 -I skills/developer/draft-pr-review/scripts/validate_pending_review.py OWNER/REPO N pending_review.json`. Fix everything it reports.
6. Recheck the head SHA immediately before writing. If it changed, refresh the findings and validate again. Create: `gh api repos/OWNER/REPO/pulls/N/reviews --method POST --input pending_review.json > response.json`, then read `response.json`. Expect `"state": "PENDING"`.
7. Confirm anchors: `gh api repos/OWNER/REPO/pulls/N/reviews/ID/comments --jq '.[] | "\(.path): \(.diff_hunk | split("\n") | last)"'`. For pending comments `line` is null; the last `diff_hunk` line is the anchored line.
8. Hand over `https://github.com/OWNER/REPO/pull/N/files`. The reviewer reads and edits every comment before submission, which makes "reviewed by me" true, then uses "Finish your review" → Comment, Request changes or Approve.

## Adding to an existing pending review

A second POST to `.../reviews` fails while a pending review exists. Add threads to it with GraphQL instead:

1. Get the review: `gh api repos/OWNER/REPO/pulls/N/reviews --paginate --jq '.[] | select(.state=="PENDING") | {id, node_id, commit_id}'`. Its `commit_id` must be the PR head; if not, ask the reviewer.
2. Read its comments (`.../reviews/ID/comments`) so the new ones don't repeat what the reviewer already wrote.
3. Validate a review draft with `commit_id` and `comments` only (no `body`), as in step 5.
4. Recheck the review state and PR head before each write; stop if either changed. Add each comment:

   ```bash
   gh api graphql -f query='mutation($review: ID!, $path: String!, $line: Int!, $body: String!) {
     addPullRequestReviewThread(input: {pullRequestReviewId: $review, path: $path, line: $line, side: RIGHT, body: $body}) {
       thread { comments(first: 1) { nodes { databaseId } } } } }' \
     -f review=<node_id> -f path=pkg/builder.py -F line=339 -F body=@comment.md
   ```

   Use `side: LEFT` for deleted lines, and add `startLine` and `startSide` for a range.
5. After writing, confirm the review is still PENDING and the anchors are right, as in step 7.

## Changing an existing pending review

1. Confirm the review is still PENDING before each write; stop if it was submitted or discarded. Fetch the current review and its comments and compare them with the saved review draft. If they differ, the reviewer edited them in the UI: ask before overwriting anything.
2. Summary: `gh api repos/OWNER/REPO/pulls/N/reviews/ID --method PUT --input body.json` with `{"body": "_AI-drafted (<agent name>), reviewed by me._\n\n..."}`. This works while the review is pending.
3. Inline comments: the REST endpoints for single comments (`GET`/`PATCH repos/OWNER/REPO/pulls/comments/CID`) return 404 for pending comments. Take the comment's `node_id` from `.../reviews/ID/comments` and update it with GraphQL, building the new body from the current GitHub text so UI edits survive:

   ```bash
   gh api graphql -f query='mutation($comment: ID!, $body: String!) {
     updatePullRequestReviewComment(input: {pullRequestReviewCommentId: $comment, body: $body}) {
       pullRequestReviewComment { state } } }' \
     -f comment=<node_id> -F body=@comment.md
   ```

4. Whenever a pending review returns 404, the reviewer most likely discarded it in the UI. Treat that as deliberate and don't recreate it without asking.

## Common mistakes

| Mistake | Result |
|---|---|
| Review draft contains `event` | Review is published immediately |
| Anchor outside a diff hunk | POST fails with 422 |
| `commit_id` is not the head | Comments land on outdated lines |
| `--jq` on a failing call | jq error hides the API's 404/422; look at the raw response first |
| REST `.../pulls/comments/CID` on a pending comment | 404; read it from `.../reviews/ID/comments` and edit it with GraphQL |
| Copying review text from a rendered chat or terminal | Markdown is lost; copy from the raw `.md` file instead |

## Validation

Run the host-only regression tests with:

```bash
python3 -m unittest discover -s skills/developer/draft-pr-review/scripts -p 'test_*.py'
```

Validation is read-only and cannot lock the PR head or review state. Recheck both before writing. If a write fails or its response is lost, fetch the current review before retrying so comments are not duplicated.
