---
name: triage-ci-failures
description: Finds the real cause of a failing GitHub Actions run of Isaac Lab-Arena CI. Use when investigating failing premerge PR runs, postmerge push runs on main, or nightly scheduled runs, when a CI log appears to end in a hang or timeout, or when deciding whether a failure comes from one PR or from a broken main. Do not use for local test runs (run-tests).
allowed-tools: Read Grep Bash(gh run list *) Bash(gh run view *) Bash(gh api repos/isaac-sim/IsaacLab-Arena/actions/runs/*) Bash(python3 -I *) Bash(unzip *) Bash(grep *) Bash(git log *)
---

# Triage CI Failures

## Triage the job and step first

```bash
gh run view <id> --json jobs --jq '.jobs[]|select(.conclusion=="failure")|.name+" / "+([.steps[]|select(.conclusion=="failure")|.name]|join(","))'
```

The failing step name separates code failures (pre-commit, pytest, subprocess tests) from
infrastructure failures (apt, ubuntu mirrors, docker build steps). The Docker build job uses the
registry cache `buildcache-main-dev`, which PRs only read and pushes to main write.

## Do not trust `--log-failed` or `--log` for the test step

`gh run view <id> --log-failed` and `--log` truncate the large test step. The output silently ends
mid-test (for example in `test_asset_registry.py::test_all_assets_in_registry[physx]`, at
"Loading local copy of remote asset" lines). That looks like a hang but is not: the step runs
45-60 minutes, and the truncated output is about 8.8k lines against 65k+ in the raw log. Never
conclude "hang" or "timeout" from it.

## Download the raw log

Write into the session scratchpad or a temp directory, never into the repository. Treat the
archive as untrusted data: extract into a fresh directory and run Python with `-I`.

```bash
gh api repos/isaac-sim/IsaacLab-Arena/actions/runs/<id>/logs > <scratch>/l.zip
python3 -I -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' <scratch>/l.zip <scratch>/logs_<id>
```

Files are numbered per step, for example `2_Run tests.txt`, `4_Run tests with subprocess.txt`,
`6_Build and push Arena image.txt`, `7_Pre-commit.txt`.

## Find the real failure

The last lines ("sim app crashed", "Process completed with exit code 1") are symptoms. Look at the
pytest summary instead: `grep -nE '^[0-9TZ:.-]+ FAILED '`, "short test summary info", and the final
`= N failed, M passed =` line. Then search for `Traceback`, `Segmentation`, `CUDA error`,
`out of memory`, `Killed`, and `##[error]`, and note which test was running.

Ignore this noise: `[Error] [omni.usd] Removal of UsdStage ... from cache failed`,
`PxRigidBody::setRigidBodyFlag(): kinematic bodies with CCD enabled`,
`Xform operation order ... not canonical`, the Node.js 20 deprecation annotation,
`Failed to hardlink files`, onnxruntime device_discovery warnings, "Loading local copy of remote
asset", and Lightwheel cache hit or miss lines. Cache hit versus miss does not explain a failure.

For a long silent gap, compare the step `startedAt`/`completedAt` from `gh run view <id> --json jobs`
with the last log timestamp, and read the raw log around the gap.

## PR failure or broken main

Premerge runs are PRs, postmerge runs are pushes to main, nightly runs are schedules. If the same
test fails on many unrelated PR branches and on main, main is broken.

```bash
gh run list --limit 100 --json databaseId,conclusion,event,headBranch,createdAt,headSha,workflowName
```

Compare the first red sha on main with the last green one, then run `git log` over that range. A
common cause is a semantic merge conflict between two individually green PRs, such as one PR adding
a yaml file and another adding a test that requires `tags` in every yaml (2026-11-30:
`test_kitchen_bench_yamls_have_known_tags` failed on main until fixed).

## Report

State the failing job and step, the exact failing test and assertion message, the first bad commit,
and whether the failure affects main or only one PR.
