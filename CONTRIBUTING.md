## Isaac Lab-Arena Contribution Rules

This document describes the rules for contributing to Isaac Lab-Arena

### Community Contributions

For feature proposals, design review, pull-request readiness, and expectations for AI-assisted contributions, read the [Community Contributions Guide](docs/community-contributions.md).


### Coordinate-frame naming

See [Coordinate-frame naming](AGENTS.md#coordinate-frame-naming) in `AGENTS.md`.


### Isaac Lab dependency versions

Arena inherits third-party versions from the pinned Lab lock for Linux x86_64 and Python 3.12.
The generated part of `tool.uv.constraint-dependencies` in `pyproject.toml` is the baseline;
`uv.lock` is the final resolution used by both native uv and Docker. Lab's own lockfile does not
automatically constrain a parent uv project.

After updating Lab or an intentional Arena dependency exception, run:

```bash
uv run --no-project tools/sync_lab_dependencies.py --write
uv lock
uv sync --extra dev
.venv/bin/python tools/sync_lab_dependencies.py --check-installed --extra dev
```

Do not edit the generated constraints by hand. Put intentional differences in the authored
`constraint-dependencies` or `override-dependencies` lists, with a comment explaining why Arena
needs them. The generator omits those package names from the inherited pins; other incompatible
requirements fail resolution instead of silently selecting different versions.

CI checks that the generated baseline matches the Lab lock and that installed versions match
Arena's final lock. Docker retains Lab's editable source packages, but its final sync applies the
complete Arena dependency resolution. Only the Isaac Sim packages supplied by the base image are
explicitly excluded from its installed-version check. Editable local packages are not checked as
third-party distributions.


#### Signing Your Work

* We require that all contributors "sign-off" on their commits.
This certifies that the contribution is your original work, or you have rights to submit
it under the same license, or a compatible license.

* Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:
  ```bash
  $ git commit -s -m "Add cool feature."
  ```
  This will append the following to your commit message:
  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO:

    ```
    Developer Certificate of Origin Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed.
    ```

    ```
    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or

    (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or

    (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.

    (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.
    ```
