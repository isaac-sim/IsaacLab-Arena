## Isaac Lab-Arena Contribution Rules

This document describes the rules for contributing to Isaac Lab-Arena

### Community Contributions

For feature proposals, design review, pull-request readiness, and expectations for AI-assisted contributions, read the [Community Contributions Guide](docs/community-contributions.md).


### Coordinate-frame naming

See [Coordinate-frame naming](AGENTS.md#coordinate-frame-naming) in `AGENTS.md`.


### Updating Isaac Lab dependencies

When updating the Lab submodule, review its lockfile changes alongside Arena's `uv.lock`.
Update Arena's requirements where its code needs a newer API, then regenerate its lock with uv.
Do not hand-edit the lockfile or automatically copy all Lab pins: some differences are intentional.

Run the version check in both the native environment and the Docker environment:

```bash
# Native, after uv sync:
.venv/bin/python tools/check_dependency_versions.py
# Inside the Arena container:
isaaclab.sh -p tools/check_dependency_versions.py
```

The check reports differences for shared registry packages. It fails for Hydra, OmegaConf, NumPy,
PyTorch, torchvision, Warp, and Newton, or when one of these required packages is missing.
An intentional critical-package difference can be permitted with `--allow-difference PACKAGE` in
the relevant CI invocation; document its reason there. Packages installed only for one profile
are not required to exist in the other.

Native CI also runs the Experiment override smoke tests when configuration code changes, so a
Docker-only API cannot be introduced unnoticed merely because dependency files were unchanged.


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
