# Old tests, not run

Nothing in this folder is run or loaded. The current tests are the YAML files one folder up.

| file | what it tests | why it does not run | what must be true first |
|---|---|---|---|
| `vm.yaml` | address translation (24 ids) | the hardware is in the tree, but the build refuses it (`SM_SRAM_NO_VM`): the L1 sits in the core, before the translation | addresses are translated before the L1 lookup |
| `dxa.yaml` | a multicast copy at 32 threads per warp (1 id) | it needs a whole cluster on one core, which the GPU no longer allows | it is rewritten for a cluster spread over cores |
| `cache.yaml` | three SMs on two instruction caches (1 id) | the number of SMs is a power of two by decision, others are refused (`NOC_XBAR_LANES`) | other SM counts are allowed again |

A test whose hardware has been deleted does not belong here: delete it, the git history keeps it.
