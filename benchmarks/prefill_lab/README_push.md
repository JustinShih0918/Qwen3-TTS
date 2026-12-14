# Pushing exp/prefill-ttfa (cloud sessions have no push permission)

```bash
cd <repo>
git fetch origin exp/arch-opportunities            # cc15340 must be there first (queue item (b))
git fetch <path>/prefill_ttfa/prefill-ttfa.bundle exp/prefill-ttfa:exp/prefill-ttfa
git push -u origin exp/prefill-ttfa                # never merge into main / cp-opt
```

The bundle's prerequisite is `cc15340`. If git says the prerequisite is missing, fetch `exp/arch-opportunities` (or its bundle in
`/mnt/project-files/arch_lab/arch_lab.bundle`) first. Then `cd benchmarks/prefill_lab && ./run_all.sh` (GPU job, ~20–30 min).
