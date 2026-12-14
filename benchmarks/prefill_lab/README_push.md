# Using exp/prefill-ttfa (cloud sessions have no push permission; the branch may live only on the local machine)

```bash
cd <repo>
# cc15340 (exp/arch-opportunities) must exist locally: it is the bundle's prerequisite
git fetch <path>/prefill_ttfa/prefill-ttfa.bundle exp/prefill-ttfa:exp/prefill-ttfa -f
git checkout exp/prefill-ttfa        # never merge into main / cp-opt
cd benchmarks/prefill_lab && ./run_all.sh        # GPU job, ~20-30 min, results/ -> /mnt/project-files/prefill_ttfa/results/
```

Pushing to origin is optional. If git says the prerequisite is missing, restore `exp/arch-opportunities` from
`/mnt/project-files/arch_lab/arch_lab.bundle` first.
