# Standing rules for this repo

- **The repo is PUBLIC** (college requirement). Anything committed can be read by anyone.
- **Never commit:** the proposal `.docx` files (they contain ID numbers), `data/`, virtual
  environments, model weights (`*.pt`), audio, meeting transcripts, email drafts,
  `hpc/config.local`. `.gitignore` covers these; check `git status` anyway.
- **Before every push:** scan the staged changes for secrets and personal data (passwords,
  tokens, keys, ID numbers, phone numbers, private emails, the cluster address/username).
- **Commit as** `149184838+AbdullahAhmaro@users.noreply.github.com` (the GitHub no-reply email).
- **Heavy runs go on the college cluster (SLURM)**, not the laptop. See
  `02_dna-splicing-pipeline/hpc/README.md`.
- **Experiments use NT-v2 50M only for now** (advisor's instruction).
- **One fixed codebase, everything in git.** The cluster's `~/dna-splicing` is a clone of this
  repo: change code here, push, then pull there. Never edit code on the cluster.
- **Simple words in reports.** Short sentences, plain terms, numbers with their source file.
