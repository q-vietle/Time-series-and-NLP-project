# Daily sentiment aggregates

The three CSVs are snapshots of the existing zero-shot Qwen2.5:7b annotation run:
Pfizer/BioNTech, Moderna, and AstraZeneca. Source tweets were obtained from the
Kaggle All COVID-19 Vaccines Tweets dataset described in the main README.

Each row is a UTC calendar day. Columns are `polarity`, `share_pos`, `share_neu`,
`share_neg`, and `n_tweets` (successfully labelled sampled tweets, not raw volume).
No tweet text or user identifiers are included. Values for days below 20 tweets
were historically interpolated; consumers must mask those rows using `n_tweets`.
The reproduction script and explanatory loader both apply that mask.

These are derived estimates using machine-generated labels. They support
re-evaluation of the statistical analysis without access to raw tweets or Ollama,
but do not substitute for human validation of labels. The source dataset's terms
apply to its data; this repository does not confer a new license on source data.

File checksums and the tested package versions are recorded by the completed
reproduction in `reports/results/provenance.json`.
