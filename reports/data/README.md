# Shareable tables

## Daily sentiment aggregates

The three `*_daily.csv` files are snapshots of the existing zero-shot Qwen2.5:7b annotation run:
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

## Account, own-shot and topic tables

`scripts/build_account_tables.py` writes these from the labeled Pfizer tweets.

- `account_windows.csv`: mean label of each account in an early and a late period, for three choices of
  the periods. `group` says whether the account appears in both. Accounts are matched by creation time.
  Rows are shuffled, means are rounded to two decimals, and there is no account key.
- `account_checks.csv`: the same comparison with accounts matched by display name, and the time trend
  within accounts (one intercept per account, standard errors clustered by account).
- `own_shot_monthly.csv`: tweets about the author's own vaccination and all other tweets by month.
- `topics.csv`: keyword topics in December to March and August to November.

None of the tables contains tweet text, account names, tweet IDs or time stamps of single tweets.
